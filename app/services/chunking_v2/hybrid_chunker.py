from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient
from app.services.job_store import JobStore

from .atomic_unit_builder import AtomicUnitBuilder
from .block_validator import BlockValidator
from .boundary_scorer import BoundaryScorer
from .chunk_optimizer import GreedyChunkOptimizer
from .header_footer_detector import mark_repeated_headers_footers
from .line_builder import build_page_aware_lines, normalize_text
from .llm_layout_parser import LLMLayoutParser
from .metadata_agent import MetadataAgent
from .relation_builder import RelationBuilder


class HybridSemanticChunker:
    """
    Hybrid chunker v2:
    OCR text -> page-aware lines -> LLM layout blocks -> validated atomic units
    -> embedding/structural boundary scores -> constrained greedy packing -> metadata.

    Important safety rule:
    The LLM never returns final chunk text. It only returns line spans/labels or metadata.
    Final chunk text is always reconstructed from OCR lines.
    """

    def __init__(self) -> None:
        self.client = BotEngineClient()
        self.jobs = JobStore()
        self.layout_parser = LLMLayoutParser(self.client)
        self.block_validator = BlockValidator()
        self.atomic_builder = AtomicUnitBuilder()
        self.boundary_scorer = BoundaryScorer()
        self.optimizer = GreedyChunkOptimizer()
        self.metadata_agent = MetadataAgent(self.client)
        self.relation_builder = RelationBuilder()

    async def chunk_text(
        self,
        *,
        text: str,
        source_name: str | None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        job_id = job_id or str(uuid.uuid4())
        normalized = normalize_text(text)

        self.jobs.log(
            job_id,
            "chunking_started",
            "Hybrid semantic chunking v3 relational started",
            metadata={
                "source_name": source_name,
                "input_chars": len(text or ""),
                "normalized_chars": len(normalized),
                "strategy": "hybrid_llm_layout_embedding_boundary_v3_relational",
                "line_window_size": getattr(settings, "hybrid_line_window_size", None),
                "line_window_overlap": getattr(settings, "hybrid_line_window_overlap", None),
                "min_chars": getattr(settings, "hybrid_min_chunk_chars", None),
                "target_chars": getattr(settings, "hybrid_target_chunk_chars", None),
                "max_chars": getattr(settings, "hybrid_max_chunk_chars", None),
                "hard_max_chars": getattr(settings, "hybrid_hard_max_chunk_chars", None),
            },
        )

        if not normalized:
            return self._save_result(job_id=job_id, source_name=source_name, chunks=[], stats={"empty_input": True})

        lines = build_page_aware_lines(normalized)
        header_footer_stats = mark_repeated_headers_footers(lines)

        self.jobs.log(
            job_id,
            "chunking_lines_built",
            "Page-aware OCR lines built",
            metadata={
                "total_lines": len(lines),
                "header_footer": header_footer_stats,
            },
        )

        blocks = await self.layout_parser.parse(lines, job_id=job_id)
        blocks, validation_stats = self.block_validator.validate_and_repair(blocks, lines)

        self.jobs.log(
            job_id,
            "chunking_layout_completed",
            "LLM layout parsing and block validation completed",
            metadata={
                "blocks": len(blocks),
                **validation_stats,
            },
        )

        units = self.atomic_builder.build_units(blocks=blocks, lines=lines)

        self.jobs.log(
            job_id,
            "chunking_atomic_units_built",
            "Atomic units built from validated layout blocks",
            metadata={
                "atomic_units": len(units),
                "unit_types": self._count_values([u.type for u in units]),
            },
        )

        boundary_scores = await self.boundary_scorer.score_boundaries(units)

        self.jobs.log(
            job_id,
            "chunking_boundary_scored",
            "Boundary scores calculated",
            metadata={
                "boundaries": len(boundary_scores),
                "embedding_boundary_enabled": bool(getattr(settings, "hybrid_embedding_boundary_enabled", True)),
                "top_scores_preview": [
                    {
                        "after_unit_index": b.after_unit_index,
                        "score": b.score,
                        "semantic_drop": b.semantic_drop,
                        "structural_score": b.structural_score,
                        "reason": b.reason,
                    }
                    for b in sorted(boundary_scores, key=lambda x: x.score, reverse=True)[:10]
                ],
            },
        )

        candidates = self.optimizer.optimize(units, boundary_scores)

        self.jobs.log(
            job_id,
            "chunking_candidates_built",
            "Constrained chunk packing completed",
            metadata={
                "candidate_chunks": len(candidates),
                "chars_per_chunk_preview": [len(c.text) for c in candidates[:20]],
            },
        )

        final_chunks = await self.metadata_agent.enrich(candidates)
        final_chunks = self.metadata_agent.add_overlap_to_embedding_text(final_chunks)
        final_chunks = self._finalize_chunk_ids(final_chunks, job_id=job_id, source_name=source_name)

        context_units: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []
        relation_stats: dict[str, Any] = {"enabled": False}
        if bool(getattr(settings, "hybrid_relations_enabled", True)):
            final_chunks, context_units, relations, relation_stats = self.relation_builder.enrich(
                final_chunks,
                job_id=job_id,
                source_name=source_name,
            )

            self.jobs.log(
                job_id,
                "chunking_relations_built",
                "Relational parent/child/dependency metadata built",
                metadata=relation_stats,
            )

        stats = {
            "line_count": len(lines),
            "block_count": len(blocks),
            "atomic_unit_count": len(units),
            "boundary_count": len(boundary_scores),
            "header_footer": header_footer_stats,
            "block_validation": validation_stats,
            "chunk_char_lengths": [len(c.get("text") or "") for c in final_chunks],
            "relations": relation_stats,
        }

        return self._save_result(
            job_id=job_id,
            source_name=source_name,
            chunks=final_chunks,
            stats=stats,
            context_units=context_units,
            relations=relations,
        )

    def _finalize_chunk_ids(self, chunks: list[dict[str, Any]], *, job_id: str, source_name: str | None) -> list[dict[str, Any]]:
        final: list[dict[str, Any]] = []
        for order, chunk in enumerate(chunks, start=1):
            chunk = dict(chunk)
            chunk["order"] = order
            chunk["chunk_id"] = f"{job_id}_chunk_{order:05d}"
            references = chunk.get("references")
            if not isinstance(references, list):
                references = []
            if source_name and source_name not in references:
                references = [source_name] + [str(x) for x in references if str(x).strip()]
            chunk["references"] = references[:20]
            final.append(chunk)
        return final

    def _save_result(
        self,
        *,
        job_id: str,
        source_name: str | None,
        chunks: list[dict[str, Any]],
        stats: dict[str, Any],
        context_units: list[dict[str, Any]] | None = None,
        relations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        context_units = context_units or []
        relations = relations or []

        result = {
            "job_id": job_id,
            "model": settings.llm_model,
            "source_name": source_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunking_strategy": "hybrid_llm_layout_embedding_boundary_v3_relational",
            "total_chunks": len(chunks),
            "total_context_units": len(context_units),
            "total_relations": len(relations),
            "stats": stats,
            "chunks": chunks,
            "context_units": context_units,
            "relations": relations,
        }

        chunks_dir = self.jobs.get_job_dir(job_id) / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        chunks_path = chunks_dir / "final_chunks.json"
        chunks_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self.jobs.log(
            job_id,
            "chunking_completed",
            "Hybrid semantic chunking v3 relational completed",
            metadata={
                "total_chunks": len(chunks),
                "total_context_units": len(context_units),
                "total_relations": len(relations),
                "chunks_json_path": str(chunks_path),
                "stats": stats,
            },
        )

        return result

    def _count_values(self, values: list[str]) -> dict[str, int]:
        result: dict[str, int] = {}
        for value in values:
            result[value] = result.get(value, 0) + 1
        return result


# ---------------------------------------------------------------------
# v3 step2.1 - attach LLM usage summary to chunking result
# ---------------------------------------------------------------------
try:
    from app.services.llm_usage_tracker import llm_usage_tracker as _hybrid_llm_usage_tracker

    if not getattr(HybridSemanticChunker, "_llm_usage_summary_wrapped", False):
        _original_hybrid_chunk_text = HybridSemanticChunker.chunk_text

        async def _hybrid_chunk_text_with_llm_usage_summary(
            self,
            *,
            text: str,
            source_name: str | None,
            job_id: str | None = None,
        ):
            _hybrid_llm_usage_tracker.reset(job_id=job_id)

            result = await _original_hybrid_chunk_text(
                self,
                text=text,
                source_name=source_name,
                job_id=job_id,
            )

            if isinstance(result, dict):
                stats = result.setdefault("stats", {})
                stats["llm_usage"] = _hybrid_llm_usage_tracker.summary()

            return result

        HybridSemanticChunker.chunk_text = _hybrid_chunk_text_with_llm_usage_summary
        HybridSemanticChunker._llm_usage_summary_wrapped = True

except Exception:
    # Usage monitoring must never break chunking.
    pass



# ---------------------------------------------------------------------
# v3 step2.2 - SectionTreeAgent post-processing wrapper
# ---------------------------------------------------------------------
try:
    import json as _section_tree_json

    from app.services.botengine_llm_client import BotEngineClient as _SectionTreeBotEngineClient
    from app.services.chunking_v2.section_tree_agent import SectionTreeAgent as _SectionTreeAgent
    from app.services.llm_usage_tracker import llm_usage_tracker as _section_tree_llm_usage_tracker

    if not getattr(HybridSemanticChunker, "_section_tree_agent_wrapped", False):
        _original_chunk_text_before_section_tree = HybridSemanticChunker.chunk_text

        async def _chunk_text_with_section_tree_agent(
            self,
            *,
            text: str,
            source_name: str | None,
            job_id: str | None = None,
        ):
            result = await _original_chunk_text_before_section_tree(
                self,
                text=text,
                source_name=source_name,
                job_id=job_id,
            )

            if not isinstance(result, dict):
                return result

            try:
                client = getattr(self, "client", None)
                if client is None:
                    client = _SectionTreeBotEngineClient()

                section_agent = _SectionTreeAgent(client)
                result = await section_agent.enrich_result(result)

                stats = result.setdefault("stats", {})
                stats["llm_usage"] = _section_tree_llm_usage_tracker.summary()

                result_job_id = str(result.get("job_id") or job_id or "")
                jobs = getattr(self, "jobs", None)

                if result_job_id and jobs is not None:
                    chunks_dir = jobs.get_job_dir(result_job_id) / "chunks"
                    chunks_dir.mkdir(parents=True, exist_ok=True)
                    chunks_path = chunks_dir / "final_chunks.json"
                    chunks_path.write_text(
                        _section_tree_json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

                    jobs.log(
                        result_job_id,
                        "section_tree_completed",
                        "SectionTreeAgent completed and final_chunks.json was updated",
                        metadata={
                            "section_tree": stats.get("section_tree"),
                            "llm_usage_total": (stats.get("llm_usage") or {}).get("total"),
                            "chunks_json_path": str(chunks_path),
                        },
                    )

            except Exception as exc:
                stats = result.setdefault("stats", {})
                stats["section_tree"] = {
                    "enabled": True,
                    "failed": True,
                    "error": str(exc)[:500],
                }
                stats["llm_usage"] = _section_tree_llm_usage_tracker.summary()

            return result

        HybridSemanticChunker.chunk_text = _chunk_text_with_section_tree_agent
        HybridSemanticChunker._section_tree_agent_wrapped = True

except Exception:
    # Section tree post-processing must never break chunking.
    pass
