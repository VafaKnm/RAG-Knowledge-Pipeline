from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient
from app.services.job_store import JobStore
from app.services.chunking_v2.block_validator import BlockValidator
from app.services.chunking_v2.header_footer_detector import mark_repeated_headers_footers
from app.services.chunking_v2.line_builder import build_page_aware_lines, normalize_text
from app.services.chunking_v2.llm_layout_parser import LLMLayoutParser
from app.services.chunking_v2.metadata_agent import MetadataAgent

from .atomic_unit_builder_v4 import AtomicUnitBuilderV4
from .chunk_section_resolver_agent import ChunkSectionResolverAgentV4
from .outline_manifest_builder import OutlineManifestBuilder
from .outline_repair_agent import OutlineRepairAgentV4
from .outline_timeline_agent import OutlineTimelineAgentV4
from .parent_aware_chunk_optimizer import ParentAwareChunkOptimizerV4
from .relation_builder_v4 import RelationBuilderV4


class HybridSemanticChunkerV4:
    """
    v4 architecture:

    OCR/DOCX text
    -> page-aware lines
    -> layout blocks + validator
    -> atomic units that preserve headings
    -> clean outline manifest from atomic units
    -> parent timeline agent + validator + repair
    -> parent-aware chunk packing with hard parent boundaries
    -> chunk section resolver
    -> metadata agent
    """

    def __init__(self) -> None:
        self.client = BotEngineClient()
        self.jobs = JobStore()
        self.layout_parser = LLMLayoutParser(self.client)
        self.block_validator = BlockValidator()
        self.atomic_builder = AtomicUnitBuilderV4()
        self.outline_manifest_builder = OutlineManifestBuilder()
        self.outline_agent = OutlineTimelineAgentV4(self.client)
        self.outline_repair_agent = OutlineRepairAgentV4(self.client)
        self.parent_chunk_optimizer = ParentAwareChunkOptimizerV4()
        self.section_resolver = ChunkSectionResolverAgentV4(self.client)
        self.metadata_agent = MetadataAgent(self.client)
        self.relation_builder = RelationBuilderV4()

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
            "chunking_v4_started",
            "Hybrid semantic chunking v4 started",
            metadata={
                "source_name": source_name,
                "input_chars": len(text or ""),
                "normalized_chars": len(normalized),
                "strategy": "hybrid_llm_layout_atomic_outline_parent_aware_v4",
            },
        )

        if not normalized:
            return self._save_result(job_id=job_id, source_name=source_name, chunks=[], stats={"empty_input": True})

        lines = build_page_aware_lines(normalized)
        header_footer_stats = mark_repeated_headers_footers(lines)
        self.jobs.log(job_id, "chunking_v4_lines_built", "Page-aware lines built", metadata={"total_lines": len(lines), "header_footer": header_footer_stats})

        blocks = await self.layout_parser.parse(lines, job_id=job_id)
        blocks, validation_stats = self.block_validator.validate_and_repair(blocks, lines)
        self.jobs.log(job_id, "chunking_v4_layout_completed", "Layout parsing and validation completed", metadata={"blocks": len(blocks), **validation_stats})

        units = self.atomic_builder.build_units(blocks=blocks, lines=lines)
        self.jobs.log(
            job_id,
            "chunking_v4_atomic_units_built",
            "Atomic units built with preserved headings",
            metadata={
                "atomic_units": len(units),
                "unit_types": self._count_values([u.type for u in units]),
            },
        )

        outline_manifest = self.outline_manifest_builder.build(units=units, source_name=source_name)
        self.jobs.log(
            job_id,
            "chunking_v4_outline_manifest_built",
            "Clean outline manifest built from atomic units",
            metadata={
                "formal_parent_heading_evidence": len(outline_manifest.get("formal_parent_heading_evidence") or []),
                "manifest_units": len(outline_manifest.get("units") or []),
            },
        )

        parent_timeline = await self.outline_agent.build_timeline(manifest=outline_manifest)
        parent_timeline = await self.outline_repair_agent.repair_if_needed(timeline=parent_timeline, manifest=outline_manifest)
        self.jobs.log(
            job_id,
            "chunking_v4_parent_timeline_validated",
            "Parent outline timeline built and validated",
            metadata={
                "outline_items": len(parent_timeline.get("outline_items") or []),
                "validation": parent_timeline.get("validation"),
                "repair_mode": parent_timeline.get("repair_mode"),
            },
        )

        parent_items = parent_timeline.get("outline_items") or []
        parent_validation = parent_timeline.get("validation") or {}

        # Repair/fallback is allowed for minor issues, but the final parent timeline
        # must be non-empty and valid. Otherwise the chunking stage has failed.
        if len(units) > 1 and (not parent_items or parent_validation.get("valid") is False):
            error_payload = {
                "stage": "parent_timeline_validation",
                "reason": "invalid_parent_timeline_after_repair",
                "outline_items": len(parent_items),
                "validation": parent_validation,
                "repair_mode": parent_timeline.get("repair_mode"),
                "total_units": len(units),
                "source_name": source_name,
            }
            self.jobs.log(
                job_id,
                "chunking_v4_parent_timeline_failed",
                "Parent timeline remained invalid after repair; failing job",
                metadata=error_payload,
            )
            raise RuntimeError(f"Parent timeline remained invalid after repair: {error_payload}")

        candidates = await self.parent_chunk_optimizer.optimize(units=units, parent_timeline=parent_timeline)
        self.jobs.log(
            job_id,
            "chunking_v4_parent_aware_chunks_built",
            "Parent-aware chunk packing completed",
            metadata={
                "candidate_chunks": len(candidates),
                "chars_per_chunk_preview": [len(c.text) for c in candidates[:20]],
                "hard_parent_boundary": True,
            },
        )

        candidates = await self.section_resolver.resolve(chunks=candidates, units=units, parent_timeline=parent_timeline)
        self.jobs.log(job_id, "chunking_v4_sections_resolved", "Final section paths resolved", metadata={"candidate_chunks": len(candidates)})

        candidate_v4_metadata = self._snapshot_candidate_v4_metadata(candidates)

        final_chunks = await self.metadata_agent.enrich(candidates)
        final_chunks = self._restore_v4_metadata(final_chunks, candidate_v4_metadata)
        final_chunks = self.metadata_agent.add_overlap_to_embedding_text(final_chunks)
        final_chunks = self._finalize_chunk_ids(final_chunks, job_id=job_id, source_name=source_name)

        final_chunks, context_units, relations, relation_stats = self.relation_builder.build(
            chunks=final_chunks,
            parent_timeline=parent_timeline,
            source_name=source_name,
            job_id=job_id,
        )

        # Strict relation quality gate:
        # A completed job must not contain relation-less chunks when relation mode is enabled.
        if relation_stats.get("enabled") and relation_stats.get("chunks", 0) > 1:
            chunks_total = int(relation_stats.get("chunks") or 0)
            context_units_total = int(relation_stats.get("context_units") or 0)
            chunks_with_parent = int(relation_stats.get("chunks_with_parent") or 0)
            child_of_relations = int(relation_stats.get("child_of_relations") or 0)

            relation_failed = (
                context_units_total <= 0
                or chunks_with_parent < chunks_total
                or child_of_relations < chunks_total
            )

            if relation_failed:
                error_payload = {
                    "stage": "relation_builder",
                    "reason": "relation_quality_gate_failed",
                    "relation_stats": relation_stats,
                    "source_name": source_name,
                }
                self.jobs.log(
                    job_id,
                    "chunking_v4_relation_quality_gate_failed",
                    "Relation quality gate failed; refusing to complete job",
                    metadata=error_payload,
                )
                raise RuntimeError(f"Relation quality gate failed: {error_payload}")

        stats = {
            "strategy": "hybrid_llm_layout_atomic_outline_parent_aware_v4",
            "line_count": len(lines),
            "block_count": len(blocks),
            "atomic_unit_count": len(units),
            "header_footer": header_footer_stats,
            "block_validation": validation_stats,
            "outline_manifest": {
                "formal_parent_heading_evidence": len(outline_manifest.get("formal_parent_heading_evidence") or []),
                "manifest_units": len(outline_manifest.get("units") or []),
            },
            "parent_timeline_validation": parent_timeline.get("validation"),
            "parent_timeline_outline_count": len(parent_timeline.get("outline_items") or []),
            "relations": relation_stats,
            "chunk_char_lengths": [len(c.get("text") or "") for c in final_chunks],
        }

        return self._save_result(
            job_id=job_id,
            source_name=source_name,
            chunks=final_chunks,
            stats=stats,
            outline_manifest=outline_manifest,
            parent_timeline=parent_timeline,
            context_units=context_units,
            relations=relations,
        )

    def _snapshot_candidate_v4_metadata(self, candidates: list[Any]) -> list[dict[str, Any]]:
        snapshots: list[dict[str, Any]] = []

        for candidate in candidates:
            md = dict(getattr(candidate, "metadata", {}) or {})
            section_path = list(getattr(candidate, "section_path", []) or [])

            unit_orders = []
            unit_ids = []
            for unit in getattr(candidate, "units", []) or []:
                unit_ids.append(unit.unit_id)
                try:
                    unit_orders.append(int(unit.metadata.get("unit_order") or 0))
                except Exception:
                    pass

            if unit_ids:
                md["unit_ids"] = unit_ids

            if unit_orders:
                md["unit_order_start"] = min(x for x in unit_orders if x > 0)
                md["unit_order_end"] = max(x for x in unit_orders if x > 0)

            snapshots.append(
                {
                    "metadata": md,
                    "section_path": section_path,
                }
            )

        return snapshots

    def _restore_v4_metadata(
        self,
        chunks: list[dict[str, Any]],
        snapshots: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        restored: list[dict[str, Any]] = []

        preserve_keys = [
            "outline_id",
            "parent_title",
            "current_heading",
            "section_path_source",
            "unit_ids",
            "unit_order_start",
            "unit_order_end",
            "parent_starts_at_unit_order",
            "parent_ends_before_unit_order",
            "parent_boundary_hard",
        ]

        for idx, chunk in enumerate(chunks):
            chunk = dict(chunk)
            metadata = dict(chunk.get("metadata") or {})
            snapshot = snapshots[idx] if idx < len(snapshots) else {}
            v4_metadata = dict(snapshot.get("metadata") or {})
            section_path = list(snapshot.get("section_path") or metadata.get("section_path") or [])

            for key in preserve_keys:
                value = v4_metadata.get(key)
                if value is not None:
                    metadata[key] = value

            if section_path:
                metadata["section_path"] = section_path

            # Backward/inspection-friendly aliases.
            if metadata.get("unit_order_start") is not None:
                metadata["unit_start_order"] = metadata.get("unit_order_start")
            if metadata.get("unit_order_end") is not None:
                metadata["unit_end_order"] = metadata.get("unit_order_end")

            if metadata.get("parent_starts_at_unit_order") is not None:
                metadata["parent_unit_start_order"] = metadata.get("parent_starts_at_unit_order")
            if metadata.get("parent_ends_before_unit_order") is not None:
                metadata["parent_unit_ends_before_order"] = metadata.get("parent_ends_before_unit_order")

            metadata["section_path_source"] = metadata.get("section_path_source") or "chunk_section_resolver_v4"
            chunk["metadata"] = metadata
            chunk["embedding_text"] = self._rebuild_embedding_text_with_restored_metadata(chunk)
            restored.append(chunk)

        return restored

    def _rebuild_embedding_text_with_restored_metadata(self, chunk: dict[str, Any]) -> str:
        metadata = chunk.get("metadata") or {}
        section_path = metadata.get("section_path") or []

        parts: list[str] = []

        title = str(chunk.get("title") or "").strip()
        if title:
            parts.append(title)

        if section_path:
            parts.append(" > ".join(str(x) for x in section_path if str(x).strip()))

        summary = str(chunk.get("summary") or "").strip()
        if summary:
            parts.append(summary)

        keywords = chunk.get("keywords") or []
        if isinstance(keywords, list) and keywords:
            parts.append("کلمات کلیدی: " + "، ".join(str(x) for x in keywords[:20] if str(x).strip()))

        text = str(chunk.get("text") or "").strip()
        if text:
            parts.append(text)

        return "\n\n".join(part for part in parts if part).strip()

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
        outline_manifest: dict[str, Any] | None = None,
        parent_timeline: dict[str, Any] | None = None,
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
            "chunking_strategy": "hybrid_llm_layout_atomic_outline_parent_aware_v4",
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

        if outline_manifest is not None:
            (chunks_dir / "outline_manifest.json").write_text(json.dumps(outline_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if parent_timeline is not None:
            (chunks_dir / "parent_timeline.json").write_text(json.dumps(parent_timeline, ensure_ascii=False, indent=2), encoding="utf-8")

        if context_units:
            (chunks_dir / "context_units.json").write_text(json.dumps(context_units, ensure_ascii=False, indent=2), encoding="utf-8")
        if relations:
            (chunks_dir / "relations.json").write_text(json.dumps(relations, ensure_ascii=False, indent=2), encoding="utf-8")

        chunks_path = chunks_dir / "final_chunks.json"
        chunks_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        self.jobs.log(
            job_id,
            "chunking_v4_completed",
            "Hybrid semantic chunking v4 completed",
            metadata={
                "total_chunks": len(chunks),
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
