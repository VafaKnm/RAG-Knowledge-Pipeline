from __future__ import annotations

import re
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient

from .prompts import build_metadata_prompt
from .types import ChunkCandidate


class MetadataAgent:
    def __init__(self, client: BotEngineClient) -> None:
        self.client = client

    async def enrich(self, chunks: list[ChunkCandidate]) -> list[dict[str, Any]]:
        final: list[dict[str, Any]] = []
        enabled = bool(getattr(settings, "hybrid_metadata_llm_enabled", True))
        max_chunks = int(getattr(settings, "hybrid_metadata_max_chunks", 500))

        for idx, chunk in enumerate(chunks, start=1):
            ai_meta: dict[str, Any] | None = None
            if enabled and idx <= max_chunks:
                try:
                    ai_meta = await self._generate_metadata(chunk)
                except Exception:
                    ai_meta = None

            if ai_meta is None:
                ai_meta = self._fallback_metadata(chunk)

            final.append(self._to_final_chunk_dict(chunk, ai_meta, order=idx))

        return final

    async def _generate_metadata(self, chunk: ChunkCandidate) -> dict[str, Any]:
        prompt = build_metadata_prompt(
            chunk_text=chunk.text,
            section_path=chunk.section_path,
            block_types=chunk.block_types,
        )
        retries = max(1, int(getattr(settings, "hybrid_llm_max_retries", settings.chunking_max_retries)))
        last_error: Exception | None = None

        for _attempt in range(1, retries + 1):
            try:
                raw = await self.client.call_text_llm(
                    prompt,
                    provider=getattr(settings, "hybrid_metadata_llm_provider", None),
                    model=getattr(settings, "hybrid_metadata_llm_model", None),
                )
                data = self.client.parse_json_from_text(raw)
                if not isinstance(data, dict):
                    raise ValueError("metadata root is not object")
                return data
            except Exception as e:
                last_error = e

        raise RuntimeError(f"metadata LLM failed after retries: {last_error}")

    def _fallback_metadata(self, chunk: ChunkCandidate) -> dict[str, Any]:
        title = self._fallback_title(chunk)
        content_type = self._content_type(chunk.block_types)
        keywords = self._extract_keywords(chunk.text, limit=15)

        return {
            "title": title,
            "summary": chunk.text[:500].strip(),
            "keywords": keywords,
            "positive_questions": [],
            "negative_questions": [],
            "topics": chunk.section_path[-2:] if chunk.section_path else keywords[:3],
            "entities": [],
            "references": self._extract_references(chunk.text),
            "metadata": {
                "topic": title,
                "section_path": chunk.section_path,
                "content_type": content_type,
                "starts_with_heading": bool(chunk.section_path and chunk.text.startswith(chunk.section_path[-1][:30])),
                "semantic_boundary_reason": chunk.boundary_reason,
                "split_confidence": 0.5,
            },
        }

    def _to_final_chunk_dict(self, chunk: ChunkCandidate, ai_meta: dict[str, Any], *, order: int) -> dict[str, Any]:
        metadata = ai_meta.get("metadata") if isinstance(ai_meta.get("metadata"), dict) else {}

        # Critical v3 rule:
        # The metadata LLM may describe the chunk, but it must not rewrite structural
        # fields. section_path is produced by the chunker/layout pipeline and later
        # sanitized by RelationBuilder. This prevents the LLM from inserting normal
        # body lines into section_path.
        ai_section_path = self._safe_list(metadata.get("section_path"), max_items=10)
        section_path = self._safe_list(chunk.section_path, max_items=10)
        if ai_section_path and ai_section_path != section_path:
            metadata["ai_section_path_ignored"] = ai_section_path

        content_type = str(metadata.get("content_type") or self._content_type(chunk.block_types))

        metadata.update(
            {
                "section_path": section_path,
                "content_type": content_type,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "line_start": chunk.start_line,
                "line_end": chunk.end_line,
                "block_types": chunk.block_types,
                "unit_count": chunk.metadata.get("unit_count"),
                "char_count": chunk.metadata.get("char_count"),
                "semantic_boundary_reason": metadata.get("semantic_boundary_reason") or chunk.boundary_reason,
                "validation_status": chunk.validation_status,
            }
        )

        title = str(ai_meta.get("title") or self._fallback_title(chunk)).strip()
        summary = str(ai_meta.get("summary") or "").strip()
        keywords = self._safe_list(ai_meta.get("keywords"), max_items=30)
        topics = self._safe_list(ai_meta.get("topics") or metadata.get("topic"), max_items=10)
        entities = self._safe_list(ai_meta.get("entities"), max_items=20)
        references = self._safe_list(ai_meta.get("references"), max_items=20)

        embedding_parts = []
        if title:
            embedding_parts.append(title)
        if section_path:
            embedding_parts.append(" > ".join(section_path))
        if summary:
            embedding_parts.append(summary)
        if keywords:
            embedding_parts.append("کلمات کلیدی: " + "، ".join(keywords[:20]))
        embedding_parts.append(chunk.text)
        embedding_text = "\n\n".join(part for part in embedding_parts if part).strip()

        return {
            "chunk_id": f"chunk_{order:05d}",
            "order": order,
            "title": title,
            "text": chunk.text,
            "embedding_text": embedding_text,
            "summary": summary,
            "keywords": keywords,
            "positive_questions": self._safe_list(ai_meta.get("positive_questions"), max_items=10),
            "negative_questions": self._safe_list(ai_meta.get("negative_questions"), max_items=10),
            "topics": topics,
            "entities": entities,
            "references": references,
            "source_start_char": chunk.start_char,
            "source_end_char": chunk.end_char,
            "start_quote": chunk.text[:200],
            "end_quote": chunk.text[-200:],
            "extraction_method": "hybrid_llm_layout_embedding_boundary",
            "validation_status": chunk.validation_status,
            "metadata": metadata,
        }

    def add_overlap_to_embedding_text(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        overlap_chars = max(0, int(getattr(settings, "hybrid_overlap_chars", settings.overlap_chars)))
        if overlap_chars <= 0:
            return chunks

        final: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            chunk = dict(chunk)
            metadata = dict(chunk.get("metadata") or {})
            if idx == 0:
                metadata["overlap_prefix_chars"] = 0
                chunk["metadata"] = metadata
                final.append(chunk)
                continue

            prev_text = str(final[-1].get("text") or "")
            prefix = prev_text[-overlap_chars:].strip()
            if prefix:
                chunk["embedding_text"] = prefix + "\n\n" + str(chunk.get("embedding_text") or chunk.get("text") or "")
                metadata["overlap_prefix_chars"] = len(prefix)
            else:
                metadata["overlap_prefix_chars"] = 0
            chunk["metadata"] = metadata
            final.append(chunk)
        return final

    def _fallback_title(self, chunk: ChunkCandidate) -> str:
        if chunk.section_path:
            return chunk.section_path[-1][:120]
        first_line = next((line.strip() for line in chunk.text.splitlines() if line.strip()), "")
        return first_line[:120] or "Chunk"

    def _content_type(self, block_types: list[str]) -> str:
        clean = set(block_types)
        if not clean:
            return "paragraph"
        if len(clean) == 1:
            value = next(iter(clean))
            if value in {"procedure", "table", "list", "qa", "code", "form"}:
                return value
            return "paragraph"
        if "table" in clean:
            return "table"
        if "procedure" in clean:
            return "list"
        return "mixed"

    def _extract_keywords(self, text: str, *, limit: int) -> list[str]:
        words = re.findall(r"[\w\u0600-\u06FF]{3,}", text or "", flags=re.UNICODE)
        stop = {
            "برای", "این", "است", "های", "هایی", "شود", "شده", "کرد", "کند", "می", "در", "به", "از",
            "and", "the", "with", "that", "this", "for",
        }
        result: list[str] = []
        seen: set[str] = set()
        for word in words:
            key = word.lower()
            if key in stop or key in seen:
                continue
            seen.add(key)
            result.append(word)
            if len(result) >= limit:
                break
        return result

    def _extract_references(self, text: str) -> list[str]:
        patterns = [
            r"ماده\s*\d+",
            r"تبصره\s*\d+",
            r"بند\s*[\w\u0600-\u06FF\d]+",
            r"جدول\s*\d+",
            r"شکل\s*\d+",
            r"\b\d{4}/\d{1,2}/\d{1,2}\b",
            r"\b\d{4}-\d{1,2}-\d{1,2}\b",
        ]
        refs: list[str] = []
        for pattern in patterns:
            for match in re.finditer(pattern, text or ""):
                value = match.group(0).strip()
                if value and value not in refs:
                    refs.append(value)
        return refs[:20]

    def _safe_list(self, value: Any, *, max_items: int) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            items = value
        elif isinstance(value, (tuple, set)):
            items = list(value)
        else:
            items = [value]

        result: list[str] = []
        seen: set[str] = set()
        for item in items:
            text = str(item).strip()
            if not text:
                continue
            key = " ".join(text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            result.append(text)
            if len(result) >= max_items:
                break
        return result
