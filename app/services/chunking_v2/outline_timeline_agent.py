from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient
from app.services.llm_usage_tracker import llm_call_agent


class OutlineTimelineAgent:
    """
    Builds a compact document-level outline timeline from existing chunks.

    Important:
    - This agent does NOT modify chunks.
    - It only produces an outline timeline.
    - Understanding the document structure is delegated to the LLM.
    - Deterministic code only validates and normalizes the LLM output.
    """

    _MARKER_LINE_RE = re.compile(
        r"^\s*=+\s*(?:DOCUMENT|PAGE)\s+.*?\s*=+\s*$",
        flags=re.IGNORECASE,
    )

    def __init__(self, client: BotEngineClient) -> None:
        self.client = client

        self.max_text_start_chars = int(
            getattr(settings, "hybrid_outline_timeline_max_text_start_chars", 700)
        )
        self.max_text_end_chars = int(
            getattr(settings, "hybrid_outline_timeline_max_text_end_chars", 260)
        )
        self.max_path_items = int(
            getattr(settings, "hybrid_outline_timeline_max_path_items", 5)
        )
        self.max_heading_candidates_per_chunk = int(
            getattr(settings, "hybrid_outline_timeline_max_candidates_per_chunk", 10)
        )
        self.max_internal_heading_candidates_per_chunk = int(
            getattr(settings, "hybrid_outline_timeline_max_internal_candidates_per_chunk", 8)
        )
        self.internal_heading_context_chars = int(
            getattr(settings, "hybrid_outline_timeline_internal_heading_context_chars", 90)
        )
        self.max_outline_items = int(
            getattr(settings, "hybrid_outline_timeline_max_items", 40)
        )
        self.max_retries = int(
            getattr(settings, "hybrid_outline_timeline_max_retries", 3)
        )
        self.retry_base_delay_seconds = float(
            getattr(settings, "hybrid_outline_timeline_retry_base_delay_seconds", 3.0)
        )

    async def build_timeline(self, result: dict[str, Any]) -> dict[str, Any]:
        chunks = result.get("chunks") or []

        if not isinstance(chunks, list) or not chunks:
            return {
                "enabled": True,
                "skipped": True,
                "reason": "no_chunks",
                "outline_items": [],
                "validation": {
                    "valid": False,
                    "errors": ["no_chunks"],
                    "warnings": [],
                },
            }

        manifest = self._build_manifest(
            chunks=chunks,
            source_name=str(result.get("source_name") or ""),
        )

        prompt = self._build_prompt(manifest=manifest)

        provider = (
            getattr(settings, "hybrid_outline_timeline_llm_provider", None)
            or getattr(settings, "hybrid_section_tree_llm_provider", None)
            or getattr(settings, "hybrid_layout_llm_provider", None)
            or getattr(settings, "text_llm_provider", None)
        )

        model = (
            getattr(settings, "hybrid_outline_timeline_llm_model", None)
            or getattr(settings, "hybrid_section_tree_llm_model", None)
            or getattr(settings, "hybrid_layout_llm_model", None)
            or getattr(settings, "llm_model", None)
        )

        raw_response = ""
        parse_error: str | None = None

        try:
            raw_response = await self._call_llm_with_retry(
                prompt=prompt,
                provider=provider,
                model=model,
            )

            parsed = self._parse_json_object(raw_response)
            outline_items = self._normalize_outline_items(
                parsed.get("outline_items"),
                total_chunks=len(chunks),
            )
            validation = self._validate_outline_items(
                outline_items=outline_items,
                total_chunks=len(chunks),
            )

        except Exception as exc:
            parse_error = str(exc)[:500]
            outline_items = []
            validation = {
                "valid": False,
                "errors": [parse_error],
                "warnings": [],
            }

        return {
            "enabled": True,
            "provider": provider,
            "model": model,
            "mode": "chunk_manifest_to_document_outline_timeline",
            "manifest_chunks": len(manifest.get("chunks") or []),
            "outline_count": len(outline_items),
            "parse_error": parse_error,
            "outline_items": outline_items,
            "validation": validation,
            "raw_response_preview": raw_response[:1500],
        }

    async def _call_llm_with_retry(
        self,
        *,
        prompt: str,
        provider: str | None,
        model: str | None,
    ) -> str:
        last_error: Exception | None = None

        attempts = max(1, self.max_retries)

        for attempt in range(1, attempts + 1):
            try:
                with llm_call_agent("outline_timeline_agent"):
                    return await self.client.call_text_llm(
                        prompt,
                        provider=provider,
                        model=model,
                    )

            except Exception as exc:
                last_error = exc
                message = str(exc)

                transient = (
                    "429" in message
                    or "engine_overloaded" in message
                    or "Model busy" in message
                    or "timeout" in message.lower()
                    or "temporarily" in message.lower()
                )

                if not transient or attempt >= attempts:
                    raise

                delay = self.retry_base_delay_seconds * attempt
                await asyncio.sleep(delay)

        if last_error:
            raise last_error

        raise RuntimeError("LLM call failed without explicit exception")

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------

    def _build_manifest(
        self,
        *,
        chunks: list[dict[str, Any]],
        source_name: str,
    ) -> dict[str, Any]:
        manifest_chunks: list[dict[str, Any]] = []

        for chunk in chunks:
            metadata = chunk.get("metadata") or {}
            text = self._strip_noise_markers(str(chunk.get("text") or "")).strip()

            section_path = self._safe_str_list(
                metadata.get("section_path"),
                max_items=self.max_path_items,
            )

            raw_section_path = self._safe_str_list(
                metadata.get("raw_section_path"),
                max_items=self.max_path_items,
            )

            internal_heading_candidates = self._extract_internal_heading_candidates(text)
            internal_timeline_heading_candidates = self._select_timeline_heading_candidates(
                internal_heading_candidates
            )

            candidate_headings = self._collect_candidate_headings(
                chunk=chunk,
                text=text,
                section_path=section_path,
                raw_section_path=raw_section_path,
                internal_heading_candidates=internal_timeline_heading_candidates,
            )

            manifest_chunks.append(
                {
                    "order": chunk.get("order"),
                    "chunk_id": chunk.get("chunk_id"),
                    "title": self._one_line(str(chunk.get("title") or ""))[:180],
                    "section_path": section_path,
                    "raw_section_path": raw_section_path,
                    "candidate_headings": candidate_headings[: self.max_heading_candidates_per_chunk],
                    "internal_heading_candidates": internal_timeline_heading_candidates[
                        : self.max_internal_heading_candidates_per_chunk
                    ],
                    "page_start": metadata.get("page_start"),
                    "page_end": metadata.get("page_end"),
                    "line_start": metadata.get("line_start"),
                    "line_end": metadata.get("line_end"),
                    "text_start": self._one_line(text[: self.max_text_start_chars]),
                    "text_end": self._one_line(text[-self.max_text_end_chars :]),
                }
            )

        return {
            "source_name": source_name,
            "total_chunks": len(chunks),
            "chunks": manifest_chunks,
            "task": {
                "goal": "Infer the document-level outline timeline from chunk sequence.",
                "output": "Small JSON only. Do not rewrite document content.",
            },
        }

    def _collect_candidate_headings(
        self,
        *,
        chunk: dict[str, Any],
        text: str,
        section_path: list[str],
        raw_section_path: list[str],
        internal_heading_candidates: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add(text_value: str, source: str) -> None:
            cleaned = self._clean_candidate_text(text_value)
            if not cleaned:
                return

            if not self._is_candidate_shape_valid(cleaned):
                return

            key = self._normalize_key(cleaned)
            if key in seen:
                return

            seen.add(key)
            rows.append(
                {
                    "text": cleaned,
                    "source": source,
                    "kind_hint": self._infer_kind_hint(cleaned),
                }
            )

        for item in section_path:
            add(item, "section_path")

        for item in raw_section_path:
            add(item, "raw_section_path")

        for line in str(text or "").splitlines()[:14]:
            add(line, "chunk_start_line")

        for item in internal_heading_candidates or []:
            heading_text = str(item.get("text") or "")
            source = "internal_heading_" + str(item.get("position") or "unknown")
            add(heading_text, source)

        return rows

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def _build_prompt(self, *, manifest: dict[str, Any]) -> str:
        manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2)

        return f"""
You are OutlineTimelineAgent for a production RAG ingestion pipeline.

Goal:
Infer the document-level outline timeline from the sequence of chunks.

You must understand the document structure semantically.
Do NOT rely on a single naming convention such as chapter/article only.
Documents may use:
- Persian headings
- English headings
- numbered headings
- policy sections
- procedures
- appendices
- free-form organizational sections

Output should describe the main parent outline of the document, not every small article.

Use the chunk sequence carefully.

Core boundary rules:
- starts_at_order is the first chunk where the outline item becomes active.
- ends_before_order is the first chunk order where the next sibling/parent starts.
- Level-1 outline items are siblings and must form a continuous parent timeline.
- Do not skip an explicit parent heading.
- Do not merge two formal parent headings into one outline item.
- current section_path/raw_section_path may be noisy, stale, or previously wrong.
- Existing section_path must NOT override actual heading evidence inside chunk text.
- Prefer actual heading evidence from internal_heading_candidates and candidate_headings over existing section_path/raw_section_path.
- If section_path says one parent but internal_heading_candidates show a newer formal parent heading, treat the internal heading as stronger evidence.

Internal parent heading rules:
- internal_heading_candidates may include major parent headings that appear in the middle or end of a chunk.
- A parent heading inside a chunk is not a minor local heading; it normally starts a new level-1 outline item.
- If an internal parent heading appears in chunk N and its position is start, the new parent usually starts_at_order = N.
- If an internal parent heading appears in chunk N and its position is middle, inspect dominance:
  - If most of chunk N before the heading belongs to previous parent and the following chunk continues the new parent, use starts_at_order = N+1.
  - If most of chunk N after the heading belongs to the new parent, use starts_at_order = N.
- If an internal parent heading appears near the end of chunk N, normally use starts_at_order = N+1.
- Do not let an older parent continue past a newer explicit parent heading unless the newer heading is clearly only mentioned as a reference, not a real section heading.

Critical anti-mistake rules:
- If you see a parent heading like "Chapter/Section/Part/فصل/بخش/باب ..." inside internal_heading_candidates, it must either:
  1. appear as an outline item, or
  2. be clearly explained as a duplicate of an already existing outline item.
- If a chunk has section_path from an old parent but its articles/topics clearly continue a newer internal parent heading, assign the timeline to the newer parent.
- If a formal parent heading appears in the middle of chunk N and later chunks continue its articles/topics, do not keep later chunks under the previous parent.
- If a formal parent heading appears at the end of chunk N, do not start the new parent at N unless the chunk content after the heading is substantial.

Concrete boundary examples:
- Example A: chunk N starts under "Training", but in the middle it contains an explicit parent heading like "General Rights and Duties", and chunks N+1, N+2 discuss attendance, leave, duties, discipline, or general employee obligations. Then create a separate outline item for "General Rights and Duties"; do not keep those chunks under "Training".
- Example B: chunk N contains an explicit parent heading like "Exit from Service" near the end, and chunk N+1 continues exit, retirement, resignation, severance, or termination rules. Then the "Exit from Service" outline item should normally start at N+1.
- Example C: if one chunk contains the tail of parent A and the heading of parent B, choose the chunk-level boundary based on dominant content and following chunks, not based on old section_path.
- Prefer exact formal parent headings from candidate_headings when available.
- Do not unnecessarily shorten formal headings. For example keep "فصل پنجم - حقوق و مزایا" instead of only "حقوق و مزایا" when the formal heading is available.
- Keep titles short only when no formal heading exists.
- Do not use body fragments, table cells, formulas, list items, or OCR noise as outline titles.
- Prefer stable section/chapter/major-policy headings over article-level details.
- If a document has no formal sections, infer semantic parent sections from chunk titles and content.
- Level-1 outline items are siblings and MUST NOT overlap.
- Level-1 outline items SHOULD cover every chunk from order 1 to total_chunks.
- Do NOT leave gaps between parent sections.
- If a range has no explicit formal parent heading, create a semantic inferred parent section for that range.
- If outline item B starts at order N, the previous level-1 sibling must end_before_order = N.
- Maximum outline_items: {self.max_outline_items}

Return JSON only. No markdown. No explanations outside JSON.

Return exactly this shape:
{{
  "outline_items": [
    {{
      "outline_id": "outline_0001",
      "title": "short stable parent heading",
      "level": 1,
      "starts_at_order": 1,
      "ends_before_order": 4,
      "confidence": 0.0,
      "reason": "short reason"
    }}
  ]
}}

Rules:
- outline_id must be stable and sequential: outline_0001, outline_0002, ...
- level must be an integer. Use 1 for main parent sections.
- starts_at_order and ends_before_order must be integers or null.
- confidence must be between 0 and 1.
- Output must be compact.

manifest:
{manifest_json}
""".strip()

    # ------------------------------------------------------------------
    # Parse + normalize + validate
    # ------------------------------------------------------------------

    def _parse_json_object(self, raw: str) -> dict[str, Any]:
        text = (raw or "").strip()

        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)

        start = text.find("{")
        end = text.rfind("}")

        if start < 0 or end < 0 or end <= start:
            raise ValueError("No JSON object found in OutlineTimelineAgent response")

        return json.loads(text[start : end + 1])

    def _normalize_outline_items(
        self,
        value: Any,
        *,
        total_chunks: int,
    ) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []

        items: list[dict[str, Any]] = []

        for idx, row in enumerate(value[: self.max_outline_items], start=1):
            if not isinstance(row, dict):
                continue

            title = self._clean_candidate_text(str(row.get("title") or ""))
            if not title:
                continue

            start_order = self._to_int_or_none(row.get("starts_at_order"))
            end_order = self._to_int_or_none(row.get("ends_before_order"))

            if start_order is None:
                continue

            start_order = max(1, min(total_chunks, start_order))

            if end_order is not None:
                end_order = max(1, min(total_chunks + 1, end_order))
                if end_order <= start_order:
                    end_order = None

            level = self._to_int_or_none(row.get("level"))
            if level is None:
                level = 1
            level = max(1, min(6, level))

            try:
                confidence = float(row.get("confidence", 0.0))
            except Exception:
                confidence = 0.0

            items.append(
                {
                    "outline_id": f"outline_{idx:04d}",
                    "title": title[:160],
                    "level": level,
                    "starts_at_order": start_order,
                    "ends_before_order": end_order,
                    "confidence": max(0.0, min(1.0, confidence)),
                    "reason": self._one_line(str(row.get("reason") or ""))[:240],
                }
            )

        items.sort(key=lambda x: (int(x["starts_at_order"]), int(x["level"])))

        # Re-assign stable sequential IDs after sorting.
        for idx, item in enumerate(items, start=1):
            item["outline_id"] = f"outline_{idx:04d}"

        # Normalize ranges.
        # If a same/higher-level sibling starts before the current item's end,
        # clamp current end to the next sibling start. This enforces a clean
        # non-overlapping parent timeline while keeping LLM responsible for
        # semantic structure.
        for i, item in enumerate(items):
            start = int(item["starts_at_order"])
            level = int(item.get("level") or 1)
            end = self._to_int_or_none(item.get("ends_before_order"))

            next_start = None
            for nxt in items[i + 1 :]:
                nxt_level = int(nxt.get("level") or 1)
                if nxt_level <= level:
                    next_start = int(nxt["starts_at_order"])
                    break

            normalized = False

            if next_start is not None:
                if end is None or end <= start or end > next_start:
                    item["ends_before_order"] = next_start
                    normalized = True
            else:
                if end is None or end <= start:
                    item["ends_before_order"] = total_chunks + 1
                    normalized = True
                elif end > total_chunks + 1:
                    item["ends_before_order"] = total_chunks + 1
                    normalized = True

            if normalized:
                item["range_normalized"] = True

        return items

    def _validate_outline_items(
        self,
        *,
        outline_items: list[dict[str, Any]],
        total_chunks: int,
    ) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []

        if not outline_items:
            errors.append("outline_items_empty")

        previous_start = 0
        seen_ids: set[str] = set()

        for item in outline_items:
            oid = str(item.get("outline_id") or "")
            title = str(item.get("title") or "").strip()
            start = self._to_int_or_none(item.get("starts_at_order"))
            end = self._to_int_or_none(item.get("ends_before_order"))
            level = self._to_int_or_none(item.get("level"))

            if not oid:
                errors.append("outline_id_empty")
            elif oid in seen_ids:
                errors.append(f"duplicate_outline_id:{oid}")
            else:
                seen_ids.add(oid)

            if not title:
                errors.append(f"title_empty:{oid}")

            if start is None:
                errors.append(f"starts_at_order_missing:{oid}")
                continue

            if start < 1 or start > total_chunks:
                errors.append(f"starts_at_order_out_of_range:{oid}:{start}")

            if start < previous_start:
                warnings.append(f"starts_at_order_not_sorted:{oid}:{start}")

            previous_start = start

            if end is None:
                warnings.append(f"ends_before_order_missing:{oid}")
            elif end <= start:
                errors.append(f"invalid_range:{oid}:{start}->{end}")
            elif end > total_chunks + 1:
                errors.append(f"ends_before_order_out_of_range:{oid}:{end}")

            if level is None or level < 1 or level > 6:
                errors.append(f"invalid_level:{oid}:{level}")

            if not self._is_candidate_shape_valid(title):
                warnings.append(f"title_shape_suspicious:{oid}:{title[:80]}")

        sorted_items = sorted(
            outline_items,
            key=lambda x: (
                int(x.get("level") or 1),
                int(x.get("starts_at_order") or 0),
            ),
        )

        previous_by_level: dict[int, dict[str, Any]] = {}

        for item in sorted_items:
            level = int(item.get("level") or 1)
            start = self._to_int_or_none(item.get("starts_at_order"))
            end = self._to_int_or_none(item.get("ends_before_order"))

            if start is None or end is None:
                continue

            prev = previous_by_level.get(level)
            if prev:
                prev_end = self._to_int_or_none(prev.get("ends_before_order"))
                prev_id = str(prev.get("outline_id") or "")
                cur_id = str(item.get("outline_id") or "")

                if prev_end is not None and prev_end > start:
                    errors.append(
                        f"overlapping_same_level_range:{prev_id}->{cur_id}:{prev_end}>{start}"
                    )

            previous_by_level[level] = item

        coverage = self._compute_coverage(
            outline_items=outline_items,
            total_chunks=total_chunks,
        )

        gap_orders = self._find_gap_orders(
            outline_items=outline_items,
            total_chunks=total_chunks,
        )

        if gap_orders:
            errors.append(
                "outline_gaps:" + ",".join(str(x) for x in gap_orders)
            )

        if coverage < 0.98:
            errors.append(f"low_outline_coverage:{coverage:.2f}")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "coverage": coverage,
            "gap_orders": gap_orders,
        }

    def _find_gap_orders(
        self,
        *,
        outline_items: list[dict[str, Any]],
        total_chunks: int,
    ) -> list[int]:
        if total_chunks <= 0:
            return []

        covered: set[int] = set()

        for item in outline_items:
            start = self._to_int_or_none(item.get("starts_at_order"))
            end = self._to_int_or_none(item.get("ends_before_order"))

            if start is None:
                continue

            if end is None:
                end = total_chunks + 1

            for order in range(start, min(end, total_chunks + 1)):
                covered.add(order)

        return [
            order
            for order in range(1, total_chunks + 1)
            if order not in covered
        ]

    def _compute_coverage(
        self,
        *,
        outline_items: list[dict[str, Any]],
        total_chunks: int,
    ) -> float:
        if not outline_items or total_chunks <= 0:
            return 0.0

        covered: set[int] = set()

        for item in outline_items:
            start = self._to_int_or_none(item.get("starts_at_order"))
            end = self._to_int_or_none(item.get("ends_before_order"))

            if start is None:
                continue

            if end is None:
                end = total_chunks + 1

            for order in range(start, min(end, total_chunks + 1)):
                covered.add(order)

        return len(covered) / float(total_chunks)

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    def _extract_internal_heading_candidates(self, text: str) -> list[dict[str, Any]]:
        raw_text = str(text or "")
        if not raw_text.strip():
            return []

        lines = raw_text.splitlines()
        total_lines = max(1, len(lines))
        total_chars = max(1, len(raw_text))

        result: list[dict[str, Any]] = []
        seen: set[str] = set()

        running_offset = 0

        for idx, raw_line in enumerate(lines):
            cleaned = self._clean_candidate_text(raw_line)
            line_start_offset = running_offset
            running_offset += len(raw_line) + 1

            if not cleaned:
                continue

            kind_hint = self._infer_kind_hint(cleaned)

            # Evidence extraction, not semantic decision:
            # keep strong structural headings across document types.
            if not self._is_internal_heading_candidate(cleaned, kind_hint=kind_hint):
                continue

            key = self._normalize_key(cleaned)
            if key in seen:
                continue
            seen.add(key)

            relative_line = idx / float(total_lines)
            relative_char = line_start_offset / float(total_chars)

            if relative_line <= 0.18 or relative_char <= 0.18:
                position = "start"
            elif relative_line >= 0.78 or relative_char >= 0.78:
                position = "end"
            else:
                position = "middle"

            before_start = max(0, line_start_offset - self.internal_heading_context_chars)
            after_end = min(
                len(raw_text),
                line_start_offset + len(raw_line) + self.internal_heading_context_chars,
            )

            result.append(
                {
                    "text": cleaned,
                    "kind_hint": kind_hint,
                    "position": position,
                    "line_index": idx + 1,
                    "line_total": total_lines,
                    "relative_line": round(relative_line, 3),
                    "char_offset": line_start_offset,
                    "relative_char": round(relative_char, 3),
                    "context_before": self._one_line(raw_text[before_start:line_start_offset])[-220:],
                    "context_after": self._one_line(
                        raw_text[line_start_offset + len(raw_line):after_end]
                    )[:220],
                }
            )

            if len(result) >= self.max_internal_heading_candidates_per_chunk:
                break

        return result

    def _select_timeline_heading_candidates(
        self,
        items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Keep only heading evidence that is useful for parent timeline.

        We intentionally remove article/local headings from the internal evidence
        because they explode prompt size and are not needed for parent outline.
        """
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()

        for item in items:
            text = self._clean_candidate_text(str(item.get("text") or ""))
            kind_hint = str(item.get("kind_hint") or "")

            if not text:
                continue

            # Parent timeline evidence.
            if kind_hint not in {"parent_heading", "numbered_heading", "generic_heading"}:
                continue

            # Generic headings are allowed only if they look like compact section labels.
            if kind_hint == "generic_heading":
                words = text.split()
                if not (2 <= len(words) <= 8 and re.search(r"[-–—:：]", text)):
                    continue

            key = self._normalize_key(text)
            if key in seen:
                continue

            seen.add(key)

            selected.append(
                {
                    "text": text,
                    "kind_hint": kind_hint,
                    "position": item.get("position"),
                    "line_index": item.get("line_index"),
                    "line_total": item.get("line_total"),
                    "relative_line": item.get("relative_line"),
                    "char_offset": item.get("char_offset"),
                    "relative_char": item.get("relative_char"),
                    "context_before": self._one_line(str(item.get("context_before") or ""))[-120:],
                    "context_after": self._one_line(str(item.get("context_after") or ""))[:120],
                }
            )

            if len(selected) >= self.max_internal_heading_candidates_per_chunk:
                break

        return selected

    def _is_internal_heading_candidate(self, text: str, *, kind_hint: str) -> bool:
        text = self._clean_candidate_text(text)
        if not text:
            return False

        if not self._is_candidate_shape_valid(text):
            return False

        # For outline timeline, internal evidence should be parent-focused.
        # Local headings like ماده/تبصره are too frequent and should not be
        # injected as internal evidence here. They are handled later by
        # ChunkSectionResolverAgent.
        if kind_hint in {"parent_heading", "numbered_heading"}:
            return True

        # Generic headings are allowed only when they are short and section-like.
        words = text.split()
        if kind_hint == "generic_heading" and 2 <= len(words) <= 8:
            if re.search(r"[-–—:：]", text):
                return True

        return False

    def _is_candidate_shape_valid(self, line: str | None) -> bool:
        line = self._clean_candidate_text(str(line or ""))
        if not line:
            return False

        if self._MARKER_LINE_RE.match(line):
            return False

        if len(line) > 180:
            return False

        if re.fullmatch(r"[\d۰-۹٠-٩]+", line):
            return False

        if re.fullmatch(r"[-–—_*•●▪▫=]+", line):
            return False

        if re.match(r"^\s*[-–—*•●▪▫]\s+", line):
            return False

        if line.startswith((")", "]", "}", "»")):
            return False

        words = line.split()
        if len(words) <= 1:
            return False

        if len(words) > 22:
            return False

        if line.endswith((".", "؟", "?", "!", "！")):
            return False

        punctuation_count = sum(
            line.count(ch)
            for ch in [".", "،", ",", "؛", ";"]
        )
        if punctuation_count >= 3:
            return False

        return True

    def _infer_kind_hint(self, text: str) -> str:
        text = self._clean_candidate_text(text)

        if re.match(
            r"^\s*(فصل|بخش|باب|قسمت|chapter|part|book|volume)\b",
            text,
            flags=re.IGNORECASE,
        ):
            return "parent_heading"

        if re.match(
            r"^\s*(ماده|تبصره|بند|article|clause|rule|note|section)\b",
            text,
            flags=re.IGNORECASE,
        ):
            return "local_heading"

        if re.match(r"^\s*[\d۰-۹٠-٩]+(?:\.[\d۰-۹٠-٩]+)*\s+", text):
            return "numbered_heading"

        return "generic_heading"

    def _safe_str_list(self, value: Any, *, max_items: int) -> list[str]:
        if value is None:
            return []

        if not isinstance(value, list):
            value = [value]

        result: list[str] = []
        seen: set[str] = set()

        for item in value:
            text = self._clean_candidate_text(str(item or ""))
            if not text:
                continue

            key = self._normalize_key(text)
            if key in seen:
                continue

            seen.add(key)
            result.append(text)

            if len(result) >= max_items:
                break

        return result

    def _strip_noise_markers(self, text: str) -> str:
        lines = []
        for line in str(text or "").splitlines():
            if self._MARKER_LINE_RE.match(line):
                continue
            lines.append(line)
        return "\n".join(lines).strip()

    def _clean_candidate_text(self, text: str) -> str:
        text = self._strip_noise_markers(str(text or ""))
        text = self._one_line(text)
        return text.strip(" \t\r\n")

    def _one_line(self, text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip()

    def _normalize_key(self, text: str) -> str:
        text = self._one_line(text)
        text = text.replace("ي", "ی").replace("ك", "ک")
        text = text.replace("\u200c", " ")
        return re.sub(r"\s+", " ", text).strip().lower()

    def _to_int_or_none(self, value: Any) -> int | None:
        if isinstance(value, int):
            return value

        try:
            return int(value)
        except Exception:
            return None
