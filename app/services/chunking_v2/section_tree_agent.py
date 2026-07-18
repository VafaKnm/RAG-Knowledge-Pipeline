from __future__ import annotations

import json
import re
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient
from app.services.llm_usage_tracker import llm_call_agent


class SectionTreeAgent:
    """
    Candidate-based + stateful SectionTreeAgent.

    هدف:
    ساخت section_path تمیز بدون hardcode محتوایی.

    خروجی LLM برای هر chunk:
      - parent_candidate_id
      - current_candidate_id
      - action

    مزیت:
      - parent فصل/بخش حفظ می‌شود.
      - current ماده/زیرعنوان درست روی parent می‌نشیند.
      - اگر chunk وسط بخش قبلی باشد، state قبلی carry می‌شود.
      - LLM حق تولید آزاد section_path ندارد.
    """

    _MARKER_LINE_RE = re.compile(
        r"^\s*=+\s*(?:DOCUMENT|PAGE)\s+.*?\s*=+\s*$",
        flags=re.IGNORECASE,
    )

    _PARENT_HEADING_RE = re.compile(
        r"^\s*(?:"
        r"فصل|بخش|باب|قسمت|"
        r"chapter|part|book|volume"
        r")\b",
        flags=re.IGNORECASE,
    )

    _CURRENT_HEADING_RE = re.compile(
        r"^\s*(?:"
        r"ماده|تبصره|بند|"
        r"article|clause|rule|note|section"
        r")\b",
        flags=re.IGNORECASE,
    )

    _VALID_ACTIONS = {
        "new_parent",
        "new_current",
        "continue_current",
        "continue_parent",
        "no_section",
    }

    def __init__(self, client: BotEngineClient) -> None:
        self.client = client

        self.max_text_start_chars = int(
            getattr(settings, "hybrid_section_tree_max_text_start_chars", 900)
        )
        self.max_text_end_chars = int(
            getattr(settings, "hybrid_section_tree_max_text_end_chars", 350)
        )
        self.max_raw_path_items = int(
            getattr(settings, "hybrid_section_tree_max_raw_path_items", 6)
        )
        self.max_section_path_items = int(
            getattr(settings, "hybrid_section_tree_max_section_path_items", 4)
        )
        self.max_item_chars = int(
            getattr(settings, "hybrid_section_tree_max_item_chars", 160)
        )

    async def enrich_result(self, result: dict[str, Any]) -> dict[str, Any]:
        if not bool(getattr(settings, "hybrid_section_tree_enabled", True)):
            result.setdefault("stats", {})["section_tree"] = {
                "enabled": False,
                "reason": "disabled",
            }
            return result

        chunks = result.get("chunks") or []
        if not isinstance(chunks, list) or not chunks:
            result.setdefault("stats", {})["section_tree"] = {
                "enabled": True,
                "skipped": True,
                "reason": "no_chunks",
            }
            return result

        manifest = self._build_manifest(chunks)

        if not manifest.get("section_candidates"):
            result.setdefault("stats", {})["section_tree"] = {
                "enabled": True,
                "skipped": True,
                "reason": "no_section_candidates",
                "manifest_chunks": len(manifest.get("chunks") or []),
                "candidate_count": 0,
            }
            return result

        prompt = self._build_prompt(
            source_name=str(result.get("source_name") or ""),
            manifest=manifest,
        )

        provider = (
            getattr(settings, "hybrid_section_tree_llm_provider", None)
            or getattr(settings, "hybrid_layout_llm_provider", None)
            or getattr(settings, "text_llm_provider", None)
        )

        model = (
            getattr(settings, "hybrid_section_tree_llm_model", None)
            or getattr(settings, "hybrid_layout_llm_model", None)
            or getattr(settings, "llm_model", None)
        )

        assignments: dict[int, dict[str, Any]] = {}
        parse_error: str | None = None

        try:
            with llm_call_agent("section_tree_agent"):
                raw_response = await self.client.call_text_llm(
                    prompt,
                    provider=provider,
                    model=model,
                )

            parsed = self._parse_json_object(raw_response)
            assignments = self._parse_assignments(parsed, manifest)

        except Exception as exc:
            parse_error = str(exc)[:500]

        updated_chunks, apply_stats = self._apply_assignments(
            chunks=chunks,
            assignments=assignments,
            manifest=manifest,
        )

        result["chunks"] = updated_chunks
        self._update_context_units(result)

        stats = result.setdefault("stats", {})
        stats["section_tree"] = {
            "enabled": True,
            "provider": provider,
            "model": model,
            "mode": "parent_current_action_state_machine",
            "manifest_chunks": len(manifest.get("chunks") or []),
            "candidate_count": len(manifest.get("section_candidates") or []),
            "assigned_chunks": len(assignments),
            "parse_error": parse_error,
            **apply_stats,
        }

        return result

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------

    def _build_manifest(self, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        raw_candidates = self._collect_section_candidates(chunks)

        candidate_by_key: dict[str, dict[str, Any]] = {}

        for row in raw_candidates:
            key = self._normalize_key(row["text"])

            if key not in candidate_by_key:
                candidate_by_key[key] = row
                continue

            existing = candidate_by_key[key]
            existing["evidence_count"] = int(existing.get("evidence_count") or 1) + int(
                row.get("evidence_count") or 1
            )

            existing_orders = existing.get("orders") or []
            new_orders = row.get("orders") or []
            merged_orders = []
            for x in existing_orders + new_orders:
                ox = self._order_to_int(x)
                if ox is not None:
                    merged_orders.append(ox)
            existing["orders"] = sorted(set(merged_orders))

            existing_sources = existing.get("sources") or []
            source = row.get("source")
            if source and source not in existing_sources:
                existing_sources.append(source)
            existing["sources"] = existing_sources

            first_existing = self._order_to_int(existing.get("first_seen_order"))
            first_new = self._order_to_int(row.get("first_seen_order"))
            if first_existing is None or (
                first_new is not None and first_new < first_existing
            ):
                existing["first_seen_order"] = first_new

        candidates: list[dict[str, Any]] = []

        for idx, row in enumerate(candidate_by_key.values(), start=1):
            c = dict(row)
            c["candidate_id"] = f"sec_cand_{idx:04d}"
            c["candidate_kind"] = self._infer_candidate_kind(str(c.get("text") or ""))
            c["level_hint"] = self._infer_level_hint(str(c.get("text") or ""))
            candidates.append(c)

        text_to_id = {
            self._normalize_key(str(c.get("text") or "")): str(c.get("candidate_id"))
            for c in candidates
            if c.get("candidate_id")
        }
        id_to_candidate = {
            str(c.get("candidate_id")): c
            for c in candidates
            if c.get("candidate_id")
        }

        chunk_items: list[dict[str, Any]] = []

        for chunk in chunks:
            metadata = chunk.get("metadata") or {}
            text = self._strip_noise_markers(str(chunk.get("text") or "")).strip()

            visible_parent_ids: list[str] = []
            visible_current_ids: list[str] = []

            def add_visible_candidate(cid: str | None, *, allow_parent: bool, allow_current: bool) -> None:
                if not cid:
                    return

                candidate = id_to_candidate.get(cid)
                if not candidate:
                    return

                kind = str(candidate.get("candidate_kind") or "")

                if allow_parent and kind == "parent_heading" and cid not in visible_parent_ids:
                    visible_parent_ids.append(cid)

                if allow_current and kind in {"current_heading", "generic_heading"} and cid not in visible_current_ids:
                    visible_current_ids.append(cid)

            # Clean section_path can expose both parent and current candidates.
            values = metadata.get("section_path")
            if isinstance(values, list):
                for item in values:
                    key = self._normalize_key(str(item or ""))
                    cid = text_to_id.get(key)
                    add_visible_candidate(cid, allow_parent=True, allow_current=True)

            # raw_section_path is allowed ONLY for parent_heading.
            # This fixes parent transitions when a new chapter is known structurally
            # but does not appear at the exact chunk start.
            raw_values = metadata.get("raw_section_path")
            if isinstance(raw_values, list):
                for item in raw_values:
                    key = self._normalize_key(str(item or ""))
                    cid = text_to_id.get(key)
                    add_visible_candidate(cid, allow_parent=True, allow_current=False)

            # Start boundary can expose both parent and current.
            for line in self._extract_start_candidate_lines(text):
                key = self._normalize_key(line)
                cid = text_to_id.get(key)
                add_visible_candidate(cid, allow_parent=True, allow_current=True)

            visible_candidate_ids = []
            for cid in visible_parent_ids + visible_current_ids:
                if cid not in visible_candidate_ids:
                    visible_candidate_ids.append(cid)

            visible_parent_candidates = []
            for cid in visible_parent_ids[:8]:
                candidate = id_to_candidate.get(cid)
                if not candidate:
                    continue
                visible_parent_candidates.append(
                    {
                        "candidate_id": cid,
                        "text": candidate.get("text"),
                        "candidate_kind": candidate.get("candidate_kind"),
                        "level_hint": candidate.get("level_hint"),
                        "source": candidate.get("source"),
                    }
                )

            visible_current_candidates = []
            for cid in visible_current_ids[:10]:
                candidate = id_to_candidate.get(cid)
                if not candidate:
                    continue
                visible_current_candidates.append(
                    {
                        "candidate_id": cid,
                        "text": candidate.get("text"),
                        "candidate_kind": candidate.get("candidate_kind"),
                        "level_hint": candidate.get("level_hint"),
                        "source": candidate.get("source"),
                    }
                )

            visible_candidates = visible_parent_candidates + visible_current_candidates

            chunk_items.append(
                {
                    "order": chunk.get("order"),
                    "chunk_id": chunk.get("chunk_id"),
                    "title": self._one_line(str(chunk.get("title") or ""))[:180],
                    "visible_candidate_ids": visible_candidate_ids[:18],
                    "visible_parent_ids": visible_parent_ids[:8],
                    "visible_current_ids": visible_current_ids[:10],
                    "visible_candidates": visible_candidates,
                    "visible_parent_candidates": visible_parent_candidates,
                    "visible_current_candidates": visible_current_candidates,
                    "page_start": metadata.get("page_start"),
                    "page_end": metadata.get("page_end"),
                    "line_start": metadata.get("line_start"),
                    "line_end": metadata.get("line_end"),
                    "starts_with_heading": metadata.get("starts_with_heading"),
                    "text_start": self._one_line(text[: self.max_text_start_chars]),
                    "text_end": self._one_line(text[-self.max_text_end_chars :]),
                }
            )

        return {
            "section_candidates": candidates,
            "chunks": chunk_items,
            "rules": {
                "selection_mode": "parent_current_action",
                "max_section_path_items": self.max_section_path_items,
                "valid_actions": sorted(self._VALID_ACTIONS),
            },
        }

    def _collect_section_candidates(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []

        for chunk in chunks:
            metadata = chunk.get("metadata") or {}
            order = self._order_to_int(chunk.get("order"))

            for field_name in ("section_path", "raw_section_path"):
                values = metadata.get(field_name)
                if not isinstance(values, list):
                    continue

                for depth, item in enumerate(values[: self.max_raw_path_items]):
                    text = self._clean_candidate_text(str(item or ""))
                    if not self._is_candidate_shape_valid(text):
                        continue

                    rows.append(
                        {
                            "text": text,
                            "source": field_name,
                            "sources": [field_name],
                            "first_seen_order": order,
                            "orders": [order] if order is not None else [],
                            "suggested_depth": depth,
                            "evidence_count": 1,
                        }
                    )

            chunk_text = self._strip_noise_markers(str(chunk.get("text") or "")).strip()
            for line in self._extract_start_candidate_lines(chunk_text):
                if not self._is_candidate_shape_valid(line):
                    continue

                rows.append(
                    {
                        "text": line,
                        "source": "chunk_start_line",
                        "sources": ["chunk_start_line"],
                        "first_seen_order": order,
                        "orders": [order] if order is not None else [],
                        "suggested_depth": None,
                        "evidence_count": 1,
                    }
                )

        return rows

    def _extract_start_candidate_lines(self, text: str) -> list[str]:
        lines = [
            self._clean_candidate_text(x)
            for x in str(text or "").splitlines()
        ]
        lines = [x for x in lines if x]

        # Start only. End-boundary may contain next heading.
        boundary_lines = lines[:10]

        result: list[str] = []
        seen: set[str] = set()

        for line in boundary_lines:
            if not self._is_candidate_shape_valid(line):
                continue

            key = self._normalize_key(line)
            if key in seen:
                continue

            seen.add(key)
            result.append(line)

        return result

    # ------------------------------------------------------------------
    # Prompt + parse
    # ------------------------------------------------------------------

    def _build_prompt(self, *, source_name: str, manifest: dict[str, Any]) -> str:
        manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2)

        return f"""
You are SectionTreeAgent for a production RAG ingestion pipeline.

Goal:
Resolve a clean hierarchical section_path for each chunk using a state machine.

You do NOT write section_path text directly.
You only choose candidate IDs and an action.

State model:
- parent_candidate_id = stable parent heading, e.g. chapter / part / major section.
- current_candidate_id = current local heading, e.g. article / clause / subsection.
- action controls how to update the previous state.

Valid actions:
1. new_parent
   - Use when a new parent/chapter/major section starts.
   - parent_candidate_id should be set.
   - current_candidate_id is optional.

2. new_current
   - Use when the same parent continues but a new article/clause/subsection starts.
   - current_candidate_id should be set.
   - parent_candidate_id may be null, meaning keep previous parent.

3. continue_current
   - Use when the chunk continues the same current article/subsection.
   - Usually both IDs are null.

4. continue_parent
   - Use when the chunk is still inside the same parent/chapter, but the previous current article/subsection no longer represents it well.
   - This clears current_candidate_id and keeps only the parent.

5. no_section
   - Use only if no reliable section context exists.

Strict constraints:
- current_candidate_id MUST be from the same chunk's visible_current_candidates.
- parent_candidate_id SHOULD be from the same chunk's visible_parent_candidates when a new parent is visible.
- parent_candidate_id may also be a previously active parent candidate when continuing.
- Do NOT use future candidates.
- Do NOT generate free-form section titles.
- Do NOT copy arbitrary text from text_start/text_end.
- Do NOT put sibling headings into a hierarchy.
- If several same-level article headings appear, choose only the one that best represents the chunk start.
- If a visible candidate is a body fragment, list item, table cell, formula, partial sentence, or OCR fragment, do not select it.
- If uncertain, prefer continue_current or continue_parent over choosing a suspicious candidate.
- If the chunk starts with a parent heading, use action=new_parent.
- If the chunk starts with an article/clause heading under an active parent, use action=new_current.
- If the chunk starts in the middle of text/list/paragraph and no new valid heading appears, use continue_current or continue_parent.

Output JSON only.

Return exactly this JSON shape:
{{
  "chunk_sections": [
    {{
      "order": 1,
      "parent_candidate_id": "sec_cand_0001",
      "current_candidate_id": "sec_cand_0002",
      "action": "new_parent",
      "confidence": 0.0,
      "reason": "short reason"
    }}
  ]
}}

source_name: {source_name}

manifest:
{manifest_json}
""".strip()

    def _parse_json_object(self, raw: str) -> dict[str, Any]:
        text = (raw or "").strip()

        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)

        start = text.find("{")
        end = text.rfind("}")

        if start < 0 or end < 0 or end <= start:
            raise ValueError("No JSON object found in SectionTreeAgent response")

        return json.loads(text[start : end + 1])

    def _parse_assignments(
        self,
        data: dict[str, Any],
        manifest: dict[str, Any],
    ) -> dict[int, dict[str, Any]]:
        candidate_map = {
            str(c.get("candidate_id")): c
            for c in manifest.get("section_candidates", [])
            if c.get("candidate_id")
        }

        visible_ids_by_order: dict[int, set[str]] = {}
        visible_parent_ids_by_order: dict[int, set[str]] = {}
        visible_current_ids_by_order: dict[int, set[str]] = {}

        for chunk_row in manifest.get("chunks", []):
            order_key = self._order_to_int(chunk_row.get("order"))
            if order_key is None:
                continue

            visible_ids_by_order[order_key] = {
                str(x)
                for x in (chunk_row.get("visible_candidate_ids") or [])
            }
            visible_parent_ids_by_order[order_key] = {
                str(x)
                for x in (chunk_row.get("visible_parent_ids") or [])
            }
            visible_current_ids_by_order[order_key] = {
                str(x)
                for x in (chunk_row.get("visible_current_ids") or [])
            }

        seen_candidate_ids_by_order: dict[int, set[str]] = {}
        all_orders = [
            self._order_to_int(x.get("order"))
            for x in manifest.get("chunks", [])
        ]
        all_orders = [x for x in all_orders if x is not None]

        for order in all_orders:
            seen: set[str] = set()
            for cid, cand in candidate_map.items():
                first_seen = self._order_to_int(cand.get("first_seen_order"))
                if first_seen is None:
                    continue
                if first_seen <= order:
                    seen.add(cid)
            seen_candidate_ids_by_order[order] = seen

        rows = data.get("chunk_sections") or []
        if not isinstance(rows, list):
            return {}

        result: dict[int, dict[str, Any]] = {}

        for row in rows:
            if not isinstance(row, dict):
                continue

            order = self._order_to_int(row.get("order"))
            if order is None:
                continue

            visible_ids = visible_ids_by_order.get(order, set())
            visible_parent_ids = visible_parent_ids_by_order.get(order, set())
            visible_current_ids = visible_current_ids_by_order.get(order, set())
            seen_ids = seen_candidate_ids_by_order.get(order, set())

            action = str(row.get("action") or "").strip()
            if action not in self._VALID_ACTIONS:
                action = "continue_current"

            parent_id = self._normalize_candidate_id(row.get("parent_candidate_id"))
            current_id = self._normalize_candidate_id(row.get("current_candidate_id"))

            valid_parent_id: str | None = None
            valid_current_id: str | None = None

            if parent_id:
                candidate = candidate_map.get(parent_id)
                if (
                    candidate
                    and self._can_be_parent_candidate(candidate)
                    and (
                        parent_id in visible_parent_ids
                        or parent_id in seen_ids
                    )
                ):
                    valid_parent_id = parent_id

            if current_id:
                candidate = candidate_map.get(current_id)
                if (
                    candidate
                    and current_id in visible_current_ids
                    and self._can_be_current_candidate(candidate)
                ):
                    valid_current_id = current_id

            try:
                confidence = float(row.get("confidence", 0.0))
            except Exception:
                confidence = 0.0

            result[order] = {
                "action": action,
                "parent_candidate_id": valid_parent_id,
                "current_candidate_id": valid_current_id,
                "confidence": max(0.0, min(1.0, confidence)),
                "reason": self._one_line(str(row.get("reason") or ""))[:240],
                "raw_parent_candidate_id": parent_id,
                "raw_current_candidate_id": current_id,
            }

        return result

    # ------------------------------------------------------------------
    # Apply state machine
    # ------------------------------------------------------------------

    def _apply_assignments(
        self,
        *,
        chunks: list[dict[str, Any]],
        assignments: dict[int, dict[str, Any]],
        manifest: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        candidate_map = {
            str(c.get("candidate_id")): c
            for c in manifest.get("section_candidates", [])
            if c.get("candidate_id")
        }

        updated: list[dict[str, Any]] = []

        active_parent_id: str | None = None
        active_current_id: str | None = None

        visible_parent_ids_by_order: dict[int, list[str]] = {}
        for chunk_row in manifest.get("chunks", []):
            order_key = self._order_to_int(chunk_row.get("order"))
            if order_key is None:
                continue
            visible_parent_ids_by_order[order_key] = [
                str(x)
                for x in (chunk_row.get("visible_parent_ids") or [])
            ]

        forced_parent_transitions = 0

        changed_chunks = 0
        assigned_chunks = 0
        missing_assignments = 0

        new_parent_actions = 0
        new_current_actions = 0
        continue_current_actions = 0
        continue_parent_actions = 0
        no_section_actions = 0

        accepted_parent_ids = 0
        accepted_current_ids = 0
        carried_forward_chunks = 0
        empty_after_filter = 0

        rejected_parent_ids = 0
        rejected_current_ids = 0

        for chunk_in in chunks:
            chunk = dict(chunk_in)
            metadata = dict(chunk.get("metadata") or {})

            order = self._order_to_int(chunk.get("order"))
            old_path = self._safe_str_list(
                metadata.get("section_path"),
                max_items=self.max_section_path_items,
            )

            assigned = assignments.get(order) if order is not None else None

            if assigned is None:
                missing_assignments += 1
                action = "continue_current"
                parent_id = None
                current_id = None
                confidence = None
                reason = None
                raw_parent_id = None
                raw_current_id = None
            else:
                assigned_chunks += 1
                action = assigned.get("action") or "continue_current"
                parent_id = assigned.get("parent_candidate_id")
                current_id = assigned.get("current_candidate_id")
                confidence = assigned.get("confidence")
                reason = assigned.get("reason")
                raw_parent_id = assigned.get("raw_parent_candidate_id")
                raw_current_id = assigned.get("raw_current_candidate_id")

                if raw_parent_id and not parent_id:
                    rejected_parent_ids += 1
                if raw_current_id and not current_id:
                    rejected_current_ids += 1

            # Deterministic guard:
            # If this chunk exposes a visible parent heading and it differs from the
            # active parent, trust the structural parent and force parent transition.
            if order is not None:
                visible_parent_ids = visible_parent_ids_by_order.get(order, [])
                if visible_parent_ids:
                    best_visible_parent_id = visible_parent_ids[0]
                    if best_visible_parent_id != active_parent_id:
                        parent_id = best_visible_parent_id
                        action = "new_parent"
                        active_current_id = None
                        forced_parent_transitions += 1

            if action == "new_parent":
                new_parent_actions += 1

                if parent_id:
                    active_parent_id = parent_id
                    active_current_id = current_id
                    accepted_parent_ids += 1
                    if current_id:
                        accepted_current_ids += 1
                elif current_id:
                    # If LLM failed to provide a valid parent but current is valid,
                    # keep current under existing parent if available.
                    active_current_id = current_id
                    accepted_current_ids += 1
                else:
                    carried_forward_chunks += 1

            elif action == "new_current":
                new_current_actions += 1

                if parent_id:
                    active_parent_id = parent_id
                    accepted_parent_ids += 1

                if current_id:
                    active_current_id = current_id
                    accepted_current_ids += 1
                else:
                    carried_forward_chunks += 1

            elif action == "continue_parent":
                continue_parent_actions += 1

                if parent_id:
                    active_parent_id = parent_id
                    accepted_parent_ids += 1

                active_current_id = None
                carried_forward_chunks += 1

            elif action == "no_section":
                no_section_actions += 1

                active_parent_id = None
                active_current_id = None

            else:
                continue_current_actions += 1

                if parent_id:
                    active_parent_id = parent_id
                    accepted_parent_ids += 1

                if current_id:
                    active_current_id = current_id
                    accepted_current_ids += 1

                carried_forward_chunks += 1

            new_path = self._compose_path(
                active_parent_id=active_parent_id,
                active_current_id=active_current_id,
                candidate_map=candidate_map,
                fallback_path=old_path,
            )

            if not new_path:
                empty_after_filter += 1
                chunk["metadata"] = metadata
                updated.append(chunk)
                continue

            if old_path != new_path:
                metadata["section_path_before_section_tree"] = old_path
                metadata["section_path"] = new_path
                metadata["section_path_source"] = "section_tree_agent"
                metadata["section_tree_action"] = action
                metadata["section_tree_parent_candidate_id"] = active_parent_id
                metadata["section_tree_current_candidate_id"] = active_current_id
                metadata["section_tree_selected_parent_candidate_id"] = parent_id
                metadata["section_tree_selected_current_candidate_id"] = current_id
                metadata["section_tree_confidence"] = confidence
                metadata["section_tree_reason"] = reason
                changed_chunks += 1
            else:
                metadata["section_path_source"] = metadata.get("section_path_source") or "existing_clean_path"
                metadata["section_tree_action"] = action
                metadata["section_tree_parent_candidate_id"] = active_parent_id
                metadata["section_tree_current_candidate_id"] = active_current_id

            chunk["metadata"] = metadata
            chunk = self._rebuild_embedding_text(chunk)
            updated.append(chunk)

        return updated, {
            "changed_chunks": changed_chunks,
            "assigned_chunks_applied": assigned_chunks,
            "missing_assignments": missing_assignments,
            "new_parent_actions": new_parent_actions,
            "new_current_actions": new_current_actions,
            "continue_current_actions": continue_current_actions,
            "continue_parent_actions": continue_parent_actions,
            "no_section_actions": no_section_actions,
            "accepted_parent_ids": accepted_parent_ids,
            "accepted_current_ids": accepted_current_ids,
            "rejected_parent_ids": rejected_parent_ids,
            "rejected_current_ids": rejected_current_ids,
            "carried_forward_chunks": carried_forward_chunks,
            "forced_parent_transitions": forced_parent_transitions,
            "empty_after_filter": empty_after_filter,
        }

    def _compose_path(
        self,
        *,
        active_parent_id: str | None,
        active_current_id: str | None,
        candidate_map: dict[str, dict[str, Any]],
        fallback_path: list[str],
    ) -> list[str]:
        parts: list[str] = []

        parent_text = self._candidate_text(candidate_map, active_parent_id)
        current_text = self._candidate_text(candidate_map, active_current_id)

        if parent_text:
            parts.append(parent_text)

        if current_text and self._normalize_key(current_text) != self._normalize_key(parent_text):
            parts.append(current_text)

        parts = [
            x for x in parts
            if self._is_candidate_shape_valid(x)
        ][: self.max_section_path_items]

        if parts:
            return parts

        fallback = [
            x for x in fallback_path
            if self._is_candidate_shape_valid(x)
        ][: self.max_section_path_items]

        return fallback

    # ------------------------------------------------------------------
    # Context unit + embedding rebuild
    # ------------------------------------------------------------------

    def _update_context_units(self, result: dict[str, Any]) -> None:
        context_units = result.get("context_units")
        chunks = result.get("chunks") or []

        if not isinstance(context_units, list) or not context_units:
            return

        chunks_by_id = {
            str(c.get("chunk_id")): c
            for c in chunks
            if c.get("chunk_id")
        }

        for ctx in context_units:
            if not isinstance(ctx, dict):
                continue

            child_ids = ctx.get("child_chunk_ids") or []
            child_paths: list[list[str]] = []

            for cid in child_ids:
                child = chunks_by_id.get(str(cid))
                if not child:
                    continue

                path = self._safe_str_list(
                    (child.get("metadata") or {}).get("section_path"),
                    max_items=self.max_section_path_items,
                )
                if path:
                    child_paths.append(path)

            if not child_paths:
                continue

            common = self._common_prefix(child_paths)
            if not common:
                common = child_paths[0]

            old_path = self._safe_str_list(
                ctx.get("section_path"),
                max_items=self.max_section_path_items,
            )

            if old_path != common:
                ctx["section_path_before_section_tree"] = old_path
                ctx["section_path"] = common
                ctx["embedding_text"] = self._rebuild_context_embedding_text(ctx)

    def _common_prefix(self, paths: list[list[str]]) -> list[str]:
        if not paths:
            return []

        shortest = min(len(p) for p in paths)
        common: list[str] = []

        for i in range(shortest):
            value = paths[0][i]
            if all(len(p) > i and p[i] == value for p in paths):
                common.append(value)
            else:
                break

        return common

    def _rebuild_context_embedding_text(self, ctx: dict[str, Any]) -> str:
        parts: list[str] = []

        title = self._one_line(str(ctx.get("title") or ""))
        summary = self._strip_noise_markers(str(ctx.get("summary") or "").strip())
        section_path = self._safe_str_list(
            ctx.get("section_path"),
            max_items=self.max_section_path_items,
        )

        self._append_unique_part(parts, title)

        if section_path:
            self._append_unique_part(parts, " > ".join(section_path))

        self._append_unique_part(parts, summary)

        return "\n\n".join(parts).strip()

    def _rebuild_embedding_text(self, chunk: dict[str, Any]) -> dict[str, Any]:
        chunk = dict(chunk)
        metadata = dict(chunk.get("metadata") or {})

        title = self._one_line(str(chunk.get("title") or ""))
        section_path = self._safe_str_list(
            metadata.get("section_path"),
            max_items=self.max_section_path_items,
        )
        summary = self._strip_noise_markers(str(chunk.get("summary") or "").strip())
        text = self._strip_noise_markers(str(chunk.get("text") or "").strip())

        keywords = chunk.get("keywords") or []
        if not isinstance(keywords, list):
            keywords = [keywords]
        keywords = [self._one_line(str(k)) for k in keywords if str(k).strip()]
        keywords = keywords[:20]

        parts: list[str] = []
        self._append_unique_part(parts, title)

        if section_path:
            self._append_unique_part(parts, " > ".join(section_path))

        self._append_unique_part(parts, summary)

        if keywords:
            self._append_unique_part(parts, "کلمات کلیدی: " + "، ".join(keywords))

        self._append_unique_part(parts, text)

        rebuilt = self._strip_noise_markers("\n\n".join(parts).strip())

        if rebuilt:
            old_embedding = str(chunk.get("embedding_text") or "")
            if rebuilt != old_embedding:
                chunk["embedding_text"] = rebuilt
                metadata["embedding_text_rebuilt_after_section_tree"] = True
                chunk["metadata"] = metadata

        return chunk

    # ------------------------------------------------------------------
    # Candidate validation
    # ------------------------------------------------------------------

    def _is_candidate_shape_valid(self, line: str | None) -> bool:
        line = self._clean_candidate_text(str(line or ""))
        if not line:
            return False

        if self._MARKER_LINE_RE.match(line):
            return False

        if len(line) > self.max_item_chars:
            return False

        if re.fullmatch(r"[\d۰-۹٠-٩]+", line):
            return False

        if re.fullmatch(r"[-–—_*•●▪▫=]+", line):
            return False

        if re.match(r"^\s*[-–—*•●▪▫]\s+", line):
            return False

        if re.match(r"^\(?[\d۰-۹٠-٩]{1,3}\)?[.)]\s+", line):
            return False

        if re.match(r"^\(?[A-Za-zآ-ی]\)?\s*[-.)]\s+", line):
            return False

        if line.startswith((")", "]", "}", "»")):
            return False

        words = line.split()

        if len(words) <= 1:
            return False

        if len(words) > 18:
            return False

        if line.endswith((".", "؟", "?", "!", "！")):
            return False

        punctuation_count = sum(
            line.count(ch)
            for ch in [".", "،", ",", "؛", ";"]
        )
        if punctuation_count >= 3:
            return False

        has_structural_signal = bool(
            re.search(r"[-–—:：]", line)
            or re.match(r"^[\d۰-۹٠-٩]+[.)-]", line)
            or re.match(r"^[A-Za-zآ-ی]+\s+[\d۰-۹٠-٩]+[.)-]", line)
            or self._PARENT_HEADING_RE.match(line)
            or self._CURRENT_HEADING_RE.match(line)
        )

        if not has_structural_signal and len(words) > 7:
            return False

        return True

    def _infer_candidate_kind(self, text: str) -> str:
        text = self._clean_candidate_text(text)

        if self._PARENT_HEADING_RE.match(text):
            return "parent_heading"

        if self._CURRENT_HEADING_RE.match(text):
            return "current_heading"

        return "generic_heading"

    def _infer_level_hint(self, text: str) -> int:
        kind = self._infer_candidate_kind(text)

        if kind == "parent_heading":
            return 1

        if kind == "current_heading":
            return 2

        return 3

    def _can_be_parent_candidate(self, candidate: dict[str, Any]) -> bool:
        kind = str(candidate.get("candidate_kind") or "")
        return kind in {"parent_heading", "generic_heading"}

    def _can_be_current_candidate(self, candidate: dict[str, Any]) -> bool:
        kind = str(candidate.get("candidate_kind") or "")
        return kind in {"current_heading", "generic_heading"}

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def _candidate_text(
        self,
        candidate_map: dict[str, dict[str, Any]],
        candidate_id: str | None,
    ) -> str | None:
        if not candidate_id:
            return None

        candidate = candidate_map.get(str(candidate_id))
        if not candidate:
            return None

        text = self._clean_candidate_text(str(candidate.get("text") or ""))
        if not text:
            return None

        return text

    def _normalize_candidate_id(self, value: Any) -> str | None:
        if value is None:
            return None

        text = str(value).strip()

        if not text or text.lower() in {"null", "none", "nil"}:
            return None

        return text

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

            if len(text) > self.max_item_chars:
                text = text[: self.max_item_chars].rstrip()

            key = self._normalize_key(text)
            if key in seen:
                continue

            seen.add(key)
            result.append(text)

            if len(result) >= max_items:
                break

        return result

    def _append_unique_part(self, parts: list[str], value: str | None) -> None:
        text = self._strip_noise_markers(str(value or "").strip())
        if not text:
            return

        key = self._normalize_key(text)
        for existing in parts:
            if self._normalize_key(existing) == key:
                return

        parts.append(text)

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

    def _order_to_int(self, value: Any) -> int | None:
        if isinstance(value, int):
            return value

        try:
            return int(value)
        except Exception:
            return None
