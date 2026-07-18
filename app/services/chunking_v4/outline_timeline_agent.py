from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient

from .outline_timeline_validator import OutlineTimelineValidator


class OutlineTimelineAgentV4:
    """
    Builds parent outline timeline from clean atomic-unit manifest.

    Policy:
    - LLM agent output is important and must be valid.
    - Fallback is allowed only when LLM is explicitly disabled, or for later minor repair stages.
    - Empty / unusable / very incomplete LLM output is agent failure.
    - Large manifests are processed window-by-window, then merged and validated globally.
    """

    def __init__(self, client: BotEngineClient) -> None:
        self.client = client
        self.validator = OutlineTimelineValidator()
        self.max_retries = max(1, int(getattr(settings, "hybrid_v4_outline_llm_max_retries", 3)))
        self.retry_base_delay_seconds = float(getattr(settings, "hybrid_v4_outline_retry_base_delay_seconds", 3.0))

        self.window_enabled = bool(getattr(settings, "hybrid_v4_outline_window_enabled", True))
        self.window_threshold_units = int(getattr(settings, "hybrid_v4_outline_window_threshold_units", 220))
        self.window_unit_limit = int(getattr(settings, "hybrid_v4_outline_window_unit_limit", 140))
        self.window_overlap_units = int(getattr(settings, "hybrid_v4_outline_window_overlap_units", 12))

        self.min_evidence_for_ratio_gate = int(getattr(settings, "hybrid_v4_outline_min_evidence_for_ratio_gate", 3))
        self.min_formal_item_ratio = float(getattr(settings, "hybrid_v4_outline_min_llm_item_ratio", 0.50))
        self.min_derived_item_ratio = float(getattr(settings, "hybrid_v4_outline_min_derived_item_ratio", 0.10))
        self.min_strong_derived_for_gate = int(getattr(settings, "hybrid_v4_outline_min_strong_derived_for_gate", 3))
        self.min_strong_derived_item_ratio = float(getattr(settings, "hybrid_v4_outline_min_strong_derived_item_ratio", 0.35))

    async def build_timeline(self, *, manifest: dict[str, Any]) -> dict[str, Any]:
        provider = (
            getattr(settings, "hybrid_outline_timeline_llm_provider", None)
            or getattr(settings, "hybrid_layout_llm_provider", None)
            or getattr(settings, "text_llm_provider", None)
        )
        model = (
            getattr(settings, "hybrid_outline_timeline_llm_model", None)
            or getattr(settings, "hybrid_layout_llm_model", None)
            or getattr(settings, "llm_model", None)
        )

        enabled = bool(getattr(settings, "hybrid_v4_outline_llm_enabled", True))
        manifest = self._enrich_manifest_with_derived_candidates(manifest)

        units = manifest.get("units") or []
        raw_response = ""
        timeline: dict[str, Any]

        if enabled:
            if self.window_enabled and len(units) > self.window_threshold_units:
                timeline, raw_response = await self._build_windowed_timeline(
                    manifest=manifest,
                    provider=provider,
                    model=model,
                )
            else:
                timeline, raw_response = await self._build_single_timeline(
                    manifest=manifest,
                    provider=provider,
                    model=model,
                )
        else:
            timeline = self._fallback_from_formal_evidence(manifest)
            timeline["fallback_used"] = True
            timeline["fallback_reason"] = "outline_llm_disabled"

        outline_items = timeline.get("outline_items") or []

        if not outline_items:
            if enabled:
                error_payload = {
                    "stage": "outline_timeline_agent",
                    "reason": "empty_llm_outline_items",
                    "provider": provider,
                    "model": model,
                    "raw_response_preview": raw_response[:1200],
                    "formal_parent_heading_evidence": len(manifest.get("formal_parent_heading_evidence") or []),
                    "derived_parent_heading_candidates": len(manifest.get("derived_parent_heading_candidates") or []),
                    "manifest_units": len(manifest.get("units") or []),
                    "total_units": manifest.get("total_units"),
                    "source_name": manifest.get("source_name"),
                }
                raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}")

        self._validate_global_llm_completeness_or_fail(
            timeline=timeline,
            manifest=manifest,
            raw_response=raw_response,
            provider=provider,
            model=model,
            enabled=enabled,
        )

        validation = self.validator.validate(timeline=timeline, manifest=manifest)
        timeline["validation"] = validation
        derived_candidates = manifest.get("derived_parent_heading_candidates") or []
        timeline["mode"] = "atomic_manifest_to_parent_timeline_v4"
        timeline["provider"] = provider
        timeline["model"] = model
        timeline["raw_response_preview"] = raw_response[:2500]
        timeline["derived_parent_heading_candidates_count"] = len(derived_candidates)
        timeline["strong_derived_parent_heading_candidates_count"] = sum(
            1 for item in derived_candidates if str(item.get("strength") or "").lower() == "strong"
        )

        return timeline

    async def _build_single_timeline(
        self,
        *,
        manifest: dict[str, Any],
        provider: str | None,
        model: str | None,
    ) -> tuple[dict[str, Any], str]:
        raw_response = ""

        try:
            prompt = self._build_prompt(manifest)
            raw_response = await self._call_llm_with_retry(prompt=prompt, provider=provider, model=model)
            parsed = self._parse_json_object(raw_response)
            timeline = parsed if isinstance(parsed, dict) else {}
        except Exception as exc:
            error_payload = {
                "stage": "outline_timeline_agent",
                "reason": "single_llm_call_or_parse_failed",
                "provider": provider,
                "model": model,
                "error": str(exc),
                "raw_response_preview": raw_response[:1200],
                "source_name": manifest.get("source_name"),
            }
            raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}") from exc

        timeline["agent_mode"] = "single_manifest"
        return timeline, raw_response

    async def _build_windowed_timeline(
        self,
        *,
        manifest: dict[str, Any],
        provider: str | None,
        model: str | None,
    ) -> tuple[dict[str, Any], str]:
        windows = self._split_manifest_windows(manifest)

        if not windows:
            raise RuntimeError(
                "OutlineTimelineAgentV4 failed: "
                "{'stage':'outline_timeline_agent','reason':'no_windows_created'}"
            )

        all_items: list[dict[str, Any]] = []
        raw_parts: list[str] = []
        window_stats: list[dict[str, Any]] = []

        for window in windows:
            win = window.get("window") or {}
            window_index = int(win.get("window_index") or 0)

            raw_response = ""
            try:
                prompt = self._build_prompt(window)
                raw_response = await self._call_llm_with_retry(prompt=prompt, provider=provider, model=model)
                parsed = self._parse_json_object(raw_response)
                if not isinstance(parsed, dict):
                    parsed = {}
            except Exception as exc:
                error_payload = {
                    "stage": "outline_timeline_agent",
                    "reason": "window_llm_call_or_parse_failed",
                    "window_index": window_index,
                    "provider": provider,
                    "model": model,
                    "error": str(exc),
                    "raw_response_preview": raw_response[:1200],
                    "source_name": manifest.get("source_name"),
                }
                raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}") from exc

            items = parsed.get("outline_items") or []

            self._validate_window_llm_output_or_fail(
                window_manifest=window,
                outline_items=items,
                raw_response=raw_response,
                provider=provider,
                model=model,
            )

            normalized_items = self._normalize_window_items(window_manifest=window, outline_items=items)
            all_items.extend(normalized_items)

            raw_parts.append(f"--- WINDOW {window_index} ---\n{raw_response[:1200]}")

            expected_formal = self._count_candidates_in_output_range(
                window_manifest=window,
                key="formal_parent_heading_evidence",
            )
            expected_derived = self._count_candidates_in_output_range(
                window_manifest=window,
                key="derived_parent_heading_candidates",
            )
            expected_strong_derived = self._count_candidates_in_output_range(
                window_manifest=window,
                key="derived_parent_heading_candidates",
                strength="strong",
            )

            window_stats.append(
                {
                    "window_index": window_index,
                    "output_start_unit_order": win.get("output_start_unit_order"),
                    "output_ends_before_unit_order": win.get("output_ends_before_unit_order"),
                    "expected_formal": expected_formal,
                    "expected_derived": expected_derived,
                    "expected_strong_derived": expected_strong_derived,
                    "llm_items": len(items),
                    "accepted_items": len(normalized_items),
                }
            )

        merged_items = self._merge_window_outline_items(
            items=all_items,
            total_units=int(manifest.get("total_units") or len(manifest.get("units") or [])),
        )

        if not merged_items:
            error_payload = {
                "stage": "outline_timeline_agent",
                "reason": "empty_merged_window_outline_items",
                "window_count": len(windows),
                "window_stats": window_stats,
                "source_name": manifest.get("source_name"),
            }
            raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}")

        timeline = {
            "outline_items": merged_items,
            "agent_mode": "windowed_manifest",
            "windowed": True,
            "window_count": len(windows),
            "window_unit_limit": self.window_unit_limit,
            "window_overlap_units": self.window_overlap_units,
            "window_stats": window_stats,
        }

        return timeline, "\n\n".join(raw_parts)

    async def _call_llm_with_retry(self, *, prompt: str, provider: str | None, model: str | None) -> str:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                return await self.client.call_text_llm(prompt, provider=provider, model=model)
            except Exception as exc:
                last_error = exc
                msg = str(exc)
                transient = (
                    "429" in msg
                    or "engine_overloaded" in msg
                    or "Model busy" in msg
                    or "timeout" in msg.lower()
                    or "temporarily" in msg.lower()
                )
                if not transient or attempt >= self.max_retries:
                    raise
                await asyncio.sleep(self.retry_base_delay_seconds * attempt)

        raise RuntimeError(f"LLM call failed: {last_error}")

    def _build_prompt(self, manifest: dict[str, Any]) -> str:
        compact = json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))
        window = manifest.get("window") or {}
        is_windowed = bool(window)

        window_contract = ""
        if is_windowed:
            window_contract = f"""
Window contract:
- This is window {window.get("window_index")} of {window.get("total_windows")}.
- The units include context overlap, but you MUST output only parent headings whose starts_at_unit_order is:
  >= {window.get("output_start_unit_order")}
  and < {window.get("output_ends_before_unit_order")}.
- Do not output headings from overlap context outside that output range.
- If there is genuinely no grounded parent heading in the output range, return {{"outline_items":[]}}.
""".strip()

        return f"""
You are OutlineTimelineAgentV4 for a production RAG ingestion pipeline.

You receive a CLEAN outline manifest built from atomic units BEFORE chunk packing.
Important: there is no final section_path yet. Do not rely on any previous chunk metadata.

Definitions:
- formal_parent_heading_evidence: high-confidence deterministic evidence extracted from document text.
- derived_parent_heading_candidates: deterministic heading candidates extracted from unit text patterns.
  Each candidate has strength:
  * strong: ماده، تبصره، فصل، بخش، باب، بند، or real numbered/legal headings. Treat these as important evidence.
  * weak: noisy hints. Use only when helpful.
- units: atomic document units with global unit_order.

Hard contract:
1. Output compact JSON only.
2. Output parent timeline ranges using global unit_order, not chunk order.
3. Every output item MUST be grounded in a unit or evidence item.
4. formal_parent_heading_evidence is authoritative. High-confidence formal evidence MUST appear unless it is a duplicate.
5. If formal evidence is empty or sparse, infer parent headings from strong derived_parent_heading_candidates and unit text.
6. Do not collapse a legal/code-like document into a single parent when multiple ماده/تبصره/فصل/بند headings exist.
7. Do not invent headings that are not grounded in the manifest.
7. Do not merge two clearly separate parent headings into one item.
8. starts_at_unit_order should normally equal the evidence/candidate unit_order.
9. ends_before_unit_order may be approximate; the system will normalize final end ranges after merge.
10. For book-like/legal documents, parent headings may be:
   - فهرست مطالب
   - پیش‌گفتار / دیباچه
   - الف- امور اداری و استخدامی
   - ب- مالی و معاملاتی
   - 1- قانون ممنوعیت ...
   - 24- نحوه اجرای ...
   - فصل ...
   - ماده ...
   - تبصره ...

{window_contract}

Return exactly:
{{
  "outline_items": [
    {{
      "outline_id": "outline_00001",
      "title": "...",
      "level": 1,
      "starts_at_unit_order": 1,
      "ends_before_unit_order": 10,
      "evidence_ids": ["phe_00001"],
      "evidence_unit_ids": ["unit_000001"],
      "confidence": 0.95,
      "reason": "short grounded reason"
    }}
  ]
}}

MANIFEST_JSON:
{compact}
""".strip()

    def _enrich_manifest_with_derived_candidates(self, manifest: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(manifest or {})
        units = [x for x in enriched.get("units") or [] if isinstance(x, dict)]
        enriched["derived_parent_heading_candidates"] = self._derive_parent_heading_candidates(units)
        if not enriched.get("total_units"):
            enriched["total_units"] = len(units)
        return enriched

    def _derive_parent_heading_candidates(self, units: list[dict[str, Any]]) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        seen: set[tuple[int, str]] = set()

        for unit in units:
            order = self._safe_int(unit.get("unit_order"))
            if order is None or order < 1:
                continue

            text = self._extract_unit_text(unit)
            title = self._clean_heading_text(text)
            unit_type = str(unit.get("unit_type") or unit.get("type") or "").strip().lower()

            # Lines from table-of-contents often look like headings but are not real body parents:
            #   1- قانون ممنوعیت ... 15
            #   الف- امور اداری و استخدامی 15
            # They must not become hard expected derived candidates.
            if self._looks_like_toc_entry(title):
                continue

            if not self._looks_like_parent_heading(title=title, unit_type=unit_type):
                continue

            strength = self._derived_candidate_strength(title=title, unit_type=unit_type)
            if strength == "ignore":
                continue

            key = (order, title)
            if key in seen:
                continue
            seen.add(key)

            candidates.append(
                {
                    "candidate_id": f"dhe_{len(candidates) + 1:05d}",
                    "unit_id": unit.get("unit_id"),
                    "unit_order": order,
                    "title": title[:220],
                    "unit_type": unit_type,
                    "strength": strength,
                    "confidence": self._heading_candidate_confidence(title=title, unit_type=unit_type),
                    "reason": f"{strength} derived deterministic heading candidate for LLM grounding",
                }
            )

        return candidates

    def _split_manifest_windows(self, manifest: dict[str, Any]) -> list[dict[str, Any]]:
        units = [x for x in manifest.get("units") or [] if isinstance(x, dict)]
        units.sort(key=lambda x: self._safe_int(x.get("unit_order")) or 0)

        if not units:
            return []

        limit = max(20, int(self.window_unit_limit))
        overlap = max(0, int(self.window_overlap_units))

        windows: list[dict[str, Any]] = []
        total_windows = (len(units) + limit - 1) // limit

        formal = [x for x in manifest.get("formal_parent_heading_evidence") or [] if isinstance(x, dict)]
        derived = [x for x in manifest.get("derived_parent_heading_candidates") or [] if isinstance(x, dict)]

        for window_index, start_idx in enumerate(range(0, len(units), limit), start=1):
            end_idx = min(len(units), start_idx + limit)

            context_start_idx = max(0, start_idx - overlap)
            context_end_idx = min(len(units), end_idx + overlap)

            output_units = units[start_idx:end_idx]
            context_units = units[context_start_idx:context_end_idx]

            output_start = self._safe_int(output_units[0].get("unit_order")) or 1
            output_last = self._safe_int(output_units[-1].get("unit_order")) or output_start
            output_end = output_last + 1

            context_start_order = self._safe_int(context_units[0].get("unit_order")) or output_start
            context_last_order = self._safe_int(context_units[-1].get("unit_order")) or output_last
            context_end_order = context_last_order + 1

            window_manifest = dict(manifest)
            window_manifest["units"] = context_units
            window_manifest["formal_parent_heading_evidence"] = [
                x for x in formal
                if self._order_in_range(x.get("unit_order"), context_start_order, context_end_order)
            ]
            window_manifest["derived_parent_heading_candidates"] = [
                x for x in derived
                if self._order_in_range(x.get("unit_order"), context_start_order, context_end_order)
            ]
            window_manifest["window"] = {
                "window_index": window_index,
                "total_windows": total_windows,
                "context_start_unit_order": context_start_order,
                "context_ends_before_unit_order": context_end_order,
                "output_start_unit_order": output_start,
                "output_ends_before_unit_order": output_end,
                "global_total_units": manifest.get("total_units"),
            }

            windows.append(window_manifest)

        return windows

    def _validate_window_llm_output_or_fail(
        self,
        *,
        window_manifest: dict[str, Any],
        outline_items: list[Any],
        raw_response: str,
        provider: str | None,
        model: str | None,
    ) -> None:
        win = window_manifest.get("window") or {}
        window_index = int(win.get("window_index") or 0)

        expected_formal = self._count_candidates_in_output_range(
            window_manifest=window_manifest,
            key="formal_parent_heading_evidence",
        )
        expected_derived = self._count_candidates_in_output_range(
            window_manifest=window_manifest,
            key="derived_parent_heading_candidates",
        )
        expected_strong_derived = self._count_candidates_in_output_range(
            window_manifest=window_manifest,
            key="derived_parent_heading_candidates",
            strength="strong",
        )

        accepted_count = len(self._normalize_window_items(window_manifest=window_manifest, outline_items=outline_items))

        if expected_formal > 0 and accepted_count == 0:
            error_payload = {
                "stage": "outline_timeline_agent",
                "reason": "empty_window_llm_outline_items_with_formal_evidence",
                "window_index": window_index,
                "expected_formal": expected_formal,
                "expected_derived": expected_derived,
                "raw_response_preview": raw_response[:1200],
                "provider": provider,
                "model": model,
                "source_name": window_manifest.get("source_name"),
                "window": win,
            }
            raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}")

        if expected_formal == 0 and expected_strong_derived > 0 and accepted_count == 0:
            error_payload = {
                "stage": "outline_timeline_agent",
                "reason": "empty_window_llm_outline_items_with_strong_derived_candidates",
                "window_index": window_index,
                "expected_strong_derived": expected_strong_derived,
                "expected_derived": expected_derived,
                "raw_response_preview": raw_response[:1200],
                "provider": provider,
                "model": model,
                "source_name": window_manifest.get("source_name"),
                "window": win,
            }
            raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}")

        # Do not apply ratio gate to strong-derived candidates.
        # They are stronger than weak hints, but still not authoritative like formal evidence.
        # The only hard rule here is: if strong-derived exists and LLM returns zero accepted items, fail.

        # Weak derived candidates are hints, not authoritative obligations.
        # The global empty-output gate still fails the job if the full timeline ends up empty.

        if expected_formal >= self.min_evidence_for_ratio_gate:
            min_required = max(1, int(expected_formal * self.min_formal_item_ratio))
            if accepted_count < min_required:
                error_payload = {
                    "stage": "outline_timeline_agent",
                    "reason": "very_incomplete_window_llm_outline_items_formal",
                    "window_index": window_index,
                    "accepted_items": accepted_count,
                    "expected_formal": expected_formal,
                    "min_required": min_required,
                    "raw_response_preview": raw_response[:1200],
                    "provider": provider,
                    "model": model,
                    "source_name": window_manifest.get("source_name"),
                    "window": win,
                }
                raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}")

        # Do not apply ratio gate to derived candidates.
        # They are intentionally noisy and may include TOC/list-like lines.

    def _normalize_window_items(
        self,
        *,
        window_manifest: dict[str, Any],
        outline_items: list[Any],
    ) -> list[dict[str, Any]]:
        win = window_manifest.get("window") or {}
        output_start = self._safe_int(win.get("output_start_unit_order")) or 1
        output_end = self._safe_int(win.get("output_ends_before_unit_order")) or 10**12

        normalized: list[dict[str, Any]] = []

        for item in outline_items or []:
            if not isinstance(item, dict):
                continue

            start = self._safe_int(item.get("starts_at_unit_order"))
            if start is None:
                continue

            if not (output_start <= start < output_end):
                continue

            title = self._clean_heading_text(item.get("title"))
            if not title:
                continue

            normalized.append(
                {
                    "outline_id": str(item.get("outline_id") or ""),
                    "title": title[:220],
                    "level": 1,
                    "starts_at_unit_order": start,
                    "ends_before_unit_order": self._safe_int(item.get("ends_before_unit_order")) or output_end,
                    "evidence_ids": self._as_string_list(item.get("evidence_ids")),
                    "evidence_unit_ids": self._as_string_list(item.get("evidence_unit_ids")),
                    "confidence": self._safe_float(item.get("confidence"), default=0.70),
                    "reason": str(item.get("reason") or "windowed LLM outline item").strip()[:300],
                    "window_index": int(win.get("window_index") or 0),
                }
            )

        return normalized

    def _merge_window_outline_items(self, *, items: list[dict[str, Any]], total_units: int) -> list[dict[str, Any]]:
        items = [x for x in items if isinstance(x, dict)]
        items.sort(key=lambda x: (int(x.get("starts_at_unit_order") or 0), str(x.get("title") or "")))

        deduped: list[dict[str, Any]] = []
        seen_starts: set[int] = set()

        for item in items:
            start = self._safe_int(item.get("starts_at_unit_order"))
            if start is None or start < 1:
                continue

            title = self._clean_heading_text(item.get("title"))
            if not title:
                continue

            if start in seen_starts:
                # Same start means duplicate from overlap/window boundary.
                continue

            seen_starts.add(start)
            item = dict(item)
            item["title"] = title
            item["starts_at_unit_order"] = start
            deduped.append(item)

        deduped.sort(key=lambda x: int(x.get("starts_at_unit_order") or 0))

        merged: list[dict[str, Any]] = []
        for idx, item in enumerate(deduped, start=1):
            start = int(item["starts_at_unit_order"])
            next_start = (
                int(deduped[idx].get("starts_at_unit_order") or (total_units + 1))
                if idx < len(deduped)
                else total_units + 1
            )

            if next_start <= start:
                continue

            merged.append(
                {
                    "outline_id": f"outline_{idx:05d}",
                    "title": item["title"],
                    "level": 1,
                    "starts_at_unit_order": start,
                    "ends_before_unit_order": next_start,
                    "evidence_ids": item.get("evidence_ids") or [],
                    "evidence_unit_ids": item.get("evidence_unit_ids") or [],
                    "confidence": item.get("confidence") or 0.70,
                    "reason": item.get("reason") or "merged from windowed LLM timeline",
                }
            )

        return merged

    def _validate_global_llm_completeness_or_fail(
        self,
        *,
        timeline: dict[str, Any],
        manifest: dict[str, Any],
        raw_response: str,
        provider: str | None,
        model: str | None,
        enabled: bool,
    ) -> None:
        if not enabled:
            return

        outline_items = timeline.get("outline_items") or []

        formal_count = len(manifest.get("formal_parent_heading_evidence") or [])
        derived_count = len(manifest.get("derived_parent_heading_candidates") or [])
        strong_derived_count = sum(
            1
            for item in manifest.get("derived_parent_heading_candidates") or []
            if str(item.get("strength") or "").lower() == "strong"
        )

        if formal_count >= self.min_evidence_for_ratio_gate:
            min_required = max(1, int(formal_count * self.min_formal_item_ratio))
            if len(outline_items) < min_required:
                error_payload = {
                    "stage": "outline_timeline_agent",
                    "reason": "very_incomplete_llm_outline_items_formal_global",
                    "outline_items": len(outline_items),
                    "formal_parent_heading_evidence": formal_count,
                    "min_required_items": min_required,
                    "min_item_ratio": self.min_formal_item_ratio,
                    "provider": provider,
                    "model": model,
                    "raw_response_preview": raw_response[:1200],
                    "source_name": manifest.get("source_name"),
                }
                raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}")

        if formal_count == 0 and strong_derived_count >= self.min_strong_derived_for_gate:
            # Derived candidates are still noisy; do not enforce percentage coverage.
            # But if the LLM collapses a structured legal document into zero or one parent,
            # that is too weak and should fail.
            min_required = 2
            if len(outline_items) < min_required:
                error_payload = {
                    "stage": "outline_timeline_agent",
                    "reason": "too_few_llm_outline_items_for_strong_derived_global",
                    "outline_items": len(outline_items),
                    "strong_derived_parent_heading_candidates": strong_derived_count,
                    "min_required_items": min_required,
                    "provider": provider,
                    "model": model,
                    "raw_response_preview": raw_response[:1200],
                    "source_name": manifest.get("source_name"),
                }
                raise RuntimeError(f"OutlineTimelineAgentV4 failed: {error_payload}")

        # No global ratio gate for weak derived candidates.
        # Empty final outline is already failed earlier.

    def _fallback_from_formal_evidence(self, manifest: dict[str, Any]) -> dict[str, Any]:
        evidence = [x for x in manifest.get("formal_parent_heading_evidence") or [] if isinstance(x, dict)]
        evidence.sort(key=lambda x: int(x.get("unit_order") or 0))
        total_units = int(manifest.get("total_units") or 0)

        items: list[dict[str, Any]] = []
        for idx, ev in enumerate(evidence, start=1):
            start = int(ev.get("unit_order") or 1)
            next_start = int(evidence[idx].get("unit_order") or (total_units + 1)) if idx < len(evidence) else total_units + 1
            items.append(
                {
                    "outline_id": f"outline_{idx:05d}",
                    "title": str(ev.get("title") or "").strip(),
                    "level": 1,
                    "starts_at_unit_order": start,
                    "ends_before_unit_order": next_start,
                    "evidence_ids": [ev.get("evidence_id")],
                    "evidence_unit_ids": [ev.get("unit_id")],
                    "confidence": float(ev.get("confidence") or 0.8),
                    "reason": "deterministic fallback from formal parent heading evidence",
                }
            )
        return {"outline_items": items}

    def _parse_json_object(self, text: str) -> dict[str, Any]:
        value = str(text or "").strip()
        if not value:
            return {}

        if value.startswith("```"):
            value = value.strip("`")
            if value.lower().startswith("json"):
                value = value[4:].strip()

        start = value.find("{")
        end = value.rfind("}")
        if start >= 0 and end > start:
            value = value[start:end + 1]

        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}

    def _count_candidates_in_output_range(
        self,
        *,
        window_manifest: dict[str, Any],
        key: str,
        strength: str | None = None,
    ) -> int:
        win = window_manifest.get("window") or {}
        output_start = self._safe_int(win.get("output_start_unit_order")) or 1
        output_end = self._safe_int(win.get("output_ends_before_unit_order")) or 10**12

        count = 0
        for item in window_manifest.get(key) or []:
            if strength and str(item.get("strength") or "").lower() != strength:
                continue
            if self._order_in_range(item.get("unit_order"), output_start, output_end):
                count += 1
        return count

    def _order_in_range(self, value: Any, start: int, end: int) -> bool:
        order = self._safe_int(value)
        return order is not None and start <= order < end

    def _extract_unit_text(self, unit: dict[str, Any]) -> str:
        for key in ("text", "title", "heading", "preview", "raw_text"):
            value = unit.get(key)
            if value:
                return str(value)
        return ""

    def _clean_heading_text(self, value: Any) -> str:
        text = str(value or "")
        text = text.replace("\u200c", " ")
        text = re.sub(r"\s+", " ", text).strip()
        text = text.strip(" -–—:：؛،.|\t")
        return text[:260].strip()

    def _looks_like_toc_entry(self, title: str) -> bool:
        """
        Detect table-of-contents rows, not real body headings.

        Examples:
        - دیباچه رئیس هیأت عامل سازمان گسترش و نوسازی صنایع ایران 10
        - الف- امور اداری و استخدامی 15
        - 1- قانون ممنوعیت به کارگیری بازنشستگان 15

        We only treat 1-3 trailing digits as page numbers.
        Four-digit years like 1397/1400 should not be removed by this rule.
        """
        value = self._clean_heading_text(title)
        if not value:
            return False

        normalized = value.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
        normalized = normalized.strip()

        # Common TOC row: title + page number at the end.
        if not re.search(r"\s\d{1,3}$", normalized):
            return False

        without_page = re.sub(r"\s\d{1,3}$", "", normalized).strip()
        if len(without_page) < 4:
            return False

        # If it looks like an index/TOC heading row, skip it from weak derived candidates.
        toc_like_patterns = [
            r"^(فهرست\s+مطالب|پیش\s*گفتار|دیباچه)\b",
            r"^[آ-ی]\s*[-–—]\s+\S.+$",
            r"^\d{1,3}\s*[-–—]\s+\S.{3,}$",
            r"^(فصل|بخش|باب)\s+\S+.*$",
            r"^(ماده|تبصره|بند)\s*[\w\dآ-ی]+.*$",
        ]

        return any(re.match(pattern, without_page, flags=re.IGNORECASE) for pattern in toc_like_patterns)

    def _looks_like_parent_heading(self, *, title: str, unit_type: str) -> bool:
        if not title:
            return False

        if len(title) > 240:
            return False

        if "|" in title:
            return False

        normalized = title.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
        normalized = normalized.replace("ي", "ی").replace("ك", "ک").strip()

        heading_type = unit_type in {
            "parent_heading",
            "article_heading",
            "local_heading",
            "heading",
            "title",
        }

        patterns = [
            r"^(فهرست\s+مطالب|پیش\s*گفتار|دیباچه)\b",
            r"^[آ-ی]\s*[-–—]\s+\S.+$",
            r"^\d{1,3}\s*[-–—]\s+\S.{3,}$",
            r"^-?\d+(?:[-–—]\d+){1,4}\s+\S.+$",
            r"^\d+(?:\.\d+){0,3}\s*[-–—:]\s+\S.+$",
            r"^(فصل|بخش|باب)\s+\S+.*$",
            r"^(ماده|تبصره|بند)\s*[\w\dآ-ی]+.*$",
        ]

        if any(re.match(pattern, normalized, flags=re.IGNORECASE) for pattern in patterns):
            return True

        if heading_type and len(normalized) <= 160:
            return True

        return False

    def _derived_candidate_strength(self, *, title: str, unit_type: str) -> str:
        if not title:
            return "ignore"

        if self._looks_like_toc_entry(title):
            return "ignore"

        normalized = title.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
        normalized = normalized.replace("ي", "ی").replace("ك", "ک").strip()

        heading_type = unit_type in {
            "parent_heading",
            "article_heading",
            "local_heading",
            "heading",
            "title",
        }

        strong_patterns = [
            r"^(ماده|تبصره)\s*[\w\dآ-ی]+.*$",
            r"^(فصل|بخش|باب)\s+\S+.*$",
            r"^[آ-ی]\s*[-–—]\s+\S.+$",
            r"^\d{1,3}\s*[-–—]\s+\S.{3,}$",
        ]

        if any(re.match(pattern, normalized, flags=re.IGNORECASE) for pattern in strong_patterns):
            return "strong"

        # Layout heading type alone is not enough to become a hard expectation.
        # Many OCR/DOCX legal footnotes and local headings are noisy but still typed as local_heading/article_heading.
        # Keep them as weak hints for the LLM.
        if heading_type and len(normalized) <= 180:
            return "weak"

        return "weak"

    def _heading_candidate_confidence(self, *, title: str, unit_type: str) -> float:
        heading_type = unit_type in {
            "parent_heading",
            "article_heading",
            "local_heading",
            "heading",
            "title",
        }

        normalized = title.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))

        if heading_type and re.match(r"^[آ-ی]\s*[-–—]\s+\S.+$", normalized):
            return 0.90
        if heading_type and re.match(r"^\d{1,3}\s*[-–—]\s+\S.{3,}$", normalized):
            return 0.88
        if heading_type:
            return 0.80
        if re.match(r"^(فهرست\s+مطالب|پیش\s*گفتار|دیباچه)\b", normalized):
            return 0.85
        if re.match(r"^[آ-ی]\s*[-–—]\s+\S.+$", normalized):
            return 0.76
        if re.match(r"^\d{1,3}\s*[-–—]\s+\S.{3,}$", normalized):
            return 0.72
        return 0.62

    def _safe_int(self, value: Any) -> int | None:
        try:
            return int(str(value).translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")))
        except Exception:
            return None

    def _safe_float(self, value: Any, *, default: float) -> float:
        try:
            return float(value)
        except Exception:
            return default

    def _as_string_list(self, value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(x) for x in value if str(x).strip()]
        if value is None:
            return []
        text = str(value).strip()
        return [text] if text else []
