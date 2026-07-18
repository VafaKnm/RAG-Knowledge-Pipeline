from __future__ import annotations

import re
from typing import Any

from .heading_utils import normalize_text_key


class OutlineTimelineValidator:
    def validate(self, *, timeline: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
        items = timeline.get("outline_items") if isinstance(timeline, dict) else None
        total_units = int(manifest.get("total_units") or 0)
        evidence = manifest.get("formal_parent_heading_evidence") or []

        errors: list[str] = []
        warnings: list[str] = []

        if not isinstance(items, list) or not items:
            errors.append("empty_outline_items")
            return {"valid": False, "errors": errors, "warnings": warnings, "coverage": 0.0, "gap_unit_orders": []}

        normalized_items = self._normalize_items(items, total_units=total_units)
        timeline["outline_items"] = normalized_items

        errors.extend(self._validate_ranges(normalized_items, total_units=total_units))
        missing = self._missing_formal_evidence(normalized_items, evidence)
        if missing:
            errors.append("missing_formal_parent_heading_evidence:" + "|".join(missing[:20]))

        gap_unit_orders = self._gap_unit_orders(normalized_items, total_units=total_units)
        if gap_unit_orders:
            errors.append("outline_unit_gaps:" + ",".join(str(x) for x in gap_unit_orders[:50]))

        coverage = self._coverage(normalized_items, total_units=total_units)
        if total_units and coverage < 0.98:
            errors.append(f"low_outline_unit_coverage:{coverage:.2f}")

        warnings.extend(self._sequence_warnings(normalized_items))

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "coverage": coverage,
            "gap_unit_orders": gap_unit_orders[:200],
        }

    def _normalize_items(self, items: list[dict[str, Any]], *, total_units: int) -> list[dict[str, Any]]:
        clean: list[dict[str, Any]] = []
        for idx, raw in enumerate(items, start=1):
            if not isinstance(raw, dict):
                continue
            start = self._to_int(raw.get("starts_at_unit_order"))
            end = self._to_int(raw.get("ends_before_unit_order"))
            title = str(raw.get("title") or "").strip()
            if not title or start is None:
                continue
            clean.append({**raw, "starts_at_unit_order": max(1, start), "ends_before_unit_order": end})

        clean.sort(key=lambda x: int(x.get("starts_at_unit_order") or 0))

        for i, item in enumerate(clean):
            next_start = int(clean[i + 1]["starts_at_unit_order"]) if i + 1 < len(clean) else total_units + 1
            end = self._to_int(item.get("ends_before_unit_order"))
            if end is None or end <= int(item["starts_at_unit_order"]) or end != next_start:
                item["ends_before_unit_order"] = next_start
                item["range_normalized"] = True
            item["outline_id"] = str(item.get("outline_id") or f"outline_{i + 1:05d}")
            item["level"] = int(item.get("level") or 1)

        return clean

    def _validate_ranges(self, items: list[dict[str, Any]], *, total_units: int) -> list[str]:
        errors: list[str] = []
        prev_end: int | None = None
        for item in items:
            start = self._to_int(item.get("starts_at_unit_order"))
            end = self._to_int(item.get("ends_before_unit_order"))
            oid = str(item.get("outline_id") or "?")
            if start is None or end is None:
                errors.append(f"invalid_range:{oid}")
                continue
            if start < 1 or start > total_units:
                errors.append(f"start_out_of_bounds:{oid}:{start}")
            if end <= start:
                errors.append(f"non_positive_range:{oid}:{start}->{end}")
            if end > total_units + 1:
                errors.append(f"end_out_of_bounds:{oid}:{end}")
            if prev_end is not None and start != prev_end:
                errors.append(f"range_not_continuous:{prev_end}->{start}")
            prev_end = end
        return errors

    def _missing_formal_evidence(self, items: list[dict[str, Any]], evidence: list[dict[str, Any]]) -> list[str]:
        titles = [normalize_text_key(str(item.get("title") or "")) for item in items]
        missing: list[str] = []
        for ev in evidence:
            confidence = float(ev.get("confidence") or 0.0)
            if confidence < 0.75:
                continue
            ev_title = str(ev.get("title") or "")
            key = normalize_text_key(ev_title)
            if not key:
                continue
            if not any(key == title or key in title or title in key for title in titles):
                missing.append(f"{ev.get('evidence_id')}:{ev_title}")
        return missing

    def _gap_unit_orders(self, items: list[dict[str, Any]], *, total_units: int) -> list[int]:
        if not items or total_units <= 0:
            return []
        first_start = min(int(item.get("starts_at_unit_order") or 1) for item in items)
        covered: set[int] = set()
        for item in items:
            start = self._to_int(item.get("starts_at_unit_order"))
            end = self._to_int(item.get("ends_before_unit_order"))
            if start is None or end is None:
                continue
            for order in range(start, min(end, total_units + 1)):
                covered.add(order)
        return [i for i in range(first_start, total_units + 1) if i not in covered]

    def _coverage(self, items: list[dict[str, Any]], *, total_units: int) -> float:
        if total_units <= 0:
            return 0.0
        first_start = min((int(item.get("starts_at_unit_order") or 1) for item in items), default=1)
        denominator = max(1, total_units - first_start + 1)
        gaps = self._gap_unit_orders(items, total_units=total_units)
        return max(0.0, min(1.0, 1.0 - (len(gaps) / denominator)))

    def _sequence_warnings(self, items: list[dict[str, Any]]) -> list[str]:
        warnings: list[str] = []
        chapter_nums: list[int] = []
        for item in items:
            title = str(item.get("title") or "")
            match = re.search(r"فصل\s+(\d+|اول|دوم|سوم|چهارم|پنجم|ششم|هفتم|هشتم|نهم|دهم|یازدهم)", title)
            if not match:
                continue
            num = self._chapter_word_to_int(match.group(1))
            if num is not None:
                chapter_nums.append(num)
        for left, right in zip(chapter_nums, chapter_nums[1:]):
            if right > left + 1:
                warnings.append(f"possible_missing_chapter_between:{left}->{right}")
        return warnings

    def _chapter_word_to_int(self, value: str) -> int | None:
        table = {
            "اول": 1, "دوم": 2, "سوم": 3, "چهارم": 4, "پنجم": 5, "ششم": 6,
            "هفتم": 7, "هشتم": 8, "نهم": 9, "دهم": 10, "یازدهم": 11,
        }
        if value in table:
            return table[value]
        return self._to_int(value)

    def _to_int(self, value: Any) -> int | None:
        try:
            return int(str(value).translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")))
        except Exception:
            return None
