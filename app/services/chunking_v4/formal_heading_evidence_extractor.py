from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from app.services.chunking_v2.types import AtomicUnit

from .heading_utils import clean_heading_text, evidence_confidence, is_parent_heading, normalize_text_key, text_preview


@dataclass(slots=True)
class FormalHeadingEvidence:
    evidence_id: str
    unit_id: str
    unit_order: int
    title: str
    normalized_title: str
    page_start: int | None
    page_end: int | None
    line_start: int
    line_end: int
    source: str = "atomic_unit"
    confidence: float = 0.0
    context_before_unit_ids: list[str] | None = None
    context_after_unit_ids: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["context_before_unit_ids"] = data.get("context_before_unit_ids") or []
        data["context_after_unit_ids"] = data.get("context_after_unit_ids") or []
        return data


class FormalHeadingEvidenceExtractor:
    """
    Extracts formal parent-heading evidence from atomic units.

    This is deterministic evidence extraction only. It does not decide semantic ranges.
    """

    def extract(self, units: list[AtomicUnit]) -> list[dict[str, Any]]:
        evidence: list[FormalHeadingEvidence] = []
        seen: set[str] = set()

        for idx, unit in enumerate(units):
            title = clean_heading_text(unit.text)
            if unit.type != "parent_heading" and not is_parent_heading(title):
                continue

            normalized = normalize_text_key(title)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)

            layout_conf = unit.metadata.get("layout_confidence") if isinstance(unit.metadata, dict) else None
            conf = evidence_confidence(unit_type="parent_heading", layout_confidence=layout_conf, text=title)
            order = int(unit.metadata.get("unit_order") or idx + 1)

            before = [u.unit_id for u in units[max(0, idx - 2):idx]]
            after = [u.unit_id for u in units[idx + 1:min(len(units), idx + 4)]]

            evidence.append(
                FormalHeadingEvidence(
                    evidence_id=f"phe_{len(evidence) + 1:05d}",
                    unit_id=unit.unit_id,
                    unit_order=order,
                    title=title,
                    normalized_title=normalized,
                    page_start=unit.page_start,
                    page_end=unit.page_end,
                    line_start=unit.start_line,
                    line_end=unit.end_line,
                    confidence=conf,
                    context_before_unit_ids=before,
                    context_after_unit_ids=after,
                )
            )

        return [x.to_dict() for x in evidence]


class UnitSerializer:
    def to_manifest_unit(self, unit: AtomicUnit) -> dict[str, Any]:
        return {
            "unit_id": unit.unit_id,
            "unit_order": int(unit.metadata.get("unit_order") or 0),
            "unit_type": unit.type,
            "text": text_preview(unit.text, max_chars=360 if unit.type.endswith("heading") else 220),
            "page_start": unit.page_start,
            "page_end": unit.page_end,
            "line_start": unit.start_line,
            "line_end": unit.end_line,
            "char_start": unit.start_char,
            "char_end": unit.end_char,
            "keep_together": bool(unit.keep_together),
            "layout_confidence": unit.metadata.get("layout_confidence"),
            "is_formal_parent_heading": bool(unit.metadata.get("is_formal_parent_heading")),
        }
