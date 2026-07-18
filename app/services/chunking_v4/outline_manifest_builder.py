from __future__ import annotations

from typing import Any

from app.core.config import settings
from app.services.chunking_v2.types import AtomicUnit

from .formal_heading_evidence_extractor import FormalHeadingEvidenceExtractor, UnitSerializer


class OutlineManifestBuilder:
    """
    Builds a clean outline manifest from atomic units, not from final chunks.

    Forbidden inputs:
    - final chunk section_path
    - previous SectionTreeAgent output
    - generated chunk titles

    Allowed inputs:
    - atomic unit text/type/order/page/line
    - deterministic formal heading evidence
    - compact context windows around evidence
    """

    def __init__(self) -> None:
        self.extractor = FormalHeadingEvidenceExtractor()
        self.serializer = UnitSerializer()
        self.context_before = max(0, int(getattr(settings, "hybrid_v4_outline_context_before_units", 2)))
        self.context_after = max(1, int(getattr(settings, "hybrid_v4_outline_context_after_units", 6)))
        self.max_units = max(200, int(getattr(settings, "hybrid_v4_outline_manifest_max_units", 1200)))

    def build(self, *, units: list[AtomicUnit], source_name: str | None) -> dict[str, Any]:
        evidence = self.extractor.extract(units)
        relevant_indices = self._relevant_unit_indices(units, evidence)

        manifest_units = [
            self.serializer.to_manifest_unit(units[idx])
            for idx in sorted(relevant_indices)
            if 0 <= idx < len(units)
        ]

        if len(manifest_units) > self.max_units:
            manifest_units = self._thin_manifest_units(manifest_units)

        return {
            "source_name": source_name,
            "total_units": len(units),
            "formal_parent_heading_evidence": evidence,
            "units": manifest_units,
            "contract": {
                "source_of_truth": "atomic_units_not_final_chunks",
                "must_include_formal_parent_heading_evidence": True,
                "section_path_is_not_available_yet": True,
                "output_ranges_use_unit_order": True,
            },
            "task": {
                "goal": "Infer validated parent-level outline timeline before chunk packing.",
                "output": "Compact JSON only. Do not rewrite document content.",
            },
        }

    def _relevant_unit_indices(self, units: list[AtomicUnit], evidence: list[dict[str, Any]]) -> set[int]:
        result: set[int] = set()
        unit_index_by_id = {u.unit_id: idx for idx, u in enumerate(units)}

        for item in evidence:
            idx = unit_index_by_id.get(str(item.get("unit_id") or ""))
            if idx is None:
                continue
            for j in range(max(0, idx - self.context_before), min(len(units), idx + self.context_after + 1)):
                result.add(j)

        # Always include all headings / article headings because they help range decisions.
        for idx, unit in enumerate(units):
            if unit.type in {"parent_heading", "article_heading", "local_heading"}:
                result.add(idx)

        return result

    def _thin_manifest_units(self, manifest_units: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Keep all parent headings and article headings first, then compact other units.
        required = [
            u for u in manifest_units
            if u.get("unit_type") in {"parent_heading", "article_heading", "local_heading"}
            or bool(u.get("is_formal_parent_heading"))
        ]
        optional = [u for u in manifest_units if u not in required]
        budget = max(0, self.max_units - len(required))
        return (required + optional[:budget])[: self.max_units]
