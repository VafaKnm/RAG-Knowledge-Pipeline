from __future__ import annotations

from typing import Any

from app.services.chunking_v2.boundary_scorer import BoundaryScorer
from app.services.chunking_v2.chunk_optimizer import GreedyChunkOptimizer
from app.services.chunking_v2.types import AtomicUnit, ChunkCandidate


class ParentAwareChunkOptimizerV4:
    """
    Packs chunks only inside validated parent ranges.

    Parent boundary = hard boundary.
    Semantic similarity is scored only inside parent range.
    """

    def __init__(self) -> None:
        self.boundary_scorer = BoundaryScorer()
        self.optimizer = GreedyChunkOptimizer()

    async def optimize(self, *, units: list[AtomicUnit], parent_timeline: dict[str, Any]) -> list[ChunkCandidate]:
        items = parent_timeline.get("outline_items") or []
        if not items:
            scores = await self.boundary_scorer.score_boundaries(units)
            return self.optimizer.optimize(units, scores)

        unit_order_by_id = {unit.unit_id: int(unit.metadata.get("unit_order") or idx + 1) for idx, unit in enumerate(units)}
        final: list[ChunkCandidate] = []

        for item in items:
            start = int(item.get("starts_at_unit_order") or 1)
            end = int(item.get("ends_before_unit_order") or (len(units) + 1))
            group = [u for u in units if start <= unit_order_by_id.get(u.unit_id, 0) < end]
            if not group:
                continue

            scores = await self.boundary_scorer.score_boundaries(group)
            chunks = self.optimizer.optimize(group, scores)

            for chunk in chunks:
                chunk.metadata.update(
                    {
                        "outline_id": item.get("outline_id"),
                        "parent_title": item.get("title"),
                        "parent_starts_at_unit_order": start,
                        "parent_ends_before_unit_order": end,
                        "parent_boundary_hard": True,
                    }
                )
                chunk.section_path = [str(item.get("title") or "").strip()]
                final.append(chunk)

        return final
