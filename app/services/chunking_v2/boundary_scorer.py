from __future__ import annotations

import math
from typing import Any

from app.core.config import settings
from app.services.embedding_client import EmbeddingClient

from .types import AtomicUnit, BoundaryScore


class BoundaryScorer:
    def __init__(self) -> None:
        self.embedding_client = EmbeddingClient()

    async def score_boundaries(self, units: list[AtomicUnit]) -> list[BoundaryScore]:
        if len(units) <= 1:
            return []

        scores: list[BoundaryScore] = []
        semantic_drops = await self._semantic_drops(units)

        for idx in range(len(units) - 1):
            left = units[idx]
            right = units[idx + 1]
            structural_score, structural_reason = self._structural_score(left, right)
            semantic_drop = semantic_drops.get(idx, 0.0)

            # Blend semantic change and structural boundary. Structural constraints are stronger.
            score = (semantic_drop * 0.65) + (structural_score * 0.35)

            scores.append(
                BoundaryScore(
                    after_unit_index=idx,
                    score=round(score, 4),
                    semantic_drop=round(semantic_drop, 4),
                    structural_score=round(structural_score, 4),
                    reason=structural_reason,
                )
            )

        return scores

    async def _semantic_drops(self, units: list[AtomicUnit]) -> dict[int, float]:
        if not bool(getattr(settings, "hybrid_embedding_boundary_enabled", True)):
            return {}

        window_units = max(1, int(getattr(settings, "hybrid_boundary_window_units", 3)))
        texts: list[str] = []
        boundary_indices: list[int] = []

        for idx in range(len(units) - 1):
            left_units = units[max(0, idx - window_units + 1): idx + 1]
            right_units = units[idx + 1: min(len(units), idx + 1 + window_units)]
            left_text = self._embedding_text(left_units)
            right_text = self._embedding_text(right_units)
            if not left_text.strip() or not right_text.strip():
                continue
            boundary_indices.append(idx)
            texts.append(left_text)
            texts.append(right_text)

        if not texts:
            return {}

        try:
            vectors: list[list[float]] = []
            batch_size = max(1, int(getattr(settings, "hybrid_embedding_batch_size", 16)))
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                vectors.extend(await self.embedding_client.embed_batch(batch))

            drops: dict[int, float] = {}
            for pair_index, boundary_idx in enumerate(boundary_indices):
                left_vec = vectors[pair_index * 2]
                right_vec = vectors[pair_index * 2 + 1]
                similarity = self._cosine(left_vec, right_vec)
                # Cosine similarity can be [-1, 1]. Clamp drop to [0, 1].
                drop = max(0.0, min(1.0, 1.0 - similarity))
                drops[boundary_idx] = drop
            return drops
        except Exception:
            # Chunking must not fail just because the embedding service is unavailable.
            return {}

    def _embedding_text(self, units: list[AtomicUnit]) -> str:
        parts: list[str] = []
        for unit in units:
            if unit.section_path:
                parts.append(" > ".join(unit.section_path))
            parts.append(unit.text)
        return "\n".join(parts).strip()[:8000]

    def _structural_score(self, left: AtomicUnit, right: AtomicUnit) -> tuple[float, str]:
        score = 0.25
        reasons: list[str] = []

        if right.section_path and right.section_path != left.section_path:
            score += 0.35
            reasons.append("section_path_changed")

        if right.type in {"heading", "paragraph"} and right.section_path != left.section_path:
            score += 0.15

        if left.type in {"table", "procedure", "list", "form"}:
            score -= 0.18
            reasons.append(f"avoid_splitting_after_{left.type}")

        if right.type in {"table", "procedure", "list", "form"} and right.section_path == left.section_path:
            score -= 0.05

        if left.type != right.type:
            score += 0.10
            reasons.append("block_type_changed")

        if left.page_end is not None and right.page_start is not None and left.page_end != right.page_start:
            score += 0.05
            reasons.append("page_changed")

        if left.keep_together and right.section_path == left.section_path:
            score -= 0.12
            reasons.append("left_keep_together")

        return max(0.0, min(1.0, score)), ",".join(reasons) or "default"

    def _cosine(self, a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a <= 0 or norm_b <= 0:
            return 0.0
        return dot / (norm_a * norm_b)
