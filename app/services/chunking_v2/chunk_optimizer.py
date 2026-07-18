from __future__ import annotations

from app.core.config import settings

from .types import AtomicUnit, BoundaryScore, ChunkCandidate


class GreedyChunkOptimizer:
    def __init__(self) -> None:
        self.min_chars = max(100, int(getattr(settings, "hybrid_min_chunk_chars", 900)))
        self.target_chars = max(self.min_chars, int(getattr(settings, "hybrid_target_chunk_chars", 2600)))
        self.max_chars = max(self.target_chars, int(getattr(settings, "hybrid_max_chunk_chars", 4200)))
        self.hard_max_chars = max(self.max_chars, int(getattr(settings, "hybrid_hard_max_chunk_chars", 6200)))

    def optimize(self, units: list[AtomicUnit], boundaries: list[BoundaryScore]) -> list[ChunkCandidate]:
        if not units:
            return []

        score_by_after_idx = {b.after_unit_index: b for b in boundaries}
        chunks: list[ChunkCandidate] = []
        start_idx = 0
        n = len(units)

        while start_idx < n:
            current_len = 0
            end_idx = start_idx
            best_boundary_idx: int | None = None
            best_score = -10_000.0
            forced = False

            while end_idx < n:
                current_len += self._unit_len(units[end_idx])

                if current_len >= self.min_chars and end_idx < n - 1:
                    boundary = score_by_after_idx.get(end_idx)
                    boundary_score = boundary.score if boundary else 0.25
                    size_penalty = self._size_penalty(current_len)
                    candidate_score = boundary_score - size_penalty

                    # Avoid tiny chunks that just satisfy min_chars unless boundary is very strong.
                    if current_len < self.target_chars * 0.75:
                        candidate_score -= 0.20

                    if candidate_score > best_score:
                        best_score = candidate_score
                        best_boundary_idx = end_idx

                if current_len >= self.target_chars and best_boundary_idx is not None:
                    # If we have a good boundary close to target, cut.
                    break

                if current_len >= self.max_chars and best_boundary_idx is not None:
                    break

                if current_len >= self.hard_max_chars:
                    forced = True
                    if best_boundary_idx is None:
                        best_boundary_idx = end_idx
                    break

                end_idx += 1

            if end_idx >= n:
                best_boundary_idx = n - 1

            if best_boundary_idx is None:
                best_boundary_idx = min(end_idx, n - 1)

            chunk_units = units[start_idx: best_boundary_idx + 1]
            if not chunk_units:
                break

            boundary = score_by_after_idx.get(best_boundary_idx)
            candidate = self._make_chunk_candidate(
                chunk_units,
                boundary_reason=(boundary.reason if boundary else "end_or_forced"),
                validation_status="forced_hard_max" if forced else "ok",
            )
            chunks.append(candidate)
            start_idx = best_boundary_idx + 1

        return self._repair_small_chunks(chunks)

    def _unit_len(self, unit: AtomicUnit) -> int:
        # Add one newline separator between units.
        return len(unit.text) + 1

    def _size_penalty(self, char_len: int) -> float:
        distance = abs(char_len - self.target_chars) / max(1, self.target_chars)
        return min(0.60, distance * 0.45)

    def _make_chunk_candidate(
        self,
        units: list[AtomicUnit],
        *,
        boundary_reason: str,
        validation_status: str,
    ) -> ChunkCandidate:
        text = "\n\n".join(unit.text.strip() for unit in units if unit.text.strip()).strip()
        section_path = self._dominant_section_path(units)
        block_types = sorted({unit.type for unit in units})
        pages = [p for unit in units for p in (unit.page_start, unit.page_end) if p is not None]

        return ChunkCandidate(
            units=units,
            text=text,
            start_char=min(unit.start_char for unit in units),
            end_char=max(unit.end_char for unit in units),
            start_line=min(unit.start_line for unit in units),
            end_line=max(unit.end_line for unit in units),
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
            section_path=section_path,
            block_types=block_types,
            boundary_reason=boundary_reason,
            validation_status=validation_status,
            metadata={
                "unit_count": len(units),
                "char_count": len(text),
            },
        )

    def _dominant_section_path(self, units: list[AtomicUnit]) -> list[str]:
        for unit in units:
            if unit.section_path:
                return list(unit.section_path)
        return []

    def _repair_small_chunks(self, chunks: list[ChunkCandidate]) -> list[ChunkCandidate]:
        if len(chunks) <= 1:
            return chunks

        repaired: list[ChunkCandidate] = []
        i = 0
        while i < len(chunks):
            current = chunks[i]
            current_len = len(current.text)

            if current_len >= self.min_chars or len(chunks) == 1:
                repaired.append(current)
                i += 1
                continue

            # Prefer merging a small heading/tail with next if size allows.
            if i + 1 < len(chunks) and len(current.text) + len(chunks[i + 1].text) <= self.max_chars:
                merged = self._make_chunk_candidate(
                    current.units + chunks[i + 1].units,
                    boundary_reason="repair_small_chunk_merge_next",
                    validation_status="repaired_small_chunk",
                )
                repaired.append(merged)
                i += 2
                continue

            # Otherwise merge with previous if possible.
            if repaired and len(repaired[-1].text) + current_len <= self.max_chars:
                prev = repaired.pop()
                merged = self._make_chunk_candidate(
                    prev.units + current.units,
                    boundary_reason="repair_small_chunk_merge_previous",
                    validation_status="repaired_small_chunk",
                )
                repaired.append(merged)
                i += 1
                continue

            repaired.append(current)
            i += 1

        return repaired
