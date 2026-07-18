from __future__ import annotations

from .llm_layout_parser import LLMLayoutParser
from .types import DocumentLine, LayoutBlock


class BlockValidator:
    def __init__(self) -> None:
        # We use the parser's heuristic classifier without requiring its client.
        self._heuristic = LLMLayoutParser(client=None)  # type: ignore[arg-type]

    def validate_and_repair(self, blocks: list[LayoutBlock], lines: list[DocumentLine]) -> tuple[list[LayoutBlock], dict[str, object]]:
        meaningful_line_ids = [
            line.line_id for line in lines
            if line.text.strip() and not line.is_page_marker
        ]
        if not meaningful_line_ids:
            return [], {"coverage_ratio": 1.0, "repaired_gaps": 0, "dropped_overlaps": 0}

        line_by_id = {line.line_id: line for line in lines}
        min_line = min(meaningful_line_ids)
        max_line = max(meaningful_line_ids)

        cleaned: list[LayoutBlock] = []
        occupied: set[int] = set()
        dropped_overlaps = 0

        for block in sorted(blocks, key=lambda b: (b.start_line, b.end_line)):
            start = max(min_line, min(max_line, int(block.start_line)))
            end = max(min_line, min(max_line, int(block.end_line)))
            if end < start:
                start, end = end, start

            ids = [i for i in range(start, end + 1) if i in line_by_id and line_by_id[i].text.strip()]
            if not ids:
                continue

            # Remove lines already covered by previous blocks. This makes overlap windows safe.
            ids = [i for i in ids if i not in occupied]
            if not ids:
                dropped_overlaps += 1
                continue

            repaired = LayoutBlock(
                block_id=block.block_id,
                type=block.type,
                start_line=min(ids),
                end_line=max(ids),
                confidence=block.confidence,
                keep_together=block.keep_together,
                split_policy=block.split_policy,
                belongs_to_previous_block=block.belongs_to_previous_block,
                reason=block.reason,
                metadata=dict(block.metadata),
                items=block.items,
                header_lines=block.header_lines,
                row_ranges=block.row_ranges,
            )
            cleaned.append(repaired)
            occupied.update(ids)

        repaired_gaps = 0
        gap_lines: list[DocumentLine] = []

        def flush_gap() -> None:
            nonlocal repaired_gaps, gap_lines
            if not gap_lines:
                return
            gap_blocks = self._heuristic._heuristic_blocks(gap_lines)
            for gap_block in gap_blocks:
                gap_block.block_id = f"repair_{repaired_gaps + 1:04d}_{gap_block.block_id}"
                gap_block.metadata["layout_source"] = "coverage_repair"
                cleaned.append(gap_block)
                repaired_gaps += 1
            gap_lines = []

        for line in lines:
            if not line.text.strip() or line.is_page_marker:
                continue
            if line.line_id in occupied:
                flush_gap()
                continue
            gap_lines.append(line)
        flush_gap()

        cleaned.sort(key=lambda b: (b.start_line, b.end_line))

        final_occupied: set[int] = set()
        for block in cleaned:
            for i in range(block.start_line, block.end_line + 1):
                if i in line_by_id and line_by_id[i].text.strip() and not line_by_id[i].is_page_marker:
                    final_occupied.add(i)

        coverage_ratio = len(final_occupied) / max(1, len(meaningful_line_ids))

        stats = {
            "coverage_ratio": round(coverage_ratio, 4),
            "input_blocks": len(blocks),
            "final_blocks": len(cleaned),
            "repaired_gaps": repaired_gaps,
            "dropped_overlaps": dropped_overlaps,
        }
        return cleaned, stats
