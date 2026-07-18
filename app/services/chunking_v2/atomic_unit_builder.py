from __future__ import annotations

import re

from app.core.config import settings

from .line_builder import lines_to_text
from .types import AtomicUnit, DocumentLine, LayoutBlock


class AtomicUnitBuilder:
    def __init__(self) -> None:
        self.hard_max_chars = max(1200, int(getattr(settings, "hybrid_hard_max_chunk_chars", 6200)))

    def build_units(self, *, blocks: list[LayoutBlock], lines: list[DocumentLine]) -> list[AtomicUnit]:
        line_by_id = {line.line_id: line for line in lines}
        units: list[AtomicUnit] = []
        heading_path: list[str] = []
        pending_heading_blocks: list[LayoutBlock] = []

        for block in sorted(blocks, key=lambda b: (b.start_line, b.end_line)):
            block_lines = self._block_lines(block, line_by_id)
            if not block_lines:
                continue

            if block.type in {"noise", "header_footer"}:
                continue

            block_text = lines_to_text(block_lines)
            if not block_text:
                continue

            if block.type == "heading":
                heading_text = self._compact_heading(block_text)
                if heading_text:
                    heading_path = self._update_heading_path(heading_path, heading_text)
                    pending_heading_blocks.append(block)
                continue

            effective_blocks = pending_heading_blocks + [block]
            pending_heading_blocks = []

            candidate_units = self._blocks_to_units(
                blocks=effective_blocks,
                line_by_id=line_by_id,
                section_path=heading_path,
                main_type=block.type,
            )
            units.extend(candidate_units)

        # Preserve trailing headings if the document ends with a heading.
        if pending_heading_blocks:
            units.extend(
                self._blocks_to_units(
                    blocks=pending_heading_blocks,
                    line_by_id=line_by_id,
                    section_path=heading_path,
                    main_type="heading",
                )
            )

        split_units: list[AtomicUnit] = []
        for unit in units:
            split_units.extend(self._split_overlong_unit(unit))

        for idx, unit in enumerate(split_units, start=1):
            unit.unit_id = f"u{idx:05d}"

        return split_units

    def _block_lines(self, block: LayoutBlock, line_by_id: dict[int, DocumentLine]) -> list[DocumentLine]:
        return [
            line_by_id[i]
            for i in range(block.start_line, block.end_line + 1)
            if i in line_by_id
            and line_by_id[i].text.strip()
            and not line_by_id[i].is_page_marker
            and not line_by_id[i].is_header_footer
        ]

    def _blocks_to_units(
        self,
        *,
        blocks: list[LayoutBlock],
        line_by_id: dict[int, DocumentLine],
        section_path: list[str],
        main_type: str,
    ) -> list[AtomicUnit]:
        all_lines: list[DocumentLine] = []
        block_types: list[str] = []
        keep_together = False
        split_policy = "free"
        confidence_values: list[float] = []

        for block in blocks:
            block_types.append(block.type)
            keep_together = keep_together or block.keep_together
            if block.split_policy != "free":
                split_policy = block.split_policy
            confidence_values.append(float(block.confidence))
            all_lines.extend(self._block_lines(block, line_by_id))

        if not all_lines:
            return []

        all_lines = sorted({line.line_id: line for line in all_lines}.values(), key=lambda x: x.line_id)
        text = lines_to_text(all_lines)
        if not text:
            return []

        pages = [line.page_number for line in all_lines if line.page_number is not None]
        line_ids = [line.line_id for line in all_lines]
        avg_conf = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0

        unit = AtomicUnit(
            unit_id="u00000",
            type=main_type,
            text=text,
            line_ids=line_ids,
            start_line=min(line_ids),
            end_line=max(line_ids),
            start_char=min(line.start_char for line in all_lines),
            end_char=max(line.end_char for line in all_lines),
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
            section_path=list(section_path),
            keep_together=keep_together,
            split_policy=split_policy,
            metadata={
                "block_types": sorted(set(block_types)),
                "layout_confidence": round(avg_conf, 4),
            },
        )
        return [unit]

    def _split_overlong_unit(self, unit: AtomicUnit) -> list[AtomicUnit]:
        if len(unit.text) <= self.hard_max_chars:
            return [unit]

        # Tables/procedures/lists are split by lines, paragraphs by sentences/paragraphs.
        if unit.type in {"table", "list", "procedure", "form"}:
            pieces = self._split_by_lines(unit.text)
        else:
            pieces = self._split_by_paragraph_or_sentence(unit.text)

        if len(pieces) <= 1:
            return [unit]

        result: list[AtomicUnit] = []
        char_cursor = unit.start_char
        line_ids = unit.line_ids

        for idx, piece in enumerate(pieces, start=1):
            piece = piece.strip()
            if not piece:
                continue
            approx_len = len(piece)
            result.append(
                AtomicUnit(
                    unit_id=f"{unit.unit_id}_split_{idx:03d}",
                    type=unit.type,
                    text=piece,
                    line_ids=line_ids,
                    start_line=unit.start_line,
                    end_line=unit.end_line,
                    start_char=char_cursor,
                    end_char=char_cursor + approx_len,
                    page_start=unit.page_start,
                    page_end=unit.page_end,
                    section_path=list(unit.section_path),
                    keep_together=False,
                    split_policy=unit.split_policy,
                    metadata={
                        **unit.metadata,
                        "unit_split_from_overlong_block": True,
                        "unit_split_index": idx,
                    },
                )
            )
            char_cursor += approx_len

        return result or [unit]

    def _split_by_lines(self, text: str) -> list[str]:
        pieces: list[str] = []
        current = ""
        for line in text.splitlines():
            candidate = (current + "\n" + line).strip() if current else line.strip()
            if len(candidate) <= self.hard_max_chars:
                current = candidate
            else:
                if current:
                    pieces.append(current)
                current = line.strip()
        if current:
            pieces.append(current)
        return pieces

    def _split_by_paragraph_or_sentence(self, text: str) -> list[str]:
        paragraphs = re.split(r"\n\s*\n", text)
        if len(paragraphs) <= 1:
            paragraphs = re.split(r"(?<=[.؟?!؛])\s+", text)

        pieces: list[str] = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            candidate = (current + "\n\n" + para).strip() if current else para
            if len(candidate) <= self.hard_max_chars:
                current = candidate
            else:
                if current:
                    pieces.append(current)
                current = para
        if current:
            pieces.append(current)
        return pieces

    def _compact_heading(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return text[:160]

    def _update_heading_path(self, heading_path: list[str], heading: str) -> list[str]:
        # Simple hierarchy heuristic: major headings reset shallow path, otherwise append.
        major = re.match(r"^(فصل|بخش|Chapter|Part)\b", heading, flags=re.IGNORECASE)
        if major:
            return [heading]

        if heading in heading_path:
            return heading_path[: heading_path.index(heading) + 1]

        new_path = list(heading_path)
        new_path.append(heading)
        return new_path[-5:]
