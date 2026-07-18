from __future__ import annotations

import re

from app.core.config import settings
from app.services.chunking_v2.line_builder import lines_to_text
from app.services.chunking_v2.types import AtomicUnit, DocumentLine, LayoutBlock

from .heading_utils import clean_heading_text, evidence_confidence, infer_unit_type_from_text, is_parent_heading


class AtomicUnitBuilderV4:
    """
    v4 atomic unit builder.

    Key difference from v2/v3:
    - Heading blocks are preserved as independent AtomicUnit objects.
    - We do NOT consume headings into section_path at this stage.
    - section_path remains empty until Validated Parent Timeline + ChunkSectionResolver.
    """

    def __init__(self) -> None:
        self.hard_max_chars = max(1200, int(getattr(settings, "hybrid_hard_max_chunk_chars", 6200)))

    def build_units(self, *, blocks: list[LayoutBlock], lines: list[DocumentLine]) -> list[AtomicUnit]:
        line_by_id = {line.line_id: line for line in lines}
        units: list[AtomicUnit] = []

        for block in sorted(blocks, key=lambda b: (b.start_line, b.end_line)):
            if block.type in {"noise", "header_footer"}:
                continue

            block_lines = self._block_lines(block, line_by_id)
            if not block_lines:
                continue

            text = lines_to_text(block_lines)
            if not text.strip():
                continue

            unit_type = infer_unit_type_from_text(text, layout_type=block.type)
            unit = self._make_unit(block=block, block_lines=block_lines, text=text, unit_type=unit_type)

            # Parent/article headings should never be split; other overlong units can split.
            if unit.type in {"parent_heading", "article_heading", "local_heading"}:
                units.append(unit)
            else:
                units.extend(self._split_overlong_unit(unit))

        for idx, unit in enumerate(units, start=1):
            unit.unit_id = f"unit_{idx:06d}"
            unit.metadata["unit_order"] = idx

        return units

    def _block_lines(self, block: LayoutBlock, line_by_id: dict[int, DocumentLine]) -> list[DocumentLine]:
        return [
            line_by_id[i]
            for i in range(block.start_line, block.end_line + 1)
            if i in line_by_id
            and line_by_id[i].text.strip()
            and not line_by_id[i].is_page_marker
            and not line_by_id[i].is_header_footer
        ]

    def _make_unit(
        self,
        *,
        block: LayoutBlock,
        block_lines: list[DocumentLine],
        text: str,
        unit_type: str,
    ) -> AtomicUnit:
        pages = [line.page_number for line in block_lines if line.page_number is not None]
        line_ids = [line.line_id for line in block_lines]
        layout_conf = float(block.confidence or 0.0)
        cleaned = clean_heading_text(text)

        return AtomicUnit(
            unit_id="unit_000000",
            type=unit_type,
            text=text.strip(),
            line_ids=line_ids,
            start_line=min(line_ids),
            end_line=max(line_ids),
            start_char=min(line.start_char for line in block_lines),
            end_char=max(line.end_char for line in block_lines),
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
            section_path=[],
            keep_together=bool(block.keep_together or unit_type in {"table", "procedure", "list", "form", "parent_heading"}),
            split_policy=block.split_policy,
            metadata={
                "block_id": block.block_id,
                "block_type": block.type,
                "block_types": [block.type],
                "layout_confidence": round(layout_conf, 4),
                "heading_text": cleaned if unit_type.endswith("heading") else "",
                "is_formal_parent_heading": bool(is_parent_heading(cleaned)),
                "parent_heading_confidence": evidence_confidence(
                    unit_type=unit_type,
                    layout_confidence=layout_conf,
                    text=cleaned,
                ) if unit_type == "parent_heading" else 0.0,
            },
        )

    def _split_overlong_unit(self, unit: AtomicUnit) -> list[AtomicUnit]:
        if len(unit.text) <= self.hard_max_chars:
            return [unit]

        if unit.type in {"table", "list", "procedure", "form"}:
            pieces = self._split_by_lines(unit.text)
        else:
            pieces = self._split_by_paragraph_or_sentence(unit.text)

        if len(pieces) <= 1:
            return [unit]

        result: list[AtomicUnit] = []
        char_cursor = unit.start_char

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
                    line_ids=list(unit.line_ids),
                    start_line=unit.start_line,
                    end_line=unit.end_line,
                    start_char=char_cursor,
                    end_char=char_cursor + approx_len,
                    page_start=unit.page_start,
                    page_end=unit.page_end,
                    section_path=[],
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
