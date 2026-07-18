from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class DocumentLine:
    line_id: int
    page_number: int | None
    text: str
    start_char: int
    end_char: int
    is_page_marker: bool = False
    is_blank: bool = False
    is_header_footer: bool = False


@dataclass(slots=True)
class LayoutBlock:
    block_id: str
    type: str
    start_line: int
    end_line: int
    confidence: float = 0.0
    keep_together: bool = False
    split_policy: str = "free"
    belongs_to_previous_block: bool = False
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    items: list[dict[str, Any]] = field(default_factory=list)
    header_lines: list[int] = field(default_factory=list)
    row_ranges: list[dict[str, int]] = field(default_factory=list)


@dataclass(slots=True)
class AtomicUnit:
    unit_id: str
    type: str
    text: str
    line_ids: list[int]
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    page_start: int | None
    page_end: int | None
    section_path: list[str]
    keep_together: bool = False
    split_policy: str = "free"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BoundaryScore:
    after_unit_index: int
    score: float
    semantic_drop: float = 0.0
    structural_score: float = 0.0
    reason: str = ""


@dataclass(slots=True)
class ChunkCandidate:
    units: list[AtomicUnit]
    text: str
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    page_start: int | None
    page_end: int | None
    section_path: list[str]
    block_types: list[str]
    boundary_reason: str = ""
    validation_status: str = "ok"
    metadata: dict[str, Any] = field(default_factory=dict)
