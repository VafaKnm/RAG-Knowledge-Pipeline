from __future__ import annotations

import re
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient

from .prompts import LAYOUT_TYPES, SPLIT_POLICIES, build_layout_prompt
from .types import DocumentLine, LayoutBlock


class LLMLayoutParser:
    def __init__(self, client: BotEngineClient) -> None:
        self.client = client

    async def parse(self, lines: list[DocumentLine], *, job_id: str | None = None) -> list[LayoutBlock]:
        meaningful = [line for line in lines if not line.is_blank and not line.is_page_marker]
        if not meaningful:
            return []

        if not bool(getattr(settings, "hybrid_layout_llm_enabled", True)):
            return self._heuristic_blocks(meaningful)

        window_size = max(20, int(getattr(settings, "hybrid_line_window_size", 120)))
        overlap = max(0, int(getattr(settings, "hybrid_line_window_overlap", 15)))
        overlap = min(overlap, max(0, window_size // 3))

        windows = self._make_windows(meaningful, window_size=window_size, overlap=overlap)
        parsed: list[LayoutBlock] = []

        for idx, window in enumerate(windows, start=1):
            window_lines = window["lines"]
            window_id = f"w{idx:04d}_l{window_lines[0].line_id:06d}_{window_lines[-1].line_id:06d}"

            prompt = build_layout_prompt(window_id=window_id, lines=window_lines)
            raw_blocks: list[dict[str, Any]] = []

            try:
                data = await self._call_with_retry(prompt)
                raw = data.get("blocks") or []
                if isinstance(raw, list):
                    raw_blocks = [x for x in raw if isinstance(x, dict)]
            except Exception:
                raw_blocks = []

            blocks = self._raw_to_blocks(raw_blocks, window_lines=window_lines, window_id=window_id)
            if not blocks:
                blocks = self._heuristic_blocks(window_lines)

            core_start = int(window["core_start_line"])
            core_end = int(window["core_end_line"])
            parsed.extend(self._select_core_blocks(blocks, core_start=core_start, core_end=core_end))

        if not parsed:
            parsed = self._heuristic_blocks(meaningful)

        return parsed

    async def _call_with_retry(self, prompt: str) -> dict[str, Any]:
        last_error: Exception | None = None
        retries = max(1, int(getattr(settings, "hybrid_llm_max_retries", settings.chunking_max_retries)))

        for _attempt in range(1, retries + 1):
            try:
                raw = await self.client.call_text_llm(
                    prompt,
                    provider=getattr(settings, "hybrid_layout_llm_provider", None),
                    model=getattr(settings, "hybrid_layout_llm_model", None),
                )
                data = self.client.parse_json_from_text(raw)
                if not isinstance(data.get("blocks"), list):
                    raise ValueError("LLM layout JSON has no blocks list")
                return data
            except Exception as e:
                last_error = e

        raise RuntimeError(f"LLM layout parsing failed after retries: {last_error}")

    def _make_windows(
        self,
        lines: list[DocumentLine],
        *,
        window_size: int,
        overlap: int,
    ) -> list[dict[str, Any]]:
        windows: list[dict[str, Any]] = []
        n = len(lines)
        start_idx = 0

        while start_idx < n:
            end_idx = min(start_idx + window_size, n)
            window_lines = lines[start_idx:end_idx]
            if not window_lines:
                break

            is_first = start_idx == 0
            is_last = end_idx >= n

            if is_first:
                core_start_line = window_lines[0].line_id
            else:
                core_start_line = lines[min(start_idx + overlap, end_idx - 1)].line_id

            if is_last:
                core_end_line = window_lines[-1].line_id
            else:
                core_end_line = lines[max(start_idx, end_idx - overlap - 1)].line_id

            windows.append(
                {
                    "lines": window_lines,
                    "core_start_line": core_start_line,
                    "core_end_line": core_end_line,
                }
            )

            if end_idx >= n:
                break
            start_idx = max(end_idx - overlap, start_idx + 1)

        return windows

    def _raw_to_blocks(
        self,
        raw_blocks: list[dict[str, Any]],
        *,
        window_lines: list[DocumentLine],
        window_id: str,
    ) -> list[LayoutBlock]:
        if not window_lines:
            return []

        valid_line_ids = {line.line_id for line in window_lines}
        min_line = min(valid_line_ids)
        max_line = max(valid_line_ids)
        blocks: list[LayoutBlock] = []

        for idx, raw in enumerate(raw_blocks, start=1):
            try:
                start_line = int(raw.get("start_line"))
                end_line = int(raw.get("end_line"))
            except Exception:
                continue

            if end_line < start_line:
                start_line, end_line = end_line, start_line

            start_line = max(min_line, min(max_line, start_line))
            end_line = max(min_line, min(max_line, end_line))

            # Only keep blocks that touch at least one visible line in this window.
            if not any(line_id in valid_line_ids for line_id in range(start_line, end_line + 1)):
                continue

            b_type = str(raw.get("type") or "paragraph").strip().lower()
            if b_type not in LAYOUT_TYPES:
                b_type = "paragraph"

            split_policy = str(raw.get("split_policy") or "free").strip().lower()
            if split_policy not in SPLIT_POLICIES:
                split_policy = self._default_split_policy(b_type)

            confidence = self._clamp_float(raw.get("confidence"), default=0.5)

            blocks.append(
                LayoutBlock(
                    block_id=str(raw.get("block_id") or f"{window_id}_b{idx:04d}"),
                    type=b_type,
                    start_line=start_line,
                    end_line=end_line,
                    confidence=confidence,
                    keep_together=bool(raw.get("keep_together", self._default_keep_together(b_type))),
                    split_policy=split_policy,
                    belongs_to_previous_block=bool(raw.get("belongs_to_previous_block", False)),
                    reason=str(raw.get("reason") or ""),
                    metadata={"layout_window_id": window_id, "layout_source": "llm"},
                    items=self._safe_range_list(raw.get("items"), keys=("start_line", "end_line", "marker")),
                    header_lines=self._safe_int_list(raw.get("header_lines")),
                    row_ranges=self._safe_range_list(raw.get("row_ranges"), keys=("start_line", "end_line")),
                )
            )

        return blocks

    def _select_core_blocks(
        self,
        blocks: list[LayoutBlock],
        *,
        core_start: int,
        core_end: int,
    ) -> list[LayoutBlock]:
        selected: list[LayoutBlock] = []
        for block in blocks:
            midpoint = (block.start_line + block.end_line) / 2
            if midpoint < core_start or midpoint > core_end:
                continue
            clipped = LayoutBlock(
                block_id=block.block_id,
                type=block.type,
                start_line=max(block.start_line, core_start),
                end_line=min(block.end_line, core_end),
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
            if clipped.end_line >= clipped.start_line:
                selected.append(clipped)
        return selected

    def _heuristic_blocks(self, lines: list[DocumentLine]) -> list[LayoutBlock]:
        blocks: list[LayoutBlock] = []
        current_type: str | None = None
        start_line: int | None = None
        end_line: int | None = None
        counter = 1

        def flush() -> None:
            nonlocal current_type, start_line, end_line, counter
            if current_type is None or start_line is None or end_line is None:
                return
            blocks.append(
                LayoutBlock(
                    block_id=f"heuristic_b{counter:04d}",
                    type=current_type,
                    start_line=start_line,
                    end_line=end_line,
                    confidence=0.45,
                    keep_together=self._default_keep_together(current_type),
                    split_policy=self._default_split_policy(current_type),
                    reason="heuristic fallback",
                    metadata={"layout_source": "heuristic"},
                )
            )
            counter += 1
            current_type = None
            start_line = None
            end_line = None

        for line in lines:
            if line.is_blank:
                flush()
                continue
            if line.is_page_marker:
                line_type = "noise"
            elif line.is_header_footer:
                line_type = "header_footer"
            else:
                line_type = self._classify_line(line.text)

            if line_type in {"heading", "table", "caption", "formula", "noise", "header_footer"}:
                flush()
                blocks.append(
                    LayoutBlock(
                        block_id=f"heuristic_b{counter:04d}",
                        type=line_type,
                        start_line=line.line_id,
                        end_line=line.line_id,
                        confidence=0.50,
                        keep_together=self._default_keep_together(line_type),
                        split_policy=self._default_split_policy(line_type),
                        reason="heuristic single-line structural block",
                        metadata={"layout_source": "heuristic"},
                    )
                )
                counter += 1
                continue

            if current_type is None:
                current_type = line_type
                start_line = line.line_id
                end_line = line.line_id
            elif current_type == line_type:
                end_line = line.line_id
            else:
                flush()
                current_type = line_type
                start_line = line.line_id
                end_line = line.line_id

        flush()
        return blocks

    def _classify_line(self, text: str) -> str:
        t = text.strip()
        if not t:
            return "noise"
        if re.fullmatch(r"[-_=#*\s]{3,}", t):
            return "noise"
        if re.match(r"^(فصل|بخش|ماده|تبصره|گفتار|Chapter|Section|Article)\b", t, flags=re.IGNORECASE):
            return "heading" if len(t) <= 140 else "paragraph"
        if re.match(r"^(\d+[\).\-]|[الفبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی][\).\-])\s+", t):
            return "list"
        if re.search(r"\s{2,}|\|", t) and len(t.split()) >= 3:
            return "table"
        if len(t) <= 90 and not re.search(r"[.؟?!؛]$", t) and len(t.split()) <= 12:
            return "heading"
        return "paragraph"

    def _default_keep_together(self, block_type: str) -> bool:
        return block_type in {"heading", "table", "procedure", "form", "formula", "caption", "qa"}

    def _default_split_policy(self, block_type: str) -> str:
        if block_type == "table":
            return "between_rows"
        if block_type in {"list", "procedure"}:
            return "between_items"
        if block_type in {"heading", "caption", "formula"}:
            return "never"
        if block_type == "form":
            return "between_fields"
        return "between_sentences"

    def _clamp_float(self, value: Any, *, default: float) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except Exception:
            return default

    def _safe_int_list(self, value: Any) -> list[int]:
        if not isinstance(value, list):
            return []
        result: list[int] = []
        for item in value:
            try:
                result.append(int(item))
            except Exception:
                continue
        return result

    def _safe_range_list(self, value: Any, *, keys: tuple[str, ...]) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        result: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            row: dict[str, Any] = {}
            for key in keys:
                if key not in item:
                    continue
                if key in {"start_line", "end_line"}:
                    try:
                        row[key] = int(item[key])
                    except Exception:
                        pass
                else:
                    row[key] = str(item[key])
            if row:
                result.append(row)
        return result
