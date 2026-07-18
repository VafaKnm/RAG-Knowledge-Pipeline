from __future__ import annotations

import json
import re
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient
from app.services.chunking_v2.outline_timeline_agent import OutlineTimelineAgent
from app.services.llm_usage_tracker import llm_call_agent


class OutlineTimelineRepairAgent:
    """
    Repairs only invalid/gapped outline timelines.

    Design:
    - Does NOT rebuild the entire outline from scratch unless necessary.
    - Focuses on validation errors, especially gap_orders.
    - Output remains compact.
    - Existing valid outline items should be preserved as much as possible.
    """

    def __init__(self, client: BotEngineClient) -> None:
        self.client = client
        self.helper = OutlineTimelineAgent(client)

        self.max_gap_context_chars = int(
            getattr(settings, "hybrid_outline_repair_max_gap_context_chars", 700)
        )
        self.max_neighbor_items = int(
            getattr(settings, "hybrid_outline_repair_max_neighbor_items", 2)
        )

    async def repair(
        self,
        *,
        final_chunks_result: dict[str, Any],
        outline_timeline: dict[str, Any],
    ) -> dict[str, Any]:
        chunks = final_chunks_result.get("chunks") or []
        outline_items = outline_timeline.get("outline_items") or []
        validation = outline_timeline.get("validation") or {}
        gap_orders = validation.get("gap_orders") or []

        if not isinstance(chunks, list) or not chunks:
            return {
                "enabled": True,
                "skipped": True,
                "reason": "no_chunks",
                "outline_items": outline_items,
                "validation": validation,
            }

        total_chunks = len(chunks)

        if not gap_orders:
            return {
                "enabled": True,
                "skipped": True,
                "reason": "no_gaps",
                "outline_items": outline_items,
                "validation": validation,
            }

        manifest = self._build_repair_manifest(
            chunks=chunks,
            outline_items=outline_items,
            validation=validation,
            gap_orders=gap_orders,
            source_name=str(final_chunks_result.get("source_name") or ""),
        )

        prompt = self._build_prompt(manifest=manifest)

        provider = (
            getattr(settings, "hybrid_outline_repair_llm_provider", None)
            or getattr(settings, "hybrid_outline_timeline_llm_provider", None)
            or getattr(settings, "hybrid_section_tree_llm_provider", None)
            or getattr(settings, "hybrid_layout_llm_provider", None)
            or getattr(settings, "text_llm_provider", None)
        )

        model = (
            getattr(settings, "hybrid_outline_repair_llm_model", None)
            or getattr(settings, "hybrid_outline_timeline_llm_model", None)
            or getattr(settings, "hybrid_section_tree_llm_model", None)
            or getattr(settings, "hybrid_layout_llm_model", None)
            or getattr(settings, "llm_model", None)
        )

        raw_response = ""
        parse_error: str | None = None

        try:
            with llm_call_agent("outline_timeline_repair_agent"):
                raw_response = await self.client.call_text_llm(
                    prompt,
                    provider=provider,
                    model=model,
                )

            parsed = self._parse_json_object(raw_response)

            repaired_items = self.helper._normalize_outline_items(
                parsed.get("outline_items"),
                total_chunks=total_chunks,
            )
            repaired_validation = self.helper._validate_outline_items(
                outline_items=repaired_items,
                total_chunks=total_chunks,
            )

        except Exception as exc:
            parse_error = str(exc)[:500]
            repaired_items = outline_items
            repaired_validation = {
                "valid": False,
                "errors": [parse_error],
                "warnings": [],
                "coverage": validation.get("coverage"),
                "gap_orders": gap_orders,
            }

        return {
            "enabled": True,
            "provider": provider,
            "model": model,
            "mode": "repair_invalid_outline_timeline_gaps",
            "input_outline_count": len(outline_items),
            "output_outline_count": len(repaired_items),
            "input_gap_orders": gap_orders,
            "parse_error": parse_error,
            "outline_items": repaired_items,
            "validation": repaired_validation,
            "raw_response_preview": raw_response[:1500],
        }

    def _build_repair_manifest(
        self,
        *,
        chunks: list[dict[str, Any]],
        outline_items: list[dict[str, Any]],
        validation: dict[str, Any],
        gap_orders: list[Any],
        source_name: str,
    ) -> dict[str, Any]:
        gap_order_ints = []
        for x in gap_orders:
            try:
                gap_order_ints.append(int(x))
            except Exception:
                pass

        gap_order_ints = sorted(set(gap_order_ints))

        chunk_by_order: dict[int, dict[str, Any]] = {}
        for chunk in chunks:
            try:
                order = int(chunk.get("order"))
            except Exception:
                continue
            chunk_by_order[order] = chunk

        gap_chunks = []
        for order in gap_order_ints:
            chunk = chunk_by_order.get(order)
            if not chunk:
                continue

            metadata = chunk.get("metadata") or {}
            text = self.helper._strip_noise_markers(str(chunk.get("text") or "")).strip()

            gap_chunks.append(
                {
                    "order": order,
                    "chunk_id": chunk.get("chunk_id"),
                    "title": self.helper._one_line(str(chunk.get("title") or ""))[:180],
                    "section_path": self.helper._safe_str_list(metadata.get("section_path"), max_items=5),
                    "raw_section_path": self.helper._safe_str_list(metadata.get("raw_section_path"), max_items=5),
                    "page_start": metadata.get("page_start"),
                    "page_end": metadata.get("page_end"),
                    "text_start": self.helper._one_line(text[: self.max_gap_context_chars]),
                    "text_end": self.helper._one_line(text[-260:]),
                }
            )

        neighbor_orders = set()
        for order in gap_order_ints:
            for delta in range(-self.max_neighbor_items, self.max_neighbor_items + 1):
                if delta == 0:
                    continue
                neighbor_order = order + delta
                if neighbor_order in chunk_by_order:
                    neighbor_orders.add(neighbor_order)

        neighbor_chunks = []
        for order in sorted(neighbor_orders):
            chunk = chunk_by_order[order]
            metadata = chunk.get("metadata") or {}
            text = self.helper._strip_noise_markers(str(chunk.get("text") or "")).strip()

            neighbor_chunks.append(
                {
                    "order": order,
                    "title": self.helper._one_line(str(chunk.get("title") or ""))[:180],
                    "section_path": self.helper._safe_str_list(metadata.get("section_path"), max_items=5),
                    "raw_section_path": self.helper._safe_str_list(metadata.get("raw_section_path"), max_items=5),
                    "text_start": self.helper._one_line(text[:420]),
                }
            )

        return {
            "source_name": source_name,
            "total_chunks": len(chunks),
            "validation_errors": validation.get("errors") or [],
            "gap_orders": gap_order_ints,
            "current_outline_items": outline_items,
            "gap_chunks": gap_chunks,
            "neighbor_chunks": neighbor_chunks,
            "repair_policy": {
                "preserve_existing_valid_items": True,
                "fix_only_gaps": True,
                "allowed_repairs": [
                    "extend_previous_outline_end",
                    "move_next_outline_start_backward",
                    "insert_semantic_outline_item_for_gap",
                ],
            },
        }

    def _build_prompt(self, *, manifest: dict[str, Any]) -> str:
        manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2)

        return f"""
You are OutlineTimelineRepairAgent.

Goal:
Repair an already generated document outline timeline.

Important:
- Do NOT rebuild the entire outline unnecessarily.
- Preserve existing outline titles and starts_at_order as much as possible.
- Fix only validation errors and gap_orders.
- The repaired level-1 outline timeline must cover every chunk from order 1 to total_chunks.
- Level-1 outline items must not overlap.
- If a gap chunk semantically belongs to the previous outline item, extend the previous item's ends_before_order.
- If a gap chunk semantically belongs to the next outline item, move the next item's starts_at_order backward.
- If the gap chunk is a distinct semantic section, insert a new outline item.
- Prefer formal headings from section_path/raw_section_path when available.
- If no formal heading exists, create a short semantic parent title.
- Output compact JSON only.

Return exactly this shape:
{{
  "outline_items": [
    {{
      "outline_id": "outline_0001",
      "title": "stable parent title",
      "level": 1,
      "starts_at_order": 1,
      "ends_before_order": 4,
      "confidence": 0.0,
      "reason": "short repair reason"
    }}
  ]
}}

manifest:
{manifest_json}
""".strip()

    def _parse_json_object(self, raw: str) -> dict[str, Any]:
        text = (raw or "").strip()

        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)

        start = text.find("{")
        end = text.rfind("}")

        if start < 0 or end < 0 or end <= start:
            raise ValueError("No JSON object found in OutlineTimelineRepairAgent response")

        return json.loads(text[start : end + 1])
