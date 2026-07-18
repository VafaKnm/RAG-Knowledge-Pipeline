from __future__ import annotations

from typing import Any

from app.services.botengine_llm_client import BotEngineClient
from app.services.chunking_v2.types import AtomicUnit, ChunkCandidate


class ChunkSectionResolverAgentV4:
    """
    Resolves final section_path for chunks after validated parent timeline.

    Parent is selected only from validated outline_id/title. It is not free-form.
    Current/local heading is selected from atomic units inside or immediately before the chunk.
    """

    def __init__(self, client: BotEngineClient) -> None:
        self.client = client

    async def resolve(
        self,
        *,
        chunks: list[ChunkCandidate],
        units: list[AtomicUnit],
        parent_timeline: dict[str, Any],
    ) -> list[ChunkCandidate]:
        unit_by_id = {u.unit_id: u for u in units}
        parent_by_id = {str(item.get("outline_id")): item for item in parent_timeline.get("outline_items") or []}

        resolved: list[ChunkCandidate] = []
        active_local_by_parent: dict[str, str] = {}

        for chunk in chunks:
            outline_id = str(chunk.metadata.get("outline_id") or "")
            parent = parent_by_id.get(outline_id) or {}
            parent_title = str(parent.get("title") or chunk.metadata.get("parent_title") or "").strip()

            local = self._best_local_heading(chunk.units, active_local_by_parent.get(outline_id))
            if local:
                active_local_by_parent[outline_id] = local

            section_path = [x for x in [parent_title, local] if x]
            chunk.section_path = section_path
            chunk.metadata.update(
                {
                    "outline_id": outline_id,
                    "section_path_source": "chunk_section_resolver_v4",
                    "section_path": section_path,
                    "parent_title": parent_title,
                    "current_heading": local,
                    "unit_ids": [u.unit_id for u in chunk.units],
                    "unit_order_start": int(chunk.units[0].metadata.get("unit_order") or 0) if chunk.units else None,
                    "unit_order_end": int(chunk.units[-1].metadata.get("unit_order") or 0) if chunk.units else None,
                }
            )
            resolved.append(chunk)

        return resolved

    def _best_local_heading(self, units: list[AtomicUnit], fallback: str | None) -> str | None:
        for unit in units:
            if unit.type in {"article_heading", "local_heading"}:
                return " ".join(unit.text.split())[:180]
        return fallback
