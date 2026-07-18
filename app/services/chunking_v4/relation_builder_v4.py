from __future__ import annotations

from typing import Any


class RelationBuilderV4:
    """
    Deterministic relation/context builder for v4.

    Input is already validated:
    - chunks have final section_path
    - chunks have outline_id
    - parent_timeline is validated
    """

    def build(
        self,
        *,
        chunks: list[dict[str, Any]],
        parent_timeline: dict[str, Any],
        source_name: str | None,
        job_id: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        chunks = [dict(ch) for ch in chunks]
        outline_items = parent_timeline.get("outline_items") or []

        chunks_by_outline: dict[str, list[dict[str, Any]]] = {}
        for ch in chunks:
            md = ch.get("metadata") or {}
            outline_id = str(md.get("outline_id") or "")
            if not outline_id:
                continue
            chunks_by_outline.setdefault(outline_id, []).append(ch)

        context_units: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []

        outline_title_by_id = {
            str(item.get("outline_id")): str(item.get("title") or "").strip()
            for item in outline_items
        }

        context_id_by_outline: dict[str, str] = {}

        for idx, item in enumerate(outline_items, start=1):
            outline_id = str(item.get("outline_id") or "")
            children = chunks_by_outline.get(outline_id) or []
            if not outline_id or not children:
                continue

            context_unit_id = f"{job_id}_ctx_{idx:05d}"
            context_group_id = f"{job_id}_grp_{idx:05d}"
            context_id_by_outline[outline_id] = context_unit_id

            child_ids = [str(ch.get("chunk_id") or "") for ch in children if ch.get("chunk_id")]

            page_values = []
            line_values = []
            char_values = []
            unit_start_values = []
            unit_end_values = []

            for ch in children:
                md = ch.get("metadata") or {}

                for key in ("page_start", "page_end"):
                    value = md.get(key)
                    if isinstance(value, int):
                        page_values.append(value)

                for key in ("line_start", "line_end"):
                    value = md.get(key)
                    if isinstance(value, int):
                        line_values.append(value)

                for key in ("source_start_char", "source_end_char"):
                    value = ch.get(key)
                    if isinstance(value, int):
                        char_values.append(value)

                us = md.get("unit_start_order") or md.get("unit_order_start")
                ue = md.get("unit_end_order") or md.get("unit_order_end")
                if isinstance(us, int):
                    unit_start_values.append(us)
                if isinstance(ue, int):
                    unit_end_values.append(ue)

            title = outline_title_by_id.get(outline_id) or str(item.get("title") or "").strip()
            order_start = min([int(ch.get("order") or 0) for ch in children if ch.get("order")] or [0])
            order_end = max([int(ch.get("order") or 0) for ch in children if ch.get("order")] or [0])

            context_units.append(
                {
                    "context_unit_id": context_unit_id,
                    "point_type": "context_parent",
                    "role": "parent",
                    "parent_id": None,
                    "context_group_id": context_group_id,
                    "outline_id": outline_id,
                    "title": title,
                    "summary": self._build_summary(children),
                    "section_path": [title] if title else [],
                    "embedding_text": self._build_context_embedding_text(title, children),
                    "child_chunk_ids": child_ids,
                    "child_count": len(child_ids),
                    "source_name": source_name,
                    "chunking_job_id": job_id,
                    "starts_at_unit_order": item.get("starts_at_unit_order"),
                    "ends_before_unit_order": item.get("ends_before_unit_order"),
                    "unit_start_order": min(unit_start_values) if unit_start_values else item.get("starts_at_unit_order"),
                    "unit_end_order": max(unit_end_values) if unit_end_values else item.get("ends_before_unit_order"),
                    "source_start_char": min(char_values) if char_values else None,
                    "source_end_char": max(char_values) if char_values else None,
                    "page_start": min(page_values) if page_values else None,
                    "page_end": max(page_values) if page_values else None,
                    "line_start": min(line_values) if line_values else None,
                    "line_end": max(line_values) if line_values else None,
                    "order_start": order_start,
                    "order_end": order_end,
                    "confidence": item.get("confidence"),
                    "reason": item.get("reason"),
                }
            )

        # Update child chunks with relation payload fields.
        chunk_by_id = {str(ch.get("chunk_id")): ch for ch in chunks if ch.get("chunk_id")}

        for outline_id, children in chunks_by_outline.items():
            context_unit_id = context_id_by_outline.get(outline_id)
            if not context_unit_id:
                continue

            context_group_id = context_unit_id.replace("_ctx_", "_grp_")
            child_ids = [str(ch.get("chunk_id") or "") for ch in children if ch.get("chunk_id")]

            for i, ch in enumerate(children):
                chunk_id = str(ch.get("chunk_id") or "")
                md = dict(ch.get("metadata") or {})

                prev_sibling_id = child_ids[i - 1] if i > 0 else None
                next_sibling_id = child_ids[i + 1] if i + 1 < len(child_ids) else None

                sibling_ids = [
                    cid for cid in child_ids
                    if cid and cid != chunk_id
                ][:20]

                ch.update(
                    {
                        "point_type": "retrieval_child",
                        "role": "child",
                        "parent_id": context_unit_id,
                        "context_group_id": context_group_id,
                        "ancestor_ids": [context_unit_id],
                        "depends_on_previous": False,
                        "depends_on_ids": [],
                        "sibling_ids": sibling_ids,
                        "context_policy": {
                            "include_parent": True,
                            "include_dependencies": True,
                            "include_prev_if_dependent": True,
                            "include_next_if_continuation": False,
                            "sibling_window": 1,
                        },
                    }
                )

                md.update(
                    {
                        "parent_id": context_unit_id,
                        "context_group_id": context_group_id,
                        "point_type": "retrieval_child",
                        "role": "child",
                        "ancestor_ids": [context_unit_id],
                        "sibling_ids": sibling_ids,
                        "prev_sibling_id": prev_sibling_id,
                        "next_sibling_id": next_sibling_id,
                    }
                )

                ch["metadata"] = md

                relations.append(
                    {
                        "relation_id": f"rel_child_of_{len(relations) + 1:06d}",
                        "type": "child_of",
                        "source_id": chunk_id,
                        "target_id": context_unit_id,
                        "confidence": 1.0,
                        "reason": "chunk belongs to validated parent outline range",
                    }
                )

        # Global prev/next relations.
        ordered = sorted(chunks, key=lambda x: int(x.get("order") or 0))
        for i, ch in enumerate(ordered):
            chunk_id = str(ch.get("chunk_id") or "")
            md = dict(ch.get("metadata") or {})

            prev_id = str(ordered[i - 1].get("chunk_id") or "") if i > 0 else None
            next_id = str(ordered[i + 1].get("chunk_id") or "") if i + 1 < len(ordered) else None

            ch["prev_chunk_id"] = prev_id
            ch["next_chunk_id"] = next_id
            md["prev_chunk_id"] = prev_id
            md["next_chunk_id"] = next_id
            ch["metadata"] = md

            if prev_id:
                relations.append(
                    {
                        "relation_id": f"rel_previous_{len(relations) + 1:06d}",
                        "type": "previous",
                        "source_id": chunk_id,
                        "target_id": prev_id,
                        "confidence": 1.0,
                        "reason": "source order adjacency",
                    }
                )

            if next_id:
                relations.append(
                    {
                        "relation_id": f"rel_next_{len(relations) + 1:06d}",
                        "type": "next",
                        "source_id": chunk_id,
                        "target_id": next_id,
                        "confidence": 1.0,
                        "reason": "source order adjacency",
                    }
                )

        stats = {
            "enabled": True,
            "chunks": len(chunks),
            "context_units": len(context_units),
            "relations": len(relations),
            "chunks_with_parent": sum(1 for ch in chunks if ch.get("parent_id")),
            "chunks_with_outline_id": sum(1 for ch in chunks if (ch.get("metadata") or {}).get("outline_id")),
            "child_of_relations": sum(1 for r in relations if r.get("type") == "child_of"),
            "previous_relations": sum(1 for r in relations if r.get("type") == "previous"),
            "next_relations": sum(1 for r in relations if r.get("type") == "next"),
        }

        return chunks, context_units, relations, stats

    def _build_summary(self, children: list[dict[str, Any]]) -> str:
        titles = []
        for ch in children[:5]:
            title = str(ch.get("title") or "").strip()
            if title and title not in titles:
                titles.append(title)

        if titles:
            return "؛ ".join(titles)[:700]

        text = " ".join(str(ch.get("text") or "")[:250] for ch in children[:3])
        return " ".join(text.split())[:700]

    def _build_context_embedding_text(self, title: str, children: list[dict[str, Any]]) -> str:
        parts = []
        if title:
            parts.append(title)

        summary = self._build_summary(children)
        if summary:
            parts.append(summary)

        for ch in children[:8]:
            chunk_title = str(ch.get("title") or "").strip()
            if chunk_title:
                parts.append(chunk_title)

        return "\n\n".join(parts).strip()
