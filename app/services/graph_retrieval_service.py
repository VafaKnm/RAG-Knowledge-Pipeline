from __future__ import annotations

from typing import Any

from app.services.embedding_client import EmbeddingClient
from app.services.qdrant_service import QdrantService


class GraphAwareRetrievalService:
    def __init__(self) -> None:
        self.embedding = EmbeddingClient()
        self.qdrant = QdrantService()

    async def search_with_context(
        self,
        *,
        customer_id: str,
        query: str,
        limit: int = 5,
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
        include_parent: bool = True,
        include_dependencies: bool = True,
        include_neighbors: bool = True,
        neighbor_window: int = 1,
        max_parent_groups: int = 2,
        max_expanded_points: int = 30,
        debug: bool = False,
    ) -> dict[str, Any]:
        query_vector = await self.embedding.embed_one(query)

        hits = await self.qdrant.search(
            query_vector=query_vector,
            customer_id=customer_id,
            limit=limit,
            source_ids=source_ids,
            source_types=source_types,
            point_type="retrieval_child",
        )

        all_direct_items: list[dict[str, Any]] = []

        for rank, hit in enumerate(hits, start=1):
            payload = hit.payload or {}
            score = float(hit.score)

            item = self._make_item(
                payload=payload,
                score=score,
                source="direct_hit",
                priority=10,
            )
            item["search_rank"] = rank
            all_direct_items.append(item)

        group_summaries = self._rank_direct_hit_groups(all_direct_items)
        selected_group_ids = self._select_group_ids(
            group_summaries=group_summaries,
            max_parent_groups=max_parent_groups,
        )

        selected_direct_items = [
            item
            for item in all_direct_items
            if self._group_id_for_item(item) in selected_group_ids
        ]

        parent_ids = set()
        dependency_chunk_ids = set()
        neighbor_chunk_ids = set()

        for item in selected_direct_items:
            payload = item.get("payload") or {}

            parent_id = payload.get("parent_id")
            if include_parent and parent_id:
                parent_ids.add(str(parent_id))

            if include_dependencies:
                for chunk_id in self._safe_list(payload.get("depends_on_ids")):
                    dependency_chunk_ids.add(chunk_id)

                if payload.get("depends_on_previous") and payload.get("prev_chunk_id"):
                    dependency_chunk_ids.add(str(payload.get("prev_chunk_id")))

            if include_neighbors and neighbor_window > 0:
                prev_chunk_id = payload.get("prev_chunk_id")
                next_chunk_id = payload.get("next_chunk_id")
                current_context_group_id = payload.get("context_group_id")

                if prev_chunk_id and current_context_group_id:
                    neighbor_chunk_ids.add(
                        "same_group::"
                        + str(prev_chunk_id)
                        + "::"
                        + str(current_context_group_id)
                    )

                if next_chunk_id and current_context_group_id:
                    neighbor_chunk_ids.add(
                        "same_group::"
                        + str(next_chunk_id)
                        + "::"
                        + str(current_context_group_id)
                    )

        parent_items = []
        if parent_ids:
            points = await self.qdrant.scroll_points(
                customer_id=customer_id,
                source_ids=source_ids,
                source_types=source_types,
                point_type="context_parent",
                context_unit_ids=sorted(parent_ids),
                limit=max(100, len(parent_ids)),
            )

            for point in points:
                parent_items.append(
                    self._make_item(
                        payload=point.payload or {},
                        score=None,
                        source="parent",
                        priority=30,
                    )
                )

        direct_chunk_ids = {
            str(item["payload"].get("chunk_id"))
            for item in selected_direct_items
            if item.get("payload") and item["payload"].get("chunk_id")
        }

        neighbor_requirements: dict[str, set[str]] = {}
        plain_neighbor_chunk_ids: set[str] = set()

        for raw_id in neighbor_chunk_ids:
            raw_text = str(raw_id)
            if raw_text.startswith("same_group::"):
                parts = raw_text.split("::", 2)
                if len(parts) == 3:
                    chunk_id = parts[1]
                    context_group_id = parts[2]
                    neighbor_requirements.setdefault(chunk_id, set()).add(context_group_id)
                    plain_neighbor_chunk_ids.add(chunk_id)
            else:
                plain_neighbor_chunk_ids.add(raw_text)

        related_chunk_ids = set()
        related_chunk_ids.update(dependency_chunk_ids)
        related_chunk_ids.update(plain_neighbor_chunk_ids)

        related_chunk_ids = {
            chunk_id
            for chunk_id in related_chunk_ids
            if chunk_id not in direct_chunk_ids
        }

        related_items = []
        if related_chunk_ids:
            points = await self.qdrant.scroll_points(
                customer_id=customer_id,
                source_ids=source_ids,
                source_types=source_types,
                point_type="retrieval_child",
                chunk_ids=sorted(related_chunk_ids),
                limit=max(100, len(related_chunk_ids)),
            )

            for point in points:
                payload = point.payload or {}
                chunk_id = str(payload.get("chunk_id") or "")

                if chunk_id in dependency_chunk_ids:
                    source = "dependency"
                    priority = 20
                else:
                    required_groups = neighbor_requirements.get(chunk_id)
                    payload_group = str(payload.get("context_group_id") or "")

                    if required_groups and payload_group not in required_groups:
                        continue

                    source = "neighbor"
                    priority = 40

                related_items.append(
                    self._make_item(
                        payload=payload,
                        score=None,
                        source=source,
                        priority=priority,
                    )
                )

        merged = []
        merged.extend(selected_direct_items)
        merged.extend(related_items)
        merged.extend(parent_items)

        deduped = self._deduplicate(merged)
        ordered = self._sort_for_context(deduped)

        if max_expanded_points > 0:
            ordered = ordered[:max_expanded_points]

        response = {
            "status": "ok",
            "query": query,
            "raw_hit_count": len(all_direct_items),
            "selected_hit_count": len(selected_direct_items),
            "expanded_count": len(ordered),
            "stats": {
                "direct_hits": len(all_direct_items),
                "selected_direct_hits": len(selected_direct_items),
                "parent_group_count": len(group_summaries),
                "selected_parent_group_count": len(selected_group_ids),
                "max_parent_groups": max_parent_groups,
                "parents_requested": len(parent_ids),
                "dependencies_requested": len(dependency_chunk_ids),
                "neighbors_requested": len(neighbor_chunk_ids),
                "deduped_count": len(deduped),
                "returned_count": len(ordered),
            },
            "group_summaries": group_summaries,
            "selected_group_ids": selected_group_ids,
            "context_pack": self._build_context_pack(ordered),
            "llm_context": self._build_llm_context(ordered),
        }

        if debug:
            response["raw_hits"] = all_direct_items
            response["selected_hits"] = selected_direct_items
            response["expanded_context"] = ordered
        else:
            response["raw_hits"] = []
            response["selected_hits"] = []
            response["expanded_context"] = []

        return response

    def _build_context_pack(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []

        for item in items:
            text = str(item.get("text") or "").strip()
            summary = str(item.get("summary") or "").strip()

            result.append(
                {
                    "source": item.get("source"),
                    "priority": item.get("priority"),
                    "score": item.get("score"),
                    "point_type": item.get("point_type"),
                    "chunk_id": item.get("chunk_id"),
                    "context_unit_id": item.get("context_unit_id"),
                    "parent_id": item.get("parent_id"),
                    "context_group_id": item.get("context_group_id"),
                    "outline_id": item.get("outline_id"),
                    "chunk_index": item.get("chunk_index"),
                    "title": item.get("title"),
                    "section_path": item.get("section_path") or [],
                    "summary": summary,
                    "text": text,
                }
            )

        return result

    def _build_llm_context(self, items: list[dict[str, Any]]) -> str:
        blocks: list[str] = []

        for index, item in enumerate(items, start=1):
            source = str(item.get("source") or "")
            point_type = str(item.get("point_type") or "")
            title = str(item.get("title") or "").strip()
            section_path = item.get("section_path") or []
            summary = str(item.get("summary") or "").strip()
            text = str(item.get("text") or "").strip()

            if isinstance(section_path, list):
                section_path_text = " > ".join(str(x) for x in section_path if x)
            else:
                section_path_text = str(section_path or "")

            chunk_id = item.get("chunk_id")
            context_unit_id = item.get("context_unit_id")

            header_lines = [
                f"[CONTEXT_ITEM {index}]",
                f"source: {source}",
                f"point_type: {point_type}",
            ]

            if chunk_id:
                header_lines.append(f"chunk_id: {chunk_id}")

            if context_unit_id:
                header_lines.append(f"context_unit_id: {context_unit_id}")

            if title:
                header_lines.append(f"title: {title}")

            if section_path_text:
                header_lines.append(f"section_path: {section_path_text}")

            body_parts = []

            if summary:
                body_parts.append("summary:\n" + summary)

            if text and point_type != "context_parent":
                body_parts.append("text:\n" + text)

            block = "\n".join(header_lines)

            if body_parts:
                block += "\n\n" + "\n\n".join(body_parts)

            blocks.append(block)

        return "\n\n---\n\n".join(blocks)

    def _rank_direct_hit_groups(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {}

        for item in items:
            group_id = self._group_id_for_item(item)
            grouped.setdefault(group_id, []).append(item)

        summaries: list[dict[str, Any]] = []

        for group_id, group_items in grouped.items():
            scores = [
                float(item.get("score") or 0.0)
                for item in group_items
            ]

            ranks = [
                int(item.get("search_rank") or 10**9)
                for item in group_items
            ]

            first_item = group_items[0]
            payload = first_item.get("payload") or {}

            summaries.append(
                {
                    "context_group_id": group_id,
                    "parent_id": payload.get("parent_id"),
                    "outline_id": payload.get("outline_id"),
                    "section_path": payload.get("section_path") or [],
                    "hit_count": len(group_items),
                    "max_score": max(scores) if scores else 0.0,
                    "sum_score": sum(scores),
                    "best_rank": min(ranks) if ranks else 10**9,
                    "chunk_ids": [
                        item.get("chunk_id")
                        for item in group_items
                        if item.get("chunk_id")
                    ],
                }
            )

        summaries.sort(
            key=lambda x: (
                -int(x.get("hit_count") or 0),
                -float(x.get("max_score") or 0.0),
                -float(x.get("sum_score") or 0.0),
                int(x.get("best_rank") or 10**9),
            )
        )

        return summaries

    def _select_group_ids(
        self,
        *,
        group_summaries: list[dict[str, Any]],
        max_parent_groups: int,
    ) -> list[str]:
        if max_parent_groups is None or max_parent_groups <= 0:
            return [
                str(group.get("context_group_id"))
                for group in group_summaries
                if group.get("context_group_id")
            ]

        return [
            str(group.get("context_group_id"))
            for group in group_summaries[:max_parent_groups]
            if group.get("context_group_id")
        ]

    def _group_id_for_item(self, item: dict[str, Any]) -> str:
        context_group_id = item.get("context_group_id")
        if context_group_id:
            return str(context_group_id)

        payload = item.get("payload") or {}
        context_group_id = payload.get("context_group_id")
        if context_group_id:
            return str(context_group_id)

        parent_id = item.get("parent_id") or payload.get("parent_id")
        if parent_id:
            return "parent:" + str(parent_id)

        chunk_id = item.get("chunk_id") or payload.get("chunk_id")
        if chunk_id:
            return "chunk:" + str(chunk_id)

        return "unknown"

    def _make_item(
        self,
        *,
        payload: dict[str, Any],
        score: float | None,
        source: str,
        priority: int,
    ) -> dict[str, Any]:
        point_type = payload.get("point_type")

        return {
            "source": source,
            "priority": priority,
            "score": score,
            "point_type": point_type,
            "chunk_id": payload.get("chunk_id"),
            "context_unit_id": payload.get("context_unit_id"),
            "parent_id": payload.get("parent_id"),
            "context_group_id": payload.get("context_group_id"),
            "outline_id": payload.get("outline_id"),
            "chunk_index": payload.get("chunk_index"),
            "title": payload.get("title"),
            "section_path": payload.get("section_path") or [],
            "text": payload.get("text") or "",
            "summary": payload.get("summary"),
            "payload": payload,
        }

    def _dedup_key(self, item: dict[str, Any]) -> str:
        if item.get("point_type") == "context_parent":
            return "parent:" + str(item.get("context_unit_id") or "")

        if item.get("chunk_id"):
            return "chunk:" + str(item.get("chunk_id"))

        return "fallback:" + str(id(item))

    def _deduplicate(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_key: dict[str, dict[str, Any]] = {}

        for item in items:
            key = self._dedup_key(item)
            old = by_key.get(key)

            if old is None:
                by_key[key] = item
                continue

            old_priority = int(old.get("priority") or 999)
            new_priority = int(item.get("priority") or 999)

            old_score = old.get("score")
            new_score = item.get("score")

            if new_priority < old_priority:
                by_key[key] = item
                continue

            if new_priority == old_priority:
                if new_score is not None and old_score is not None and new_score > old_score:
                    by_key[key] = item
                elif new_score is not None and old_score is None:
                    by_key[key] = item

        return list(by_key.values())

    def _sort_for_context(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def key(item: dict[str, Any]) -> tuple:
            context_group_id = str(item.get("context_group_id") or "")
            point_type = item.get("point_type")
            parent_rank = 0 if point_type == "context_parent" else 1
            chunk_index = item.get("chunk_index")
            if not isinstance(chunk_index, int):
                chunk_index = 10**9
            priority = int(item.get("priority") or 999)
            return (context_group_id, parent_rank, chunk_index, priority)

        return sorted(items, key=key)

    def _safe_list(self, value: Any) -> list[str]:
        if value is None:
            return []

        if isinstance(value, list):
            values = value
        elif isinstance(value, (tuple, set)):
            values = list(value)
        else:
            values = [value]

        result = []

        for item in values:
            text = str(item).strip()
            if text:
                result.append(text)

        return result
