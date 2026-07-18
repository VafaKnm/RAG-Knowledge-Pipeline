from __future__ import annotations

from typing import Any

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
)

from app.services.embedding_client import EmbeddingClient
from app.services.qdrant_service import QdrantService


class PriorityContextRetrievalService:
    """
    Priority-aware + positive-question-aware retrieval.

    Search paths:
      1) chunk vectors: retrieval_child/document_chunk
      2) positive_question vectors -> mapped back to target_chunk_id

    Output:
      - quota-based seed chunks per priority
      - deduplicated seed chunks
      - context expansion based on chunk.context_policy if available
      - final deduplicated chunks map
    """

    DEFAULT_QUOTAS = {
        "dakheli": 7,
        "khareji": 7,
        "hoquqi": 5,
    }

    CHUNK_POINT_TYPES = ["retrieval_child", "document_chunk"]
    POSITIVE_QUESTION_POINT_TYPE = "positive_question"
    PARENT_POINT_TYPE = "context_parent"

    def __init__(self) -> None:
        self.embedding = EmbeddingClient()
        self.qdrant = QdrantService()

    async def search(
        self,
        *,
        customer_id: str,
        query: str,
        quotas: dict[str, int] | None = None,
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
        search_positive_questions: bool = True,
        expand_context: bool = True,
        candidate_multiplier: int = 8,
        max_candidates_per_priority: int = 100,
        debug: bool = False,
    ) -> dict[str, Any]:
        query = str(query or "").strip()
        if not query:
            raise ValueError("query is required")

        quotas = self._normalize_quotas(quotas)
        query_vector = await self.embedding.embed_one(query)

        results_by_priority: dict[str, list[dict[str, Any]]] = {
            priority: []
            for priority in quotas
        }

        all_chunk_records: dict[str, dict[str, Any]] = {}
        debug_blocks: dict[str, Any] = {}

        for priority, quota in quotas.items():
            search_limit = min(
                max_candidates_per_priority,
                max(quota * max(1, candidate_multiplier), quota),
            )

            direct_hits = await self._search_points(
                query_vector=query_vector,
                customer_id=customer_id,
                priority=priority,
                point_types=self.CHUNK_POINT_TYPES,
                limit=search_limit,
                source_ids=source_ids,
                source_types=source_types,
            )

            seed_candidates: list[dict[str, Any]] = []

            for rank, hit in enumerate(direct_hits, start=1):
                payload = hit.payload or {}
                if not payload.get("chunk_id"):
                    continue

                seed_candidates.append(
                    {
                        "chunk_id": str(payload.get("chunk_id")),
                        "score": float(hit.score),
                        "matched_by": {"chunk_vector"},
                        "matched_positive_questions": [],
                        "direct_rank": rank,
                        "positive_question_rank": None,
                        "payload": payload,
                        "point_id": str(hit.id),
                    }
                )

            positive_hits = []
            pq_target_chunk_ids: list[str] = []
            pq_matches_by_chunk_id: dict[str, list[dict[str, Any]]] = {}

            if search_positive_questions:
                positive_hits = await self._search_points(
                    query_vector=query_vector,
                    customer_id=customer_id,
                    priority=priority,
                    point_types=[self.POSITIVE_QUESTION_POINT_TYPE],
                    limit=search_limit,
                    source_ids=source_ids,
                    source_types=source_types,
                )

                for rank, hit in enumerate(positive_hits, start=1):
                    payload = hit.payload or {}
                    target_chunk_id = payload.get("target_chunk_id")
                    if not target_chunk_id:
                        continue

                    target_chunk_id = str(target_chunk_id)
                    pq_target_chunk_ids.append(target_chunk_id)

                    pq_matches_by_chunk_id.setdefault(target_chunk_id, []).append(
                        {
                            "score": float(hit.score),
                            "rank": rank,
                            "positive_question": payload.get("positive_question"),
                            "positive_question_point_id": str(hit.id),
                        }
                    )

            target_payloads = {}
            if pq_target_chunk_ids:
                target_points = await self._fetch_chunks_by_ids(
                    customer_id=customer_id,
                    chunk_ids=sorted(set(pq_target_chunk_ids)),
                    source_ids=source_ids,
                    source_types=source_types,
                    priorities=[priority],
                    point_types=self.CHUNK_POINT_TYPES,
                    limit=max(100, len(set(pq_target_chunk_ids)) * 2),
                )

                for point in target_points:
                    payload = point.payload or {}
                    chunk_id = payload.get("chunk_id")
                    if chunk_id:
                        target_payloads[str(chunk_id)] = {
                            "payload": payload,
                            "point_id": str(point.id),
                        }

            for target_chunk_id, matches in pq_matches_by_chunk_id.items():
                target = target_payloads.get(target_chunk_id)
                if not target:
                    continue

                best_match = max(matches, key=lambda x: float(x.get("score") or 0.0))

                seed_candidates.append(
                    {
                        "chunk_id": target_chunk_id,
                        "score": float(best_match.get("score") or 0.0),
                        "matched_by": {"positive_question"},
                        "matched_positive_questions": [
                            m.get("positive_question")
                            for m in matches
                            if m.get("positive_question")
                        ],
                        "direct_rank": None,
                        "positive_question_rank": int(best_match.get("rank") or 10**9),
                        "payload": target["payload"],
                        "point_id": target["point_id"],
                    }
                )

            deduped_seeds = self._dedupe_seed_candidates(seed_candidates)
            selected_seeds = deduped_seeds[:quota]

            seed_outputs = []

            for seed in selected_seeds:
                seed_key = self._chunk_key_from_payload(seed["payload"], fallback_id=seed["point_id"])

                self._add_chunk_record(
                    all_chunk_records,
                    payload=seed["payload"],
                    point_id=seed["point_id"],
                    roles=["seed"],
                    relation_reasons=["matched"],
                    score=seed.get("score"),
                )

                related_keys: list[str] = []

                if expand_context:
                    expanded = await self._expand_context_for_seed(
                        customer_id=customer_id,
                        seed_payload=seed["payload"],
                        source_ids=source_ids,
                        source_types=source_types,
                    )

                    for relation_reason, points in expanded.items():
                        for point in points:
                            payload = point.payload or {}
                            related_key = self._dedup_key_from_payload(payload, fallback_id=str(point.id))
                            if related_key == seed_key:
                                continue

                            related_keys.append(related_key)

                            self._add_chunk_record(
                                all_chunk_records,
                                payload=payload,
                                point_id=str(point.id),
                                roles=[relation_reason],
                                relation_reasons=[relation_reason],
                                score=None,
                            )

                # dedup related keys while preserving order
                seen_related = set()
                dedup_related_keys = []
                for key in related_keys:
                    if key in seen_related:
                        continue
                    seen_related.add(key)
                    dedup_related_keys.append(key)

                seed_outputs.append(
                    {
                        "seed_chunk_id": seed.get("chunk_id"),
                        "seed_key": seed_key,
                        "score": seed.get("score"),
                        "priority": priority,
                        "matched_by": sorted(seed.get("matched_by") or []),
                        "matched_positive_questions": self._dedupe_texts(seed.get("matched_positive_questions") or []),
                        "source_name": seed["payload"].get("source_name"),
                        "section_path": self._get_section_path(seed["payload"]),
                        "related_chunk_ids": dedup_related_keys,
                    }
                )

            results_by_priority[priority] = seed_outputs

            if debug:
                debug_blocks[priority] = {
                    "direct_hit_count": len(direct_hits),
                    "positive_question_hit_count": len(positive_hits),
                    "seed_candidate_count": len(seed_candidates),
                    "deduped_seed_count": len(deduped_seeds),
                    "selected_seed_count": len(selected_seeds),
                }

        flat_results = []
        for priority in quotas:
            flat_results.extend(results_by_priority.get(priority) or [])

        response = {
            "status": "ok",
            "query": query,
            "quotas": quotas,
            "seed_counts": {
                priority: len(results_by_priority.get(priority) or [])
                for priority in quotas
            },
            "total_seed_chunks": len(flat_results),
            "total_unique_chunks": len(all_chunk_records),
            "results": results_by_priority,
            "flat_results": flat_results,
            "chunks": all_chunk_records,
        }

        if debug:
            response["debug"] = debug_blocks

        return response

    async def _search_points(
        self,
        *,
        query_vector: list[float],
        customer_id: str,
        priority: str,
        point_types: list[str],
        limit: int,
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
    ):
        query_filter = self._build_filter(
            customer_id=customer_id,
            priority=priority,
            point_types=point_types,
            source_ids=source_ids,
            source_types=source_types,
        )

        return await self._vector_search(
            query_vector=query_vector,
            query_filter=query_filter,
            limit=limit,
        )

    async def _vector_search(
        self,
        *,
        query_vector: list[float],
        query_filter: Filter,
        limit: int,
    ):
        """
        Compatibility wrapper for different qdrant-client versions.

        Older versions had AsyncQdrantClient.search().
        Newer versions use AsyncQdrantClient.query_points().
        """
        client = self.qdrant.client

        if hasattr(client, "search"):
            return await client.search(
                collection_name=self.qdrant.collection,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )

        if hasattr(client, "query_points"):
            response = await client.query_points(
                collection_name=self.qdrant.collection,
                query=query_vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )

            return list(getattr(response, "points", []) or [])

        raise RuntimeError(
            "Unsupported qdrant-client version: neither search() nor query_points() exists"
        )

    async def _fetch_chunks_by_ids(
        self,
        *,
        customer_id: str,
        chunk_ids: list[str],
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
        priorities: list[str] | None = None,
        point_types: list[str] | None = None,
        limit: int = 100,
    ):
        if not chunk_ids:
            return []

        query_filter = self._build_filter(
            customer_id=customer_id,
            chunk_ids=chunk_ids,
            source_ids=source_ids,
            source_types=source_types,
            priorities=priorities,
            point_types=point_types,
        )

        points, _next = await self.qdrant.client.scroll(
            collection_name=self.qdrant.collection,
            scroll_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return points

    async def _fetch_parents_by_context_unit_ids(
        self,
        *,
        customer_id: str,
        context_unit_ids: list[str],
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
        limit: int = 100,
    ):
        if not context_unit_ids:
            return []

        query_filter = self._build_filter(
            customer_id=customer_id,
            point_types=[self.PARENT_POINT_TYPE],
            context_unit_ids=context_unit_ids,
            source_ids=source_ids,
            source_types=source_types,
        )

        points, _next = await self.qdrant.client.scroll(
            collection_name=self.qdrant.collection,
            scroll_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return points

    async def _expand_context_for_seed(
        self,
        *,
        customer_id: str,
        seed_payload: dict[str, Any],
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
    ) -> dict[str, list[Any]]:
        policy = seed_payload.get("context_policy")

        # طبق تصمیم پروژه: اگر context_policy وجود نداشت، expansion انجام نده.
        if not isinstance(policy, dict) or not policy:
            return {}

        expanded: dict[str, list[Any]] = {}

        parent_ids: set[str] = set()
        related_chunk_ids_by_reason: dict[str, set[str]] = {
            "dependency": set(),
            "prev_if_dependent": set(),
            "sibling": set(),
            "next_if_continuation": set(),
        }

        if policy.get("include_parent", False):
            parent_id = seed_payload.get("parent_id")
            if parent_id:
                parent_ids.add(str(parent_id))

        if policy.get("include_dependencies", False):
            for chunk_id in self._safe_list(seed_payload.get("depends_on_ids")):
                related_chunk_ids_by_reason["dependency"].add(chunk_id)

            for chunk_id in self._safe_list(seed_payload.get("dependency_chunk_ids")):
                related_chunk_ids_by_reason["dependency"].add(chunk_id)

        if policy.get("include_prev_if_dependent", False):
            if seed_payload.get("depends_on_previous") and seed_payload.get("prev_chunk_id"):
                related_chunk_ids_by_reason["prev_if_dependent"].add(str(seed_payload.get("prev_chunk_id")))

        if policy.get("include_next_if_continuation", False):
            if seed_payload.get("next_chunk_id"):
                if (
                    seed_payload.get("continues_next")
                    or seed_payload.get("is_continuation")
                    or seed_payload.get("continuation_next")
                ):
                    related_chunk_ids_by_reason["next_if_continuation"].add(str(seed_payload.get("next_chunk_id")))

        sibling_window = int(policy.get("sibling_window") or 0)
        if sibling_window > 0:
            # فعلاً چون payload فقط prev/next مستقیم دارد، window=1 را پشتیبانی می‌کنیم.
            if seed_payload.get("prev_chunk_id"):
                related_chunk_ids_by_reason["sibling"].add(str(seed_payload.get("prev_chunk_id")))

            if seed_payload.get("next_chunk_id"):
                related_chunk_ids_by_reason["sibling"].add(str(seed_payload.get("next_chunk_id")))

        if parent_ids:
            parent_points = await self._fetch_parents_by_context_unit_ids(
                customer_id=customer_id,
                context_unit_ids=sorted(parent_ids),
                source_ids=source_ids,
                source_types=source_types,
                limit=max(100, len(parent_ids)),
            )
            expanded["parent"] = parent_points

        seed_chunk_id = str(seed_payload.get("chunk_id") or "")

        for reason, chunk_ids in related_chunk_ids_by_reason.items():
            chunk_ids = {
                cid
                for cid in chunk_ids
                if cid and cid != seed_chunk_id
            }

            if not chunk_ids:
                continue

            points = await self._fetch_chunks_by_ids(
                customer_id=customer_id,
                chunk_ids=sorted(chunk_ids),
                source_ids=source_ids,
                source_types=source_types,
                point_types=self.CHUNK_POINT_TYPES,
                limit=max(100, len(chunk_ids)),
            )

            # اگر sibling است، فقط همان context_group_id را قبول کن.
            if reason == "sibling":
                current_group = str(seed_payload.get("context_group_id") or "")
                if current_group:
                    points = [
                        p for p in points
                        if str((p.payload or {}).get("context_group_id") or "") == current_group
                    ]

            if points:
                expanded[reason] = points

        return expanded

    def _build_filter(
        self,
        *,
        customer_id: str,
        priority: str | None = None,
        priorities: list[str] | None = None,
        point_types: list[str] | None = None,
        chunk_ids: list[str] | None = None,
        context_unit_ids: list[str] | None = None,
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
    ) -> Filter:
        must: list[Any] = [
            FieldCondition(
                key="customer_id",
                match=MatchValue(value=str(customer_id)),
            )
        ]

        if priority:
            must.append(
                FieldCondition(
                    key="priority",
                    match=MatchValue(value=str(priority)),
                )
            )

        priorities = self._clean_list(priorities)
        if priorities:
            must.append(
                FieldCondition(
                    key="priority",
                    match=MatchAny(any=priorities),
                )
            )

        point_types = self._clean_list(point_types)
        if point_types:
            must.append(
                FieldCondition(
                    key="point_type",
                    match=MatchAny(any=point_types),
                )
            )

        chunk_ids = self._clean_list(chunk_ids)
        if chunk_ids:
            must.append(
                FieldCondition(
                    key="chunk_id",
                    match=MatchAny(any=chunk_ids),
                )
            )

        context_unit_ids = self._clean_list(context_unit_ids)
        if context_unit_ids:
            must.append(
                FieldCondition(
                    key="context_unit_id",
                    match=MatchAny(any=context_unit_ids),
                )
            )

        source_ids = self._clean_list(source_ids)
        if source_ids:
            must.append(
                FieldCondition(
                    key="source_id",
                    match=MatchAny(any=source_ids),
                )
            )

        source_types = self._clean_list(source_types)
        if source_types:
            must.append(
                FieldCondition(
                    key="source_type",
                    match=MatchAny(any=source_types),
                )
            )

        return Filter(must=must)

    def _dedupe_seed_candidates(self, seeds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_chunk_id: dict[str, dict[str, Any]] = {}

        for seed in seeds:
            chunk_id = str(seed.get("chunk_id") or "")
            if not chunk_id:
                continue

            old = by_chunk_id.get(chunk_id)
            if old is None:
                seed["matched_by"] = set(seed.get("matched_by") or [])
                by_chunk_id[chunk_id] = seed
                continue

            old["matched_by"].update(seed.get("matched_by") or [])

            old_questions = old.setdefault("matched_positive_questions", [])
            for q in seed.get("matched_positive_questions") or []:
                if q and q not in old_questions:
                    old_questions.append(q)

            old_score = float(old.get("score") or 0.0)
            new_score = float(seed.get("score") or 0.0)

            if new_score > old_score:
                # Keep richer matching metadata already merged.
                seed["matched_by"] = old["matched_by"]
                seed["matched_positive_questions"] = old_questions
                by_chunk_id[chunk_id] = seed

        result = list(by_chunk_id.values())
        result.sort(
            key=lambda x: (
                -float(x.get("score") or 0.0),
                int(x.get("direct_rank") or 10**9),
                int(x.get("positive_question_rank") or 10**9),
                str(x.get("chunk_id") or ""),
            )
        )
        return result

    def _add_chunk_record(
        self,
        records: dict[str, dict[str, Any]],
        *,
        payload: dict[str, Any],
        point_id: str,
        roles: list[str],
        relation_reasons: list[str],
        score: float | None,
    ) -> None:
        key = self._dedup_key_from_payload(payload, fallback_id=point_id)

        old = records.get(key)

        if old is None:
            text = str(payload.get("text") or "").strip()
            summary = str(payload.get("summary") or "").strip()

            records[key] = {
                "id": point_id,
                "key": key,
                "point_type": payload.get("point_type"),
                "chunk_id": payload.get("chunk_id"),
                "context_unit_id": payload.get("context_unit_id"),
                "parent_id": payload.get("parent_id"),
                "context_group_id": payload.get("context_group_id"),
                "outline_id": payload.get("outline_id"),
                "chunk_index": payload.get("chunk_index"),
                "source_id": payload.get("source_id"),
                "source_name": payload.get("source_name"),
                "source_type": payload.get("source_type"),
                "section_path": self._get_section_path(payload),
                "priority": payload.get("priority"),
                "title": payload.get("title"),
                "summary": summary,
                "text": text,
                "roles": [],
                "relation_reasons": [],
                "score": score,
            }

        rec = records[key]

        for role in roles:
            if role and role not in rec["roles"]:
                rec["roles"].append(role)

        for reason in relation_reasons:
            if reason and reason not in rec["relation_reasons"]:
                rec["relation_reasons"].append(reason)

        if score is not None:
            old_score = rec.get("score")
            if old_score is None or float(score) > float(old_score):
                rec["score"] = float(score)

    def _chunk_key_from_payload(self, payload: dict[str, Any], *, fallback_id: str) -> str:
        chunk_id = payload.get("chunk_id")
        if chunk_id:
            return "chunk:" + str(chunk_id)
        return self._dedup_key_from_payload(payload, fallback_id=fallback_id)

    def _dedup_key_from_payload(self, payload: dict[str, Any], *, fallback_id: str) -> str:
        if payload.get("point_type") == self.PARENT_POINT_TYPE:
            context_unit_id = payload.get("context_unit_id")
            if context_unit_id:
                return "context:" + str(context_unit_id)

        chunk_id = payload.get("chunk_id")
        if chunk_id:
            return "chunk:" + str(chunk_id)

        context_unit_id = payload.get("context_unit_id")
        if context_unit_id:
            return "context:" + str(context_unit_id)

        return "point:" + str(fallback_id)

    def _get_section_path(self, payload: dict[str, Any]) -> Any:
        if payload.get("section_path") is not None:
            return payload.get("section_path")

        for key in ("metadata", "chunk_metadata", "retrieval_metadata"):
            value = payload.get(key)
            if isinstance(value, dict) and value.get("section_path") is not None:
                return value.get("section_path")

        return []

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
            if isinstance(item, dict):
                for key in ("chunk_id", "id", "target_chunk_id"):
                    if item.get(key):
                        result.append(str(item.get(key)))
                        break
                continue

            text = str(item).strip()
            if text:
                result.append(text)

        return result

    def _clean_list(self, values: list[str] | None) -> list[str] | None:
        if not values:
            return None

        result = []
        seen = set()

        for value in values:
            text = str(value).strip()
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)
            result.append(text)

        return result or None

    def _dedupe_texts(self, values: list[str]) -> list[str]:
        result = []
        seen = set()

        for value in values:
            text = str(value or "").strip()
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)
            result.append(text)

        return result

    def _normalize_quotas(self, quotas: dict[str, int] | None) -> dict[str, int]:
        if not quotas:
            return dict(self.DEFAULT_QUOTAS)

        result = {}

        for priority, default_value in self.DEFAULT_QUOTAS.items():
            try:
                value = int(quotas.get(priority, default_value))
            except Exception:
                value = default_value

            if value < 0:
                value = 0

            result[priority] = value

        return result
