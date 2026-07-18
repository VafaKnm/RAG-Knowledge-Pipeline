from __future__ import annotations

from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
    PayloadSchemaType,
    FilterSelector,
)

from app.core.config import settings


def parse_distance(value: str) -> Distance:
    value = value.lower()

    if value == "cosine":
        return Distance.COSINE

    if value == "dot":
        return Distance.DOT

    if value == "euclid":
        return Distance.EUCLID

    raise ValueError(f"Unsupported Qdrant distance: {value}")


def clean_values(values: list[str] | None) -> list[str] | None:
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


class QdrantService:
    def __init__(self) -> None:
        self.collection = settings.qdrant_collection
        self.client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=120,
        )

    async def collection_exists(self) -> bool:
        try:
            return await self.client.collection_exists(self.collection)
        except Exception:
            return False

    async def ensure_collection(self, vector_size: int) -> None:
        exists = await self.collection_exists()

        if not exists:
            await self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=parse_distance(settings.qdrant_distance),
                ),
            )

        await self.ensure_payload_indexes()

    async def ensure_payload_indexes(self) -> None:
        fields = {
            "customer_id": PayloadSchemaType.KEYWORD,
            "source_id": PayloadSchemaType.KEYWORD,
            "source_name": PayloadSchemaType.KEYWORD,
            "revision_key": PayloadSchemaType.KEYWORD,
            "source_type": PayloadSchemaType.KEYWORD,
            "point_type": PayloadSchemaType.KEYWORD,
            "embedding_model": PayloadSchemaType.KEYWORD,
            "chunking_job_id": PayloadSchemaType.KEYWORD,
            "ocr_job_id": PayloadSchemaType.KEYWORD,
            "faq_group_id": PayloadSchemaType.KEYWORD,
            "chunk_id": PayloadSchemaType.KEYWORD,
            "context_unit_id": PayloadSchemaType.KEYWORD,
            "parent_id": PayloadSchemaType.KEYWORD,
            "context_group_id": PayloadSchemaType.KEYWORD,
            "outline_id": PayloadSchemaType.KEYWORD,
        }

        for field_name, schema in fields.items():
            try:
                await self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field_name,
                    field_schema=schema,
                )
            except Exception:
                pass

    def build_filter(
        self,
        *,
        customer_id: str,
        source_id: str | None = None,
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
        point_type: str | None = None,
        point_types: list[str] | None = None,
        chunk_ids: list[str] | None = None,
        context_unit_ids: list[str] | None = None,
        parent_ids: list[str] | None = None,
        context_group_ids: list[str] | None = None,
    ) -> Filter:
        must_conditions: list[Any] = [
            FieldCondition(
                key="customer_id",
                match=MatchValue(value=str(customer_id)),
            )
        ]

        if source_id:
            must_conditions.append(
                FieldCondition(
                    key="source_id",
                    match=MatchValue(value=str(source_id)),
                )
            )

        source_ids = clean_values(source_ids)
        if source_ids:
            must_conditions.append(
                FieldCondition(
                    key="source_id",
                    match=MatchAny(any=source_ids),
                )
            )

        source_types = clean_values(source_types)
        if source_types:
            must_conditions.append(
                FieldCondition(
                    key="source_type",
                    match=MatchAny(any=source_types),
                )
            )

        if point_type:
            must_conditions.append(
                FieldCondition(
                    key="point_type",
                    match=MatchValue(value=str(point_type)),
                )
            )

        point_types = clean_values(point_types)
        if point_types:
            must_conditions.append(
                FieldCondition(
                    key="point_type",
                    match=MatchAny(any=point_types),
                )
            )

        chunk_ids = clean_values(chunk_ids)
        if chunk_ids:
            must_conditions.append(
                FieldCondition(
                    key="chunk_id",
                    match=MatchAny(any=chunk_ids),
                )
            )

        context_unit_ids = clean_values(context_unit_ids)
        if context_unit_ids:
            must_conditions.append(
                FieldCondition(
                    key="context_unit_id",
                    match=MatchAny(any=context_unit_ids),
                )
            )

        parent_ids = clean_values(parent_ids)
        if parent_ids:
            must_conditions.append(
                FieldCondition(
                    key="parent_id",
                    match=MatchAny(any=parent_ids),
                )
            )

        context_group_ids = clean_values(context_group_ids)
        if context_group_ids:
            must_conditions.append(
                FieldCondition(
                    key="context_group_id",
                    match=MatchAny(any=context_group_ids),
                )
            )

        return Filter(must=must_conditions)

    async def upsert_points(self, items: list[dict[str, Any]], vectors: list[list[float]]) -> int:
        if len(items) != len(vectors):
            raise ValueError("items and vectors length mismatch")

        if not items:
            return 0

        points: list[PointStruct] = []

        for item, vector in zip(items, vectors):
            points.append(
                PointStruct(
                    id=item["id"],
                    vector=vector,
                    payload=item["payload"],
                )
            )

        await self.client.upsert(
            collection_name=self.collection,
            points=points,
            wait=True,
        )

        return len(points)

    async def search(
        self,
        *,
        query_vector: list[float],
        customer_id: str,
        limit: int = 5,
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
        point_type: str | None = None,
        point_types: list[str] | None = None,
    ):
        if not await self.collection_exists():
            return []

        query_filter = self.build_filter(
            customer_id=customer_id,
            source_ids=source_ids,
            source_types=source_types,
            point_type=point_type,
            point_types=point_types,
        )

        try:
            return await self.client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            if "doesn't exist" in str(e) or "Not found" in str(e):
                return []
            raise

    async def scroll_points(
        self,
        *,
        customer_id: str,
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
        point_type: str | None = None,
        point_types: list[str] | None = None,
        chunk_ids: list[str] | None = None,
        context_unit_ids: list[str] | None = None,
        parent_ids: list[str] | None = None,
        context_group_ids: list[str] | None = None,
        limit: int = 100,
    ):
        if not await self.collection_exists():
            return []

        query_filter = self.build_filter(
            customer_id=customer_id,
            source_ids=source_ids,
            source_types=source_types,
            point_type=point_type,
            point_types=point_types,
            chunk_ids=chunk_ids,
            context_unit_ids=context_unit_ids,
            parent_ids=parent_ids,
            context_group_ids=context_group_ids,
        )

        try:
            points, _next_page = await self.client.scroll(
                collection_name=self.collection,
                scroll_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            return points
        except Exception as e:
            if "doesn't exist" in str(e) or "Not found" in str(e):
                return []
            raise

    async def count_source(self, *, customer_id: str, source_id: str) -> int:
        if not await self.collection_exists():
            return 0

        query_filter = self.build_filter(
            customer_id=customer_id,
            source_id=source_id,
        )

        try:
            result = await self.client.count(
                collection_name=self.collection,
                count_filter=query_filter,
                exact=True,
            )
            return int(result.count)

        except Exception as e:
            if "doesn't exist" in str(e) or "Not found" in str(e):
                return 0
            raise

    async def delete_source(self, *, customer_id: str, source_id: str) -> int:
        if not await self.collection_exists():
            return 0

        before_count = await self.count_source(
            customer_id=customer_id,
            source_id=source_id,
        )

        if before_count <= 0:
            return 0

        query_filter = self.build_filter(
            customer_id=customer_id,
            source_id=source_id,
        )

        try:
            await self.client.delete(
                collection_name=self.collection,
                points_selector=FilterSelector(filter=query_filter),
                wait=True,
            )
            return before_count

        except Exception as e:
            if "doesn't exist" in str(e) or "Not found" in str(e):
                return 0
            raise


    def _build_exact_payload_filter(self, *, customer_id: str, field_name: str, value: str):
        return Filter(
            must=[
                FieldCondition(
                    key="customer_id",
                    match=MatchValue(value=str(customer_id)),
                ),
                FieldCondition(
                    key=field_name,
                    match=MatchValue(value=str(value)),
                ),
            ]
        )

    async def count_by_payload_field(self, *, customer_id: str, field_name: str, value: str) -> int:
        if not value:
            return 0

        if not await self.collection_exists():
            return 0

        query_filter = self._build_exact_payload_filter(
            customer_id=customer_id,
            field_name=field_name,
            value=value,
        )

        try:
            result = await self.client.count(
                collection_name=self.collection,
                count_filter=query_filter,
                exact=True,
            )
            return int(result.count)
        except Exception as e:
            if "doesn't exist" in str(e) or "Not found" in str(e):
                return 0
            raise

    async def delete_by_payload_field(self, *, customer_id: str, field_name: str, value: str) -> int:
        if not value:
            return 0

        if not await self.collection_exists():
            return 0

        before_count = await self.count_by_payload_field(
            customer_id=customer_id,
            field_name=field_name,
            value=value,
        )

        if before_count <= 0:
            return 0

        query_filter = self._build_exact_payload_filter(
            customer_id=customer_id,
            field_name=field_name,
            value=value,
        )

        try:
            await self.client.delete(
                collection_name=self.collection,
                points_selector=FilterSelector(filter=query_filter),
                wait=True,
            )
            return before_count
        except Exception as e:
            if "doesn't exist" in str(e) or "Not found" in str(e):
                return 0
            raise

    async def count_source_by_name(self, *, customer_id: str, source_name: str) -> int:
        return await self.count_by_payload_field(
            customer_id=customer_id,
            field_name="source_name",
            value=source_name,
        )

    async def delete_source_by_name(self, *, customer_id: str, source_name: str) -> int:
        return await self.delete_by_payload_field(
            customer_id=customer_id,
            field_name="source_name",
            value=source_name,
        )

    async def count_source_by_revision_key(self, *, customer_id: str, revision_key: str) -> int:
        return await self.count_by_payload_field(
            customer_id=customer_id,
            field_name="revision_key",
            value=revision_key,
        )

    async def delete_source_by_revision_key(self, *, customer_id: str, revision_key: str) -> int:
        return await self.delete_by_payload_field(
            customer_id=customer_id,
            field_name="revision_key",
            value=revision_key,
        )

    async def scroll_source_points(
        self,
        *,
        customer_id: str,
        source_id: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        if not await self.collection_exists():
            return []

        query_filter = self.build_filter(
            customer_id=customer_id,
            source_id=source_id,
        )

        try:
            points, _next_page = await self.client.scroll(
                collection_name=self.collection,
                scroll_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            if "doesn't exist" in str(e) or "Not found" in str(e):
                return []
            raise

        result: list[dict[str, Any]] = []

        for p in points:
            payload = p.payload or {}

            result.append(
                {
                    "id": str(p.id),
                    "customer_id": payload.get("customer_id"),
                    "source_id": payload.get("source_id"),
                    "source_type": payload.get("source_type"),
                    "source_name": payload.get("source_name"),
                    "point_type": payload.get("point_type"),
                    "chunk_id": payload.get("chunk_id"),
                    "context_unit_id": payload.get("context_unit_id"),
                    "parent_id": payload.get("parent_id"),
                    "context_group_id": payload.get("context_group_id"),
                    "outline_id": payload.get("outline_id"),
                    "chunk_index": payload.get("chunk_index"),
                    "title": payload.get("title"),
                    "summary": payload.get("summary"),
                    "keywords": payload.get("keywords") or [],
                    "chunk_metadata": payload.get("chunk_metadata") or {},
                    "validation": payload.get("validation") or {},
                    "text_preview": str(payload.get("text") or "")[:500],
                    "embedding_text_preview": str(payload.get("embedding_text") or "")[:500],
                    "created_at": payload.get("created_at"),
                    "embedding_model": payload.get("embedding_model"),
                }
            )

        return result
