from __future__ import annotations
from app.services.source_identity import build_revision_key

import argparse
import asyncio
import hashlib
import json
import re
import uuid
from collections import Counter, defaultdict
from typing import Any

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
)

from app.core.config import settings
from app.services.embedding_client import EmbeddingClient
from app.services.qdrant_service import QdrantService


POSITIVE_QUESTION_POINT_TYPE = "positive_question"
SOURCE_POINT_TYPES = ["retrieval_child", "document_chunk"]


def normalize_text(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def stable_question_hash(question: str) -> str:
    return hashlib.sha1(question.encode("utf-8")).hexdigest()


def stable_point_id(*, customer_id: str, source_id: str, target_chunk_id: str, question: str) -> str:
    qh = stable_question_hash(question)
    raw = f"positive_question:{customer_id}:{source_id}:{target_chunk_id}:{qh}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))


def values_from_possible_question_obj(value: Any) -> list[str]:
    out: list[str] = []

    if value is None:
        return out

    if isinstance(value, str):
        q = normalize_text(value)
        if q:
            out.append(q)
        return out

    if isinstance(value, list):
        for item in value:
            out.extend(values_from_possible_question_obj(item))
        return out

    if isinstance(value, dict):
        for key in ("question", "text", "q", "query", "positive_question"):
            if key in value:
                out.extend(values_from_possible_question_obj(value.get(key)))

        # اگر ساختار ناشناخته بود، فقط stringهای کوتاه و شبیه سؤال را بردار
        if not out:
            for v in value.values():
                if isinstance(v, str):
                    q = normalize_text(v)
                    if 5 <= len(q) <= 500:
                        out.append(q)

        return out

    return out


def find_positive_questions_recursive(obj: Any) -> list[str]:
    questions: list[str] = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) == "positive_questions":
                questions.extend(values_from_possible_question_obj(v))
            else:
                questions.extend(find_positive_questions_recursive(v))

    elif isinstance(obj, list):
        for item in obj:
            questions.extend(find_positive_questions_recursive(item))

    # dedupe while preserving order
    seen = set()
    clean: list[str] = []

    for q in questions:
        q = normalize_text(q)
        if not q:
            continue
        if len(q) < 5:
            continue
        if q in seen:
            continue
        seen.add(q)
        clean.append(q)

    return clean


def get_section_path(payload: dict[str, Any]) -> Any:
    if payload.get("section_path") is not None:
        return payload.get("section_path")

    for key in ("metadata", "chunk_metadata", "retrieval_metadata"):
        value = payload.get(key)
        if isinstance(value, dict) and value.get("section_path") is not None:
            return value.get("section_path")

    return None


def make_positive_question_payload(
    *,
    source_payload: dict[str, Any],
    source_point_id: str,
    question: str,
) -> dict[str, Any]:
    target_chunk_id = source_payload.get("chunk_id") or source_point_id
    customer_id = source_payload.get("customer_id")
    source_id = source_payload.get("source_id")

    return {
        "point_type": POSITIVE_QUESTION_POINT_TYPE,
        "role": "positive_question",

        "customer_id": customer_id,
        "source_id": source_id,
        "source_type": source_payload.get("source_type"),
        "source_name": source_payload.get("source_name"),
        "revision_key": source_payload.get("revision_key") or build_revision_key(source_payload.get("source_name")),
        "priority": source_payload.get("priority"),

        "positive_question": question,
        "positive_question_hash": stable_question_hash(question),

        "target_point_id": source_point_id,
        "target_chunk_id": target_chunk_id,
        "target_point_type": source_payload.get("point_type"),

        "section_path": get_section_path(source_payload),
        "title": source_payload.get("title"),
        "summary": source_payload.get("summary"),

        # relation fields copied for easier debug / future endpoint use
        "parent_id": source_payload.get("parent_id"),
        "context_group_id": source_payload.get("context_group_id"),
        "outline_id": source_payload.get("outline_id"),
        "chunk_index": source_payload.get("chunk_index"),
        "prev_chunk_id": source_payload.get("prev_chunk_id"),
        "next_chunk_id": source_payload.get("next_chunk_id"),
        "depends_on_previous": source_payload.get("depends_on_previous"),
        "depends_on_ids": source_payload.get("depends_on_ids") or [],
        "context_policy": source_payload.get("context_policy"),

        "embedding_model": settings.embedding_model,
        "created_by": "backfill_positive_questions_v1",
    }


async def ensure_positive_question_indexes(qdrant: QdrantService) -> None:
    fields = {
        "priority": PayloadSchemaType.KEYWORD,
        "target_chunk_id": PayloadSchemaType.KEYWORD,
        "target_point_id": PayloadSchemaType.KEYWORD,
        "positive_question_hash": PayloadSchemaType.KEYWORD,
    }

    for field_name, schema in fields.items():
        try:
            await qdrant.client.create_payload_index(
                collection_name=qdrant.collection,
                field_name=field_name,
                field_schema=schema,
            )
            print("created payload index:", field_name)
        except Exception:
            pass


async def scroll_source_points(qdrant: QdrantService, *, customer_id: str):
    query_filter = Filter(
        must=[
            FieldCondition(
                key="customer_id",
                match=MatchValue(value=customer_id),
            ),
            FieldCondition(
                key="point_type",
                match=MatchAny(any=SOURCE_POINT_TYPES),
            ),
        ]
    )

    next_offset = None

    while True:
        points, next_offset = await qdrant.client.scroll(
            collection_name=qdrant.collection,
            scroll_filter=query_filter,
            limit=512,
            with_payload=True,
            with_vectors=False,
            offset=next_offset,
        )

        for p in points:
            yield p

        if next_offset is None:
            break


async def scroll_positive_question_points(qdrant: QdrantService, *, customer_id: str):
    query_filter = Filter(
        must=[
            FieldCondition(
                key="customer_id",
                match=MatchValue(value=customer_id),
            ),
            FieldCondition(
                key="point_type",
                match=MatchValue(value=POSITIVE_QUESTION_POINT_TYPE),
            ),
        ]
    )

    next_offset = None

    while True:
        points, next_offset = await qdrant.client.scroll(
            collection_name=qdrant.collection,
            scroll_filter=query_filter,
            limit=512,
            with_payload=True,
            with_vectors=False,
            offset=next_offset,
        )

        for p in points:
            yield p

        if next_offset is None:
            break


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer-id", default="idro")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    qdrant = QdrantService()

    if not await qdrant.collection_exists():
        raise SystemExit(f"Qdrant collection does not exist: {qdrant.collection}")

    await ensure_positive_question_indexes(qdrant)

    records: list[dict[str, Any]] = []

    stats = Counter()
    by_priority = Counter()
    by_source = Counter()
    by_job = Counter()

    seen_point_ids = set()

    async for point in scroll_source_points(qdrant, customer_id=args.customer_id):
        payload = point.payload or {}
        stats["source_points_scanned"] += 1

        questions = find_positive_questions_recursive(payload)
        if not questions:
            continue

        stats["source_points_with_positive_questions"] += 1

        source_point_id = str(point.id)
        target_chunk_id = payload.get("chunk_id") or source_point_id
        source_id = payload.get("source_id") or ""
        customer_id = payload.get("customer_id") or args.customer_id

        for question in questions:
            pq_point_id = stable_point_id(
                customer_id=customer_id,
                source_id=source_id,
                target_chunk_id=str(target_chunk_id),
                question=question,
            )

            if pq_point_id in seen_point_ids:
                stats["dedup_positive_questions"] += 1
                continue

            seen_point_ids.add(pq_point_id)

            pq_payload = make_positive_question_payload(
                source_payload=payload,
                source_point_id=source_point_id,
                question=question,
            )

            records.append(
                {
                    "id": pq_point_id,
                    "question": question,
                    "payload": pq_payload,
                }
            )

            stats["positive_question_points_planned"] += 1
            by_priority[str(pq_payload.get("priority"))] += 1
            by_source[str(pq_payload.get("source_name"))] += 1
            by_job[str(payload.get("ingestion_job_id"))] += 1

    print("collection:", qdrant.collection)
    print("customer_id:", args.customer_id)
    print("apply:", args.apply)
    print()
    print("STATS:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print()
    print("planned by priority:")
    for k, v in by_priority.most_common():
        print(f"  {k}: {v}")

    print()
    print("top sources:")
    for k, v in by_source.most_common(20):
        print(f"  {k}: {v}")

    print()
    print("top ingestion_job_id:")
    for k, v in by_job.most_common(20):
        print(f"  {k}: {v}")

    if not args.apply:
        print()
        print("DRY RUN only. Nothing was upserted.")
        print("Run with --apply to create positive_question points.")
        return 0

    if not records:
        print()
        print("Nothing to upsert.")
        return 0

    embedder = EmbeddingClient()

    print()
    print("Embedding and upserting positive_question points...")

    upserted = 0

    for i in range(0, len(records), args.batch_size):
        batch = records[i:i + args.batch_size]
        texts = [r["question"] for r in batch]

        vectors = await embedder.embed_batch(texts)

        if len(vectors) != len(batch):
            raise RuntimeError(f"Embedding count mismatch batch={i}: records={len(batch)} vectors={len(vectors)}")

        points = [
            PointStruct(
                id=r["id"],
                vector=vector,
                payload=r["payload"],
            )
            for r, vector in zip(batch, vectors)
        ]

        await qdrant.client.upsert(
            collection_name=qdrant.collection,
            points=points,
            wait=True,
        )

        upserted += len(points)
        print(f"  upserted batch={i // args.batch_size + 1} points={len(points)} total={upserted}")

    print()
    print("Verifying positive_question points...")

    verify_total = 0
    verify_by_priority = Counter()

    async for point in scroll_positive_question_points(qdrant, customer_id=args.customer_id):
        verify_total += 1
        payload = point.payload or {}
        verify_by_priority[str(payload.get("priority"))] += 1

    print("positive_question total:", verify_total)
    print("positive_question by priority:")
    for k, v in verify_by_priority.most_common():
        print(f"  {k}: {v}")

    print()
    print("OK: positive_question backfill completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
