from __future__ import annotations
from app.services.source_identity import build_revision_key

from typing import Any
from datetime import datetime, timezone
import hashlib
import json
import uuid


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_point_id(customer_id: str, source_id: str, point_key: str, text: str) -> str:
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    raw = f"{customer_id}:{source_id}:{point_key}:{text_hash}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw))


def load_chunks_file(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_list(value: Any, *, max_items: int = 30) -> list[str]:
    if value is None:
        return []

    if isinstance(value, list):
        items = value
    elif isinstance(value, (tuple, set)):
        items = list(value)
    else:
        items = [value]

    result: list[str] = []
    seen: set[str] = set()

    for item in items:
        text = str(item).strip()
        if not text:
            continue

        key = " ".join(text.lower().split())
        if key in seen:
            continue

        seen.add(key)
        result.append(text)

        if len(result) >= max_items:
            break

    return result


def split_chunk_metadata(metadata: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = metadata or {}

    chunk_metadata_keys = {
        "topic",
        "section_path",
        "content_type",
        "starts_with_heading",
        "continues_previous_part",
        "semantic_boundary_reason",
        "split_confidence",
        "outline_id",
        "parent_title",
        "current_heading",
        "section_path_source",
        "unit_start_order",
        "unit_end_order",
        "unit_order_start",
        "unit_order_end",
        "unit_ids",
        "parent_id",
        "context_group_id",
        "ancestor_ids",
        "sibling_ids",
        "prev_chunk_id",
        "next_chunk_id",
        "prev_sibling_id",
        "next_sibling_id",
        "point_type",
        "role",
    }

    chunk_metadata: dict[str, Any] = {}
    validation: dict[str, Any] = {}

    for key, value in metadata.items():
        if key in chunk_metadata_keys:
            chunk_metadata[key] = value
        else:
            validation[key] = value

    return chunk_metadata, validation


def first_not_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def build_common_payload_fields(*, obj: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    section_path = first_not_none(metadata.get("section_path"), obj.get("section_path"), [])
    if not isinstance(section_path, list):
        section_path = [section_path]

    point_type = first_not_none(
        obj.get("point_type"),
        metadata.get("point_type"),
        "document_chunk",
    )

    role = first_not_none(
        obj.get("role"),
        metadata.get("role"),
    )

    outline_id = first_not_none(
        obj.get("outline_id"),
        metadata.get("outline_id"),
    )

    parent_id = first_not_none(
        obj.get("parent_id"),
        metadata.get("parent_id"),
    )

    context_group_id = first_not_none(
        obj.get("context_group_id"),
        metadata.get("context_group_id"),
    )

    parent_title = first_not_none(
        obj.get("parent_title"),
        metadata.get("parent_title"),
        section_path[0] if section_path else None,
    )

    current_heading = first_not_none(
        obj.get("current_heading"),
        metadata.get("current_heading"),
        section_path[1] if len(section_path) > 1 else None,
    )

    unit_start_order = first_not_none(
        metadata.get("unit_start_order"),
        metadata.get("unit_order_start"),
        obj.get("unit_start_order"),
        obj.get("unit_order_start"),
    )

    unit_end_order = first_not_none(
        metadata.get("unit_end_order"),
        metadata.get("unit_order_end"),
        obj.get("unit_end_order"),
        obj.get("unit_order_end"),
    )

    return {
        "point_type": point_type,
        "role": role,
        "outline_id": outline_id,
        "parent_id": parent_id,
        "context_group_id": context_group_id,
        "ancestor_ids": safe_list(first_not_none(obj.get("ancestor_ids"), metadata.get("ancestor_ids")), max_items=50),
        "sibling_ids": safe_list(first_not_none(obj.get("sibling_ids"), metadata.get("sibling_ids")), max_items=100),
        "prev_chunk_id": first_not_none(obj.get("prev_chunk_id"), metadata.get("prev_chunk_id")),
        "next_chunk_id": first_not_none(obj.get("next_chunk_id"), metadata.get("next_chunk_id")),
        "prev_sibling_id": metadata.get("prev_sibling_id"),
        "next_sibling_id": metadata.get("next_sibling_id"),
        "section_path": safe_list(section_path, max_items=20),
        "parent_title": parent_title,
        "current_heading": current_heading,
        "section_path_source": metadata.get("section_path_source"),
        "unit_start_order": unit_start_order,
        "unit_end_order": unit_end_order,
        "unit_order_start": first_not_none(metadata.get("unit_order_start"), unit_start_order),
        "unit_order_end": first_not_none(metadata.get("unit_order_end"), unit_end_order),
        "unit_ids": safe_list(first_not_none(metadata.get("unit_ids"), obj.get("unit_ids")), max_items=500),
        "context_policy": first_not_none(obj.get("context_policy"), metadata.get("context_policy")),
        "depends_on_ids": safe_list(first_not_none(obj.get("depends_on_ids"), metadata.get("depends_on_ids")), max_items=50),
        "depends_on_previous": bool(first_not_none(obj.get("depends_on_previous"), metadata.get("depends_on_previous"), False)),
    }


def normalize_child_points(
    *,
    raw: dict[str, Any],
    customer_id: str,
    source_id: str,
    source_type: str,
    source_name: str | None,
    embedding_model: str,
    extra_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    job_id = raw.get("job_id")
    chunking_model = raw.get("model")
    final_source_name = source_name or raw.get("source_name") or source_id

    chunks = raw.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("Invalid chunks file: root['chunks'] must be a list")

    normalized: list[dict[str, Any]] = []

    for idx, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            continue

        chunk_id = str(chunk.get("chunk_id") or f"{source_id}_chunk_{idx:05d}")
        text = str(chunk.get("text") or "")
        embedding_text = str(chunk.get("embedding_text") or text)

        if not text.strip() and not embedding_text.strip():
            continue

        metadata = dict(chunk.get("metadata") or {})
        chunk_metadata, validation_from_metadata = split_chunk_metadata(metadata)

        validation = {
            "extraction_method": chunk.get("extraction_method"),
            "validation_status": chunk.get("validation_status"),
            **validation_from_metadata,
        }

        common = build_common_payload_fields(obj=chunk, metadata=metadata)
        point_type = common.get("point_type") or "document_chunk"

        if point_type in {"child", "retrieval_child"}:
            point_type = "retrieval_child"

        payload: dict[str, Any] = {
            "customer_id": customer_id,
            "source_id": source_id,
            "source_type": source_type,
            "source_name": final_source_name,
            "revision_key": build_revision_key(final_source_name),
            **common,
            "point_type": point_type,
            "chunk_id": chunk_id,
            "chunk_index": int(chunk.get("order") or idx),
            "title": chunk.get("title"),
            "text": text,
            "embedding_text": embedding_text,
            "summary": chunk.get("summary"),
            "keywords": safe_list(chunk.get("keywords"), max_items=30),
            "positive_questions": safe_list(chunk.get("positive_questions"), max_items=10),
            "negative_questions": safe_list(chunk.get("negative_questions"), max_items=10),
            "topics": safe_list(chunk.get("topics"), max_items=10),
            "entities": safe_list(chunk.get("entities"), max_items=20),
            "references": safe_list(chunk.get("references"), max_items=20),
            "source_start_char": chunk.get("source_start_char"),
            "source_end_char": chunk.get("source_end_char"),
            "start_quote": chunk.get("start_quote"),
            "end_quote": chunk.get("end_quote"),
            "chunking_job_id": job_id,
            "chunking_model": chunking_model,
            "embedding_model": embedding_model,
            "chunk_metadata": chunk_metadata,
            "validation": validation,
            "created_at": utc_now_iso(),
        }

        payload.update(extra_payload)

        point_id = stable_point_id(
            customer_id=customer_id,
            source_id=source_id,
            point_key=chunk_id,
            text=embedding_text,
        )

        normalized.append(
            {
                "id": point_id,
                "text_for_embedding": embedding_text,
                "payload": payload,
            }
        )

    return normalized


def normalize_context_parent_points(
    *,
    raw: dict[str, Any],
    customer_id: str,
    source_id: str,
    source_type: str,
    source_name: str | None,
    embedding_model: str,
    extra_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    job_id = raw.get("job_id")
    chunking_model = raw.get("model")
    final_source_name = source_name or raw.get("source_name") or source_id

    context_units = raw.get("context_units") or []
    if not isinstance(context_units, list):
        return []

    normalized: list[dict[str, Any]] = []

    for idx, ctx in enumerate(context_units, start=1):
        if not isinstance(ctx, dict):
            continue

        context_unit_id = str(ctx.get("context_unit_id") or f"{source_id}_ctx_{idx:05d}")

        embedding_text = str(
            ctx.get("embedding_text")
            or ctx.get("summary")
            or ctx.get("title")
            or ""
        ).strip()

        if not embedding_text:
            continue

        section_path = ctx.get("section_path") or []
        if not isinstance(section_path, list):
            section_path = [section_path]

        payload: dict[str, Any] = {
            "customer_id": customer_id,
            "source_id": source_id,
            "source_type": source_type,
            "source_name": final_source_name,
            "revision_key": build_revision_key(final_source_name),
            "point_type": "context_parent",
            "role": ctx.get("role") or "parent",
            "context_unit_id": context_unit_id,
            "parent_id": ctx.get("parent_id"),
            "context_group_id": ctx.get("context_group_id"),
            "outline_id": ctx.get("outline_id"),
            "title": ctx.get("title"),
            "summary": ctx.get("summary"),
            "text": ctx.get("summary") or ctx.get("title") or "",
            "embedding_text": embedding_text,
            "section_path": safe_list(section_path, max_items=20),
            "parent_title": ctx.get("title"),
            "child_chunk_ids": safe_list(ctx.get("child_chunk_ids"), max_items=1000),
            "child_count": ctx.get("child_count"),
            "starts_at_unit_order": ctx.get("starts_at_unit_order"),
            "ends_before_unit_order": ctx.get("ends_before_unit_order"),
            "unit_start_order": ctx.get("unit_start_order"),
            "unit_end_order": ctx.get("unit_end_order"),
            "source_start_char": ctx.get("source_start_char"),
            "source_end_char": ctx.get("source_end_char"),
            "page_start": ctx.get("page_start"),
            "page_end": ctx.get("page_end"),
            "line_start": ctx.get("line_start"),
            "line_end": ctx.get("line_end"),
            "order_start": ctx.get("order_start"),
            "order_end": ctx.get("order_end"),
            "confidence": ctx.get("confidence"),
            "reason": ctx.get("reason"),
            "chunking_job_id": job_id,
            "chunking_model": chunking_model,
            "embedding_model": embedding_model,
            "created_at": utc_now_iso(),
        }

        payload.update(extra_payload)

        point_id = stable_point_id(
            customer_id=customer_id,
            source_id=source_id,
            point_key=context_unit_id,
            text=embedding_text,
        )

        normalized.append(
            {
                "id": point_id,
                "text_for_embedding": embedding_text,
                "payload": payload,
            }
        )

    return normalized


def normalize_document_chunks(
    raw: dict[str, Any],
    *,
    customer_id: str,
    source_id: str,
    source_type: str,
    source_name: str | None,
    embedding_model: str,
    extra_payload: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    extra_payload = extra_payload or {}

    items: list[dict[str, Any]] = []

    items.extend(
        normalize_child_points(
            raw=raw,
            customer_id=customer_id,
            source_id=source_id,
            source_type=source_type,
            source_name=source_name,
            embedding_model=embedding_model,
            extra_payload=extra_payload,
        )
    )

    items.extend(
        normalize_context_parent_points(
            raw=raw,
            customer_id=customer_id,
            source_id=source_id,
            source_type=source_type,
            source_name=source_name,
            embedding_model=embedding_model,
            extra_payload=extra_payload,
        )
    )

    return items
