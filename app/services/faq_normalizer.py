from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_faq_group_id(
    *,
    customer_id: str,
    source_id: str,
    row_number: int,
    question: str,
) -> str:
    raw = f"faq-group:{customer_id}:{source_id}:{row_number}:{question}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, digest))


def stable_faq_point_id(
    *,
    customer_id: str,
    source_id: str,
    faq_group_id: str,
    question: str,
    question_type: str,
) -> str:
    raw = f"faq-point:{customer_id}:{source_id}:{faq_group_id}:{question_type}:{question}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, digest))


def build_faq_items(
    *,
    customer_id: str,
    source_id: str,
    source_name: str,
    row_number: int,
    question: str,
    answer: str,
    expanded_questions: list[str],
    embedding_model: str,
    title: str | None = None,
    summary: str | None = None,
    keywords: list[str] | None = None,
    faq_metadata: dict[str, Any] | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    extra_payload = extra_payload or {}
    faq_metadata = faq_metadata or {}
    keywords = keywords or []

    original_question = question.strip()
    answer = answer.strip()

    final_title = (title or original_question).strip()
    final_summary = (summary or answer[:500]).strip()
    final_keywords = [str(k).strip() for k in keywords if str(k).strip()]

    faq_group_id = stable_faq_group_id(
        customer_id=customer_id,
        source_id=source_id,
        row_number=row_number,
        question=original_question,
    )

    all_questions: list[tuple[str, str]] = [("original", original_question)]

    seen = {normalize_question(original_question)}

    for q in expanded_questions:
        q = str(q).strip()

        if not q:
            continue

        key = normalize_question(q)

        if key in seen:
            continue

        seen.add(key)
        all_questions.append(("expanded", q))

    items: list[dict[str, Any]] = []

    for index, (question_type, q) in enumerate(all_questions, start=1):
        point_type = "faq_original" if question_type == "original" else "faq_expanded"

        # برای retrieval بهتر، embedding را روی خود سوال می‌گیریم.
        # جواب در payload باقی می‌ماند تا مرحله RAG بتواند پاسخ نهایی بسازد.
        embedding_text = q

        text = f"سوال: {q}\nپاسخ: {answer}"

        chunk_metadata = {
            "content_type": "faq",
            "faq_group_id": faq_group_id,
            "row_number": row_number,
            "question_type": question_type,
            "question_index": index,
            **faq_metadata,
        }

        payload: dict[str, Any] = {
            "customer_id": str(customer_id),
            "source_id": str(source_id),
            "source_type": "faq",
            "source_name": source_name,
            "point_type": point_type,

            "faq_group_id": faq_group_id,
            "faq_row_number": row_number,
            "faq_question_index": index,
            "faq_question_type": question_type,

            "question": q,
            "original_question": original_question,
            "answer": answer,

            "title": final_title,
            "summary": final_summary,
            "keywords": final_keywords,
            "chunk_metadata": chunk_metadata,

            "text": text,
            "embedding_text": embedding_text,
            "embedding_model": embedding_model,
            "created_at": utc_now_iso(),
        }

        payload.update(extra_payload)

        point_id = stable_faq_point_id(
            customer_id=customer_id,
            source_id=source_id,
            faq_group_id=faq_group_id,
            question=q,
            question_type=question_type,
        )

        items.append(
            {
                "id": point_id,
                "text_for_embedding": embedding_text,
                "payload": payload,
            }
        )

    return faq_group_id, items


def normalize_question(text: str) -> str:
    text = text.strip().lower()
    text = text.replace("ي", "ی").replace("ك", "ک")
    return " ".join(text.split())
