from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.services.internal_chunker import InternalChunker
from app.services.chunk_normalizer import normalize_document_chunks
from app.services.embedding_client import EmbeddingClient
from app.services.qdrant_service import QdrantService


def now_job_id(prefix: str = "ocr_only_chunk") -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


async def embed_and_upsert(
    *,
    chunks_json: dict[str, Any],
    customer_id: str,
    source_id: str,
    source_type: str,
    source_name: str,
    replace_existing: bool,
) -> dict[str, Any]:
    items = normalize_document_chunks(
        chunks_json,
        customer_id=customer_id,
        source_id=source_id,
        source_type=source_type,
        source_name=source_name,
        embedding_model=settings.embedding_model,
        extra_payload={
            "ingestion_pipeline": "ocr_text_only_chunking_test",
            "chunking_job_id": chunks_json.get("job_id"),
            "ocr_skipped": True,
        },
    )

    if not items:
        return {
            "total_chunks": 0,
            "upserted_points": 0,
            "vector_size": 0,
        }

    qdrant = QdrantService()
    embedder = EmbeddingClient()

    if replace_existing:
        deleted = await qdrant.delete_source(
            customer_id=customer_id,
            source_id=source_id,
        )
    else:
        deleted = 0

    first_vector = await embedder.embed_one(items[0]["text_for_embedding"])
    vector_size = len(first_vector)

    await qdrant.ensure_collection(vector_size=vector_size)

    vectors = [first_vector]
    remaining = items[1:]
    batch_size = max(1, int(getattr(settings, "batch_size", 16)))

    for start in range(0, len(remaining), batch_size):
        batch = remaining[start : start + batch_size]
        texts = [x["text_for_embedding"] for x in batch]
        batch_vectors = await embedder.embed_batch(texts)
        vectors.extend(batch_vectors)
        print(f"embedded batch: start={start}, size={len(batch)}, total_vectors={len(vectors)}")

    upserted = await qdrant.upsert_points(items, vectors)

    return {
        "total_chunks": len(items),
        "deleted_old_points": deleted,
        "upserted_points": upserted,
        "vector_size": vector_size,
        "collection": settings.qdrant_collection,
        "embedding_model": settings.embedding_model,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run chunking + metadata + relation builder directly from an existing OCR text file. OCR is skipped."
    )
    parser.add_argument(
        "--ocr-text-path",
        required=True,
        help="Path to existing final_ocr.txt",
    )
    parser.add_argument(
        "--source-name",
        default="ocr_text_source.txt",
        help="Logical source name used in chunk metadata.",
    )
    parser.add_argument(
        "--job-id",
        default=None,
        help="Optional job_id. If omitted, a unique id is generated.",
    )
    parser.add_argument(
        "--output-dir",
        default="/tmp/ocr_only_chunk_test",
        help="Directory to write final_chunks.json and summary.json.",
    )
    parser.add_argument(
        "--customer-id",
        default="test_customer_v3",
        help="Used only when --index-qdrant is passed.",
    )
    parser.add_argument(
        "--source-id",
        default="ocr_only_chunk_test",
        help="Used only when --index-qdrant is passed.",
    )
    parser.add_argument(
        "--source-type",
        default="docx",
        help="Used only when --index-qdrant is passed.",
    )
    parser.add_argument(
        "--index-qdrant",
        action="store_true",
        help="Embed and upsert chunks to Qdrant after chunking.",
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="Delete existing Qdrant points for customer_id/source_id before upsert.",
    )

    args = parser.parse_args()

    ocr_path = Path(args.ocr_text_path)
    if not ocr_path.exists():
        raise FileNotFoundError(f"OCR text file not found: {ocr_path}")

    text = ocr_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"OCR text is empty: {ocr_path}")

    job_id = args.job_id or now_job_id()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("OCR is skipped.")
    print("job_id:", job_id)
    print("ocr_text_path:", ocr_path)
    print("ocr_text_chars:", len(text))
    print("source_name:", args.source_name)
    print("output_dir:", output_dir)

    chunker = InternalChunker()

    started = time.time()
    chunks_json = await chunker.chunk_text(
        text=text,
        source_name=args.source_name,
        job_id=job_id,
    )
    elapsed = round(time.time() - started, 2)

    final_chunks_path = output_dir / "final_chunks.json"
    write_json(final_chunks_path, chunks_json)

    stats = chunks_json.get("stats") or {}
    relations_stats = stats.get("relations") or {}

    summary = {
        "job_id": job_id,
        "source_name": args.source_name,
        "ocr_text_path": str(ocr_path),
        "ocr_text_chars": len(text),
        "elapsed_seconds": elapsed,
        "chunking_strategy": chunks_json.get("chunking_strategy"),
        "total_chunks": chunks_json.get("total_chunks"),
        "total_context_units": chunks_json.get("total_context_units"),
        "total_relations": chunks_json.get("total_relations"),
        "relations_stats": relations_stats,
        "llm_usage": stats.get("llm_usage"),
        "chunk_char_lengths": stats.get("chunk_char_lengths"),
        "final_chunks_path": str(final_chunks_path),
    }

    if args.index_qdrant:
        print("Indexing to Qdrant...")
        upsert_result = await embed_and_upsert(
            chunks_json=chunks_json,
            customer_id=args.customer_id,
            source_id=args.source_id,
            source_type=args.source_type,
            source_name=args.source_name,
            replace_existing=bool(args.replace_existing),
        )
        summary["qdrant"] = upsert_result
        write_json(output_dir / "qdrant_upsert_result.json", upsert_result)

    write_json(output_dir / "summary.json", summary)

    print("\nDone.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
