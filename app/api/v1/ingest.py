from __future__ import annotations
from app.services.source_identity import build_revision_key
import json
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile, File, Form, Response

from app.core.config import settings
from app.models.schemas import (
    DocumentJobCreateResponse,
    DocumentJobFinalResponse,
    IngestChunksFileRequest,
    IngestChunksResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    DeleteSourceResponse,
    InspectSourceResponse,
    CompactSearchResult,
    CompactSearchResponse,
    GraphSearchRequest,
    GraphSearchResponse,
)
from app.services.ingest_service import IngestService
from app.services.graph_retrieval_service import GraphAwareRetrievalService
from app.services.priority_context_retrieval_service import PriorityContextRetrievalService

router = APIRouter(prefix="/api/v1", tags=["Knowledge Ingestion & Retrieval"])


def parse_extra_payload(raw: str | None) -> dict:
    if raw is None:
        return {}

    raw = raw.strip()

    if not raw or raw.lower() in {"string", "null", "none"}:
        return {}

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=400,
            detail=(
                "extra_payload_json must be a valid JSON object. "
                "Example: {} or {\"category\":\"support\"}. "
                f"Parser error: {repr(e)}"
            ),
        ) from e

    if not isinstance(data, dict):
        raise HTTPException(
            status_code=400,
            detail="extra_payload_json must be a JSON object like {}",
        )

    return data


def clean_source_id(source_id: str | None, filename: str) -> str:
    cleaned = (source_id or "").strip()

    if not cleaned or cleaned.lower() in {"string", "null", "none"}:
        cleaned_name = filename.rsplit(".", 1)[0].replace(" ", "_")
        return f"{cleaned_name}_{uuid4()}"

    return cleaned


def clean_source_type(source_type: str | None) -> str | None:
    cleaned = (source_type or "").strip().lower()

    if cleaned in {"", "string", "null", "none"}:
        return None

    return cleaned


def clean_optional_list(values: list[str] | None) -> list[str] | None:
    if not values:
        return None

    cleaned = []

    for v in values:
        item = str(v).strip()
        if not item:
            continue
        if item.lower() in {"string", "null", "none"}:
            continue
        cleaned.append(item)

    return cleaned or None


@router.post(
    "/knowledge/document-jobs",
    response_model=DocumentJobCreateResponse,
    summary="Create an ingestion job for document/audio/video",
    description=(
        "Uploads a file and creates a background ingestion job. "
        "Supported documents: PDF, TXT, DOC, DOCX. These go through OCR/rendering pipeline. "
        "Supported media: WAV, MP3, M4A, OGG, FLAC, MP4, MOV, AVI, MKV, WEBM. "
        "Media files go through ASR pipeline. Both pipelines then run chunking + metadata, embedding, and Qdrant indexing."
    ),
)
async def create_document_ingestion_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(
        ...,
        description="Input file. Supported: PDF, TXT, DOC, DOCX, WAV, MP3, M4A, OGG, FLAC, MP4, MOV, AVI, MKV, WEBM.",
    ),
    customer_id: str = Form(
        ...,
        description="Tenant/customer ID. All Qdrant searches are filtered by this value.",
    ),
    source_id: str | None = Form(
        default=None,
        description=(
            "Stable source/file ID. If you ingest again with the same customer_id + source_id, "
            "old Qdrant points for that source will be replaced."
        ),
    ),
    source_type: str | None = Form(
        default=None,
        description=(
            "Type: pdf, txt, doc, docx, audio, video. "
            "If omitted, it is detected from filename extension."
        ),
    ),
    extra_payload_json: str | None = Form(
        default=None,
        description="Optional JSON object added to every Qdrant payload. Example: {\"category\":\"manual\"}",
    ),
):
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="file.filename is required")

        content = await file.read()

        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        extra_payload = parse_extra_payload(extra_payload_json)
        revision_key = build_revision_key(file.filename)
        if revision_key:
            extra_payload["revision_key"] = revision_key
            extra_payload.setdefault("update_strategy", "source_id_or_source_name_or_revision_key")

        final_source_id = clean_source_id(source_id, file.filename)
        final_source_type = clean_source_type(source_type)

        service = IngestService()

        job = service.create_document_job(
            customer_id=customer_id,
            source_id=final_source_id,
            filename=file.filename,
            content=content,
            source_type=final_source_type,
            extra_payload=extra_payload,
        )

        background_tasks.add_task(service.process_document_job, job["job_id"])

        return DocumentJobCreateResponse(
            status=job["status"],
            job_id=job["job_id"],
            customer_id=job["customer_id"],
            source_id=job["source_id"],
            source_type=job["source_type"],
            source_name=job["source_name"],
            message="Data pipeline job created. Use GET /api/v1/data-pipeline/jobs/{job_id} to check status.",
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.post(
    "/knowledge/faq-excel-jobs",
    response_model=DocumentJobCreateResponse,
    summary="Create a FAQ Excel ingestion job",
    description=(
        "Uploads an Excel file containing FAQ pairs. Column A must contain questions and column B must contain answers. "
        "For each row, the original question and expanded questions are stored as separate Qdrant points. "
        "Re-uploading with the same customer_id + source_id replaces all previous FAQ points for that source."
    ),
)
async def create_faq_excel_ingestion_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(
        ...,
        description="FAQ Excel file. Column A = question, Column B = answer. Supported: .xlsx/.xlsm",
    ),
    customer_id: str = Form(
        ...,
        description="Tenant/customer ID. All FAQ points will be stored under this customer.",
    ),
    source_id: str | None = Form(
        default=None,
        description=(
            "Stable FAQ source ID. Use the same source_id when editing/replacing the FAQ Excel file."
        ),
    ),
    expand_count: int = Form(
        default=25,
        description="Number of expanded questions to generate per original question. Default is 25.",
    ),
    extra_payload_json: str | None = Form(
        default=None,
        description='Optional JSON object added to every Qdrant payload. Example: {"category":"support_faq"}',
    ),
):
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="file.filename is required")

        if not file.filename.lower().endswith((".xlsx", ".xlsm")):
            raise HTTPException(status_code=400, detail="FAQ file must be .xlsx or .xlsm")

        content = await file.read()

        if not content:
            raise HTTPException(status_code=400, detail="Uploaded FAQ Excel file is empty")

        extra_payload = parse_extra_payload(extra_payload_json)
        revision_key = build_revision_key(file.filename)
        if revision_key:
            extra_payload["revision_key"] = revision_key
            extra_payload.setdefault("update_strategy", "source_id_or_source_name_or_revision_key")
        final_source_id = clean_source_id(source_id, file.filename)

        service = IngestService()

        job = service.create_faq_excel_job(
            customer_id=customer_id,
            source_id=final_source_id,
            filename=file.filename,
            content=content,
            expand_count=expand_count,
            extra_payload=extra_payload,
        )

        background_tasks.add_task(service.process_faq_excel_job, job["job_id"])

        return DocumentJobCreateResponse(
            status=job["status"],
            job_id=job["job_id"],
            customer_id=job["customer_id"],
            source_id=job["source_id"],
            source_type=job["source_type"],
            source_name=job["source_name"],
            message=(
                "FAQ Excel ingestion job created. "
                "Use GET /api/v1/knowledge/jobs/{job_id} to check status."
            ),
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/knowledge/jobs/{job_id}",
    summary="Get ingestion job status",
    description=(
        "Returns full metadata for one ingestion job, including current status, stages, artifacts, stats, "
        "and error/traceback if the job failed."
    ),
)
async def get_knowledge_job(job_id: str):
    try:
        return IngestService().get_job_status(job_id)

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/knowledge/jobs/{job_id}/logs",
    summary="Get ingestion job logs",
    description=(
        "Returns structured logs for one ingestion job. Use this to verify whether the file reached OCR/ASR, "
        "whether OCR/ASR returned text, whether chunking started, and whether Qdrant upsert succeeded."
    ),
)
async def get_knowledge_job_logs(job_id: str, limit: int = 200):
    try:
        return {
            "status": "ok",
            "job_id": job_id,
            "logs": IngestService().get_job_logs(job_id, limit=limit),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/knowledge/jobs/{job_id}/ocr-text",
    summary="Get saved OCR text",
    description="Returns the saved OCR text artifact for document jobs.",
)
async def get_knowledge_job_ocr_text(job_id: str):
    try:
        text = IngestService().get_job_ocr_text(job_id)
        return Response(content=text, media_type="text/plain; charset=utf-8")

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/knowledge/jobs/{job_id}/asr-text",
    summary="Get saved ASR text",
    description="Returns the saved ASR text artifact for audio/video jobs.",
)
async def get_knowledge_job_asr_text(job_id: str):
    try:
        text = IngestService().get_job_asr_text(job_id)
        return Response(content=text, media_type="text/plain; charset=utf-8")

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/knowledge/jobs/{job_id}/chunks",
    summary="Get saved chunks",
    description="Returns saved final_chunks.json.",
)
async def get_knowledge_job_chunks(job_id: str):
    try:
        return IngestService().get_job_chunks(job_id)

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/knowledge/jobs/{job_id}/faq-expanded",
    summary="Get saved FAQ expansion artifact",
    description=(
        "Returns expanded_faq.json for FAQ Excel jobs. "
        "This includes each original FAQ row, generated question variants, faq_group_id, and total points."
    ),
)
async def get_knowledge_job_faq_expanded(job_id: str):
    try:
        return IngestService().get_job_faq_expanded(job_id)

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/knowledge/jobs/{job_id}/faq-points",
    summary="Get saved FAQ points preview artifact",
    description=(
        "Returns faq_points_preview.json for FAQ Excel jobs. "
        "This shows the exact Qdrant point payloads and embedding texts generated from FAQ expansion."
    ),
)
async def get_knowledge_job_faq_points(job_id: str):
    try:
        return IngestService().get_job_faq_points(job_id)

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/knowledge/jobs/{job_id}/resume-indexing",
    response_model=DocumentJobFinalResponse,
    summary="Resume embedding and Qdrant indexing from saved chunks",
    description=(
        "Use this when OCR/ASR and chunking succeeded but embedding or Qdrant upsert failed. "
        "The endpoint reads saved final_chunks.json and continues from embedding/indexing."
    ),
)
async def resume_knowledge_job_indexing(job_id: str):
    try:
        service = IngestService()
        meta = service.get_job_status(job_id)

        result = await service.resume_indexing_from_chunks(job_id)

        return DocumentJobFinalResponse(
            status="ok",
            collection=settings.qdrant_collection,
            job_id=job_id,
            customer_id=meta["customer_id"],
            source_id=meta["source_id"],
            source_type=meta["source_type"],
            source_name=meta["source_name"],
            total_chunks=result["total_chunks"],
            upserted_points=result["upserted_points"],
            vector_size=result["vector_size"],
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/vector-store/sources/{customer_id}/{source_id}",
    response_model=InspectSourceResponse,
    summary="Inspect one source in Qdrant",
    description="Shows count and compact previews of Qdrant points for one customer_id + source_id.",
)
async def inspect_vector_source(customer_id: str, source_id: str, limit: int = 20):
    try:
        result = await IngestService().inspect_source(
            customer_id=customer_id,
            source_id=source_id,
            limit=limit,
        )

        return InspectSourceResponse(
            status="ok",
            customer_id=result["customer_id"],
            source_id=result["source_id"],
            count=result["count"],
            points=result["points"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    "/vector-store/sources/{customer_id}/{source_id}",
    response_model=DeleteSourceResponse,
    summary="Delete one source from Qdrant",
    description="Deletes all Qdrant points matching customer_id + source_id.",
)
async def delete_vector_source(customer_id: str, source_id: str):
    try:
        result = await IngestService().delete_source(
            customer_id=customer_id,
            source_id=source_id,
        )

        return DeleteSourceResponse(
            status="ok",
            customer_id=result["customer_id"],
            source_id=result["source_id"],
            deleted_points=result["deleted_points"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/retrieval/search-compact",
    response_model=CompactSearchResponse,
    summary="Search vector store with compact output",
    description=(
        "Embeds the query and searches Qdrant with mandatory customer_id filtering. "
        "source_ids/source_types are optional debug filters and should usually be empty in chatbot usage."
    ),
)
async def retrieval_search_compact(req: SearchRequest):
    try:
        service = IngestService()

        hits = await service.search(
            customer_id=req.customer_id,
            query=req.query,
            limit=req.limit,
            source_ids=clean_optional_list(req.source_ids),
            source_types=clean_optional_list(req.source_types),
        )

        results = []

        for hit in hits:
            payload = hit.payload or {}
            text = str(payload.get("text") or "")

            results.append(
                CompactSearchResult(
                    score=float(hit.score),
                    customer_id=payload.get("customer_id"),
                    source_id=payload.get("source_id"),
                    source_type=payload.get("source_type"),
                    source_name=payload.get("source_name"),
                    point_type=payload.get("point_type"),
                    chunk_id=payload.get("chunk_id"),
                    chunk_index=payload.get("chunk_index"),
                    title=payload.get("title"),
                    text_preview=text[:700],
                )
            )

        return CompactSearchResponse(
            status="ok",
            total=len(results),
            results=results,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/retrieval/search-expanded",
    response_model=GraphSearchResponse,
    summary="Graph-aware retrieval with parent/dependency/neighbor context expansion",
    description=(
        "Searches only retrieval_child points first, then expands context by fetching parent, dependencies, "
        "and same-parent neighbors. Uses max_parent_groups for group-level pruning."
    ),
)
async def retrieval_search_expanded(req: GraphSearchRequest):
    try:
        service = GraphAwareRetrievalService()

        return await service.search_with_context(
            customer_id=req.customer_id,
            query=req.query,
            limit=req.limit,
            source_ids=clean_optional_list(req.source_ids),
            source_types=clean_optional_list(req.source_types),
            include_parent=req.include_parent,
            include_dependencies=req.include_dependencies,
            include_neighbors=req.include_neighbors,
            neighbor_window=req.neighbor_window,
            max_parent_groups=req.max_parent_groups,
            max_expanded_points=req.max_expanded_points,
            debug=req.debug,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




@router.post(
    "/retrieval/priority-context-search",
    summary="Priority-aware retrieval with positive-question search and context expansion",
    description=(
        "Searches both normal chunk vectors and positive_question vectors. "
        "Positive-question hits are mapped back to their target chunks. "
        "Then seed chunks are deduplicated, selected by priority quotas, and expanded using context_policy."
    ),
)
async def retrieval_priority_context_search(req: dict):
    try:
        customer_id = str(req.get("customer_id") or "").strip()
        query = str(req.get("query") or "").strip()

        if not customer_id:
            raise HTTPException(status_code=400, detail="customer_id is required")

        if not query:
            raise HTTPException(status_code=400, detail="query is required")

        service = PriorityContextRetrievalService()

        return await service.search(
            customer_id=customer_id,
            query=query,
            quotas=req.get("quotas"),
            source_ids=clean_optional_list(req.get("source_ids")),
            source_types=clean_optional_list(req.get("source_types")),
            search_positive_questions=bool(req.get("search_positive_questions", True)),
            expand_context=bool(req.get("expand_context", True)),
            candidate_multiplier=int(req.get("candidate_multiplier", 8)),
            max_candidates_per_priority=int(req.get("max_candidates_per_priority", 100)),
            debug=bool(req.get("debug", False)),
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/chunks-file", response_model=IngestChunksResponse, include_in_schema=False)
async def ingest_chunks_file(req: IngestChunksFileRequest):
    try:
        service = IngestService()

        result = await service.ingest_chunks_file(
            customer_id=req.customer_id,
            source_id=req.source_id,
            source_type=req.source_type,
            source_name=req.source_name,
            chunks_json_path=req.chunks_json_path,
            extra_payload=req.extra_payload,
        )

        return IngestChunksResponse(
            status="ok",
            collection=settings.qdrant_collection,
            customer_id=req.customer_id,
            source_id=req.source_id,
            total_chunks=result["total_chunks"],
            upserted_points=result["upserted_points"],
            vector_size=result["vector_size"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=SearchResponse, include_in_schema=False)
async def search(req: SearchRequest):
    try:
        service = IngestService()

        hits = await service.search(
            customer_id=req.customer_id,
            query=req.query,
            limit=req.limit,
            source_ids=clean_optional_list(req.source_ids),
            source_types=clean_optional_list(req.source_types),
        )

        results = [
            SearchResult(
                score=float(hit.score),
                payload=hit.payload or {},
            )
            for hit in hits
        ]

        return SearchResponse(
            status="ok",
            total=len(results),
            results=results,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
