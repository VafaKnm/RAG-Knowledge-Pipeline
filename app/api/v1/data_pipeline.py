from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, File, Form, UploadFile

from app.api.v1.ingest import router as mixed_router
from app.api.v1.route_filters import build_alias_router, build_filtered_router


router = APIRouter(tags=["data-pipeline"])


legacy_router = build_filtered_router(
    mixed_router,
    include_prefixes=(
        "/api/v1/knowledge/",
        "/api/v1/vector-store/",
        "/api/v1/ingest/chunks-file",
    ),
)

data_pipeline_alias_router = build_alias_router(
    mixed_router,
    path_replacements=(
        ("/api/v1/knowledge/", "/api/v1/data-pipeline/"),
        ("/api/v1/vector-store/", "/api/v1/data-pipeline/vector-store/"),
        ("/api/v1/ingest/chunks-file", "/api/v1/data-pipeline/chunks-file"),
    ),
    exclude_paths=(
        "/api/v1/knowledge/faq-excel-jobs",
        "/api/v1/knowledge/jobs/{job_id}/faq-expanded",
        "/api/v1/knowledge/jobs/{job_id}/faq-points",
    ),
)


@router.post(
    "/api/v1/data-pipeline/asr-jobs",
    summary="Create a mock ASR data-pipeline job",
)
async def create_asr_data_pipeline_job_mock(
    file: UploadFile = File(...),
    customer_id: str = Form(...),
    source_id: str | None = Form(default=None),
    source_name: str | None = Form(default=None),
    source_type: str = Form(default="audio"),
    language: str = Form(default="fa"),
    mock_transcript: str | None = Form(default=None),
):
    current_pos = file.file.tell()
    file.file.seek(0, 2)
    file_size_bytes = file.file.tell()
    file.file.seek(current_pos)

    job_id = f"asr_mock_{uuid4()}"
    resolved_source_id = source_id or job_id
    resolved_source_name = source_name or file.filename

    transcript = mock_transcript or (
        "Mock ASR transcript. This placeholder will be replaced by the Dockerized ASR service output."
    )

    return {
        "status": "mocked",
        "job_id": job_id,
        "customer_id": customer_id,
        "source_id": resolved_source_id,
        "source_name": resolved_source_name,
        "source_type": source_type,
        "language": language,
        "file": {
            "filename": file.filename,
            "content_type": file.content_type,
            "size_bytes": file_size_bytes,
        },
        "pipeline": {
            "stage": "asr_mock_completed",
            "asr_completed": True,
            "chunking_completed": False,
            "metadata_completed": False,
            "qdrant_upsert_completed": False,
            "indexed": False,
        },
        "asr_text": transcript,
        "next_step": {
            "target": "text_chunking_metadata_qdrant_pipeline",
            "implemented": False,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


router.include_router(legacy_router)
router.include_router(data_pipeline_alias_router)
