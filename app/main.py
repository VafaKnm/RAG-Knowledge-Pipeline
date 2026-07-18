from fastapi import FastAPI

from app.core.config import settings
from app.api.v1.data_pipeline import router as data_pipeline_router
from app.api.v1.retrieval import router as retrieval_router


app = FastAPI(title=settings.app_name)

app.include_router(data_pipeline_router)
app.include_router(retrieval_router)


@app.get("/")
async def root():
    return {
        "service": settings.app_name,
        "status": "ok",
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
    }


# OpenAPI route classification: data-pipeline/retrieval are canonical; knowledge/vector-store are legacy.
# Important:
# - /api/v1/data-pipeline/* is the new/canonical ingestion API.
# - /api/v1/retrieval/* is the new/canonical retrieval API.
# - /api/v1/knowledge/* and /api/v1/vector-store/* are old aliases kept for backward compatibility.
# - Set HIDE_LEGACY_MIXED_API_FROM_SCHEMA=True if you want to remove old aliases from Swagger completely.
HIDE_LEGACY_MIXED_API_FROM_SCHEMA = False

LEGACY_MIXED_API_PREFIXES = (
    "/api/v1/knowledge/",
    "/api/v1/vector-store/",
)

LEGACY_MIXED_API_EXACT = {
    "/api/v1/ingest/chunks-file",
    "/api/v1/search",
}

for _route in app.routes:
    _path = getattr(_route, "path", "")

    _is_legacy = (
        _path in LEGACY_MIXED_API_EXACT
        or any(_path.startswith(_prefix) for _prefix in LEGACY_MIXED_API_PREFIXES)
    )

    if _is_legacy:
        if HIDE_LEGACY_MIXED_API_FROM_SCHEMA:
            setattr(_route, "include_in_schema", False)
        else:
            setattr(_route, "include_in_schema", True)
            setattr(_route, "deprecated", True)
            setattr(_route, "tags", ["legacy-mixed-api"])

