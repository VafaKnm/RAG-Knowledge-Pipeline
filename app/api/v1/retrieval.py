from app.api.v1.ingest import router as mixed_router
from app.api.v1.route_filters import build_filtered_router


router = build_filtered_router(
    mixed_router,
    include_prefixes=(
        "/api/v1/retrieval/",
        "/api/v1/search",
    ),
)
