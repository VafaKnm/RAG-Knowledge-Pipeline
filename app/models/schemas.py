from typing import Any, Literal
from pydantic import BaseModel, Field


class DocumentJobCreateResponse(BaseModel):
    status: str
    job_id: str
    customer_id: str
    source_id: str
    source_type: str
    source_name: str
    message: str


class DocumentJobFinalResponse(BaseModel):
    status: str
    collection: str
    job_id: str
    customer_id: str
    source_id: str
    source_type: str
    source_name: str
    total_chunks: int
    upserted_points: int
    vector_size: int


class IngestChunksFileRequest(BaseModel):
    customer_id: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    source_type: Literal["pdf", "txt", "docx", "faq", "audio", "video", "unknown"] = "unknown"
    source_name: str | None = None
    chunks_json_path: str = Field(..., min_length=1)
    extra_payload: dict[str, Any] = Field(default_factory=dict)


class IngestChunksResponse(BaseModel):
    status: str
    collection: str
    customer_id: str
    source_id: str
    total_chunks: int
    upserted_points: int
    vector_size: int


class SearchRequest(BaseModel):
    customer_id: str = Field(..., description="Tenant/customer ID. Search is always filtered by this value.")
    query: str = Field(..., description="User query to embed and search in Qdrant.")
    limit: int = Field(default=5, ge=1, le=50)
    source_ids: list[str] | None = Field(default=None, description="Optional list of source IDs to restrict search.")
    source_types: list[str] | None = Field(default=None, description="Optional list like ['pdf', 'faq'].")


class SearchResult(BaseModel):
    score: float
    payload: dict[str, Any]


class SearchResponse(BaseModel):
    status: str
    total: int
    results: list[SearchResult]


class DeleteSourceResponse(BaseModel):
    status: str
    customer_id: str
    source_id: str
    deleted_points: int


class InspectSourceResponse(BaseModel):
    status: str
    customer_id: str
    source_id: str
    count: int
    points: list[dict[str, Any]]


class CompactSearchResult(BaseModel):
    score: float
    customer_id: str | None = None
    source_id: str | None = None
    source_type: str | None = None
    source_name: str | None = None
    point_type: str | None = None
    chunk_id: str | None = None
    chunk_index: int | None = None
    title: str | None = None
    text_preview: str | None = None


class CompactSearchResponse(BaseModel):
    status: str
    total: int
    results: list[CompactSearchResult]


class GraphSearchRequest(BaseModel):
    customer_id: str = Field(..., description="Tenant/customer ID. Search is always filtered by this value.")
    query: str = Field(..., description="User query to embed and search in Qdrant.")
    limit: int = Field(default=5, ge=1, le=50)
    source_ids: list[str] | None = Field(default=None, description="Optional list of source IDs to restrict search.")
    source_types: list[str] | None = Field(default=None, description="Optional list like ['pdf', 'faq'].")
    include_parent: bool = Field(default=True)
    include_dependencies: bool = Field(default=True)
    include_neighbors: bool = Field(default=True)
    neighbor_window: int = Field(default=1, ge=0, le=3)
    max_parent_groups: int = Field(default=2, ge=0, le=10)
    max_expanded_points: int = Field(default=30, ge=1, le=100)
    debug: bool = Field(default=False)


class GraphSearchResponse(BaseModel):
    status: str
    query: str
    raw_hit_count: int
    selected_hit_count: int
    expanded_count: int
    stats: dict[str, Any]
    group_summaries: list[dict[str, Any]]
    selected_group_ids: list[str]
    context_pack: list[dict[str, Any]] = Field(default_factory=list)
    llm_context: str = ""
    raw_hits: list[dict[str, Any]]
    selected_hits: list[dict[str, Any]]
    expanded_context: list[dict[str, Any]]

