"""Pydantic v2 request and response schemas for the FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SearchRequest(BaseModel):
    query: str = Field(..., description="User search query (1..1000 non-whitespace characters).")
    corpus_version: Literal["raw", "curated"] = Field(
        default="curated",
        description="Target corpus view: 'raw' (v1_raw) or 'curated' (v2_curated).",
    )
    mode: Literal["dense", "bm25", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval mode: dense, bm25, or hybrid (RRF).",
    )
    top_k: int = Field(default=10, ge=1, le=100, description="Number of chunks to return (1..100).")

    @field_validator("query")
    @classmethod
    def validate_query_length(cls, value: str) -> str:
        stripped = value.strip()
        if not (1 <= len(stripped) <= 1000):
            raise ValueError("Query stripped length must be between 1 and 1000 characters.")
        return stripped


class SearchHitSchema(BaseModel):
    rank: int
    chunk_id: str
    canonical_doc_id: str
    title: str
    snippet: str
    score: float


class SearchResponseSchema(BaseModel):
    snapshot_id: str
    model_id: str
    corpus_version: str
    mode: str
    actual_mode: str
    latency_ms: float
    results: list[SearchHitSchema]


class HealthResponseSchema(BaseModel):
    status: Literal["ok", "unavailable"]
    release_id: str | None
    adapter: str
    model_id: str | None
    index_ready: bool
    pg_trgm_enabled: bool
    degraded_reason: str | None


class SnapshotItemSchema(BaseModel):
    snapshot_id: str
    parent_snapshot_id: str | None
    mode: str
    status: str
    adapter: str
    rollback_status: str
    created_at: str
    source_counts: dict[str, Any]
    stage_counts: dict[str, Any]
    index_summary: dict[str, Any]
    incremental_summary: dict[str, Any]


class SnapshotListResponseSchema(BaseModel):
    items: list[SnapshotItemSchema]
    next_cursor: str | None
    total_returned: int
