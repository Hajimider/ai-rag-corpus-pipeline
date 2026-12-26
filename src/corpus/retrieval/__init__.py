"""Retrieval package for dense, BM25, and RRF hybrid search."""

from corpus.retrieval.engine import (
    RetrievalEngine,
    SearchHit,
    SearchResponse,
    exact_dense_search,
    rrf_fuse,
)

__all__ = [
    "RetrievalEngine",
    "SearchHit",
    "SearchResponse",
    "exact_dense_search",
    "rrf_fuse",
]
