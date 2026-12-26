"""Indexing, local frozen embeddings, BM25, and dual PostgreSQL 18 / local storage."""

from corpus.index.bm25 import BM25Index
from corpus.index.builder import IndexBuildResult, ViewIndex, build_and_publish_indexes
from corpus.index.embedder import FrozenLocalEmbedder, OpenAIEmbeddingAdapter
from corpus.index.store import (
    BackendCapabilities,
    LocalWarehouseStore,
    PostgresCorpusStore,
    create_store,
)

__all__ = [
    "BM25Index",
    "BackendCapabilities",
    "FrozenLocalEmbedder",
    "IndexBuildResult",
    "LocalWarehouseStore",
    "OpenAIEmbeddingAdapter",
    "PostgresCorpusStore",
    "ViewIndex",
    "build_and_publish_indexes",
    "create_store",
]
