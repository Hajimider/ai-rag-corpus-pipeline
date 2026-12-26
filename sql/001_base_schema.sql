-- Base schema for RAG multi-source corpus governance & incremental retrieval (PostgreSQL 18)
CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE IF NOT EXISTS rag.snapshots (
    snapshot_id TEXT PRIMARY KEY,
    parent_snapshot_id TEXT NULL,
    batch_id TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('demo', 'full')),
    model_id TEXT NOT NULL,
    manifest_json JSONB NOT NULL,
    retrieval_config JSONB NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('staging', 'active', 'superseded', 'rolled_back')),
    adapter TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS rag.release_pointers (
    pointer_name TEXT PRIMARY KEY,
    active_snapshot_id TEXT NOT NULL REFERENCES rag.snapshots(snapshot_id),
    previous_snapshot_id TEXT NULL REFERENCES rag.snapshots(snapshot_id),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS rag.documents (
    corpus_version TEXT NOT NULL CHECK (corpus_version IN ('v1_raw', 'v2_curated')),
    doc_version_key TEXT NOT NULL,
    snapshot_id TEXT NOT NULL REFERENCES rag.snapshots(snapshot_id),
    doc_id TEXT NOT NULL,
    source_row_id TEXT NOT NULL,
    canonical_doc_id TEXT NOT NULL,
    cluster_id TEXT NOT NULL,
    rep_doc_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    is_indexable BOOLEAN NOT NULL DEFAULT TRUE,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (corpus_version, doc_version_key)
);

CREATE INDEX IF NOT EXISTS idx_rag_documents_snapshot_view
    ON rag.documents (snapshot_id, corpus_version);

CREATE TABLE IF NOT EXISTS rag.chunks (
    chunk_id TEXT PRIMARY KEY,
    corpus_version TEXT NOT NULL CHECK (corpus_version IN ('v1_raw', 'v2_curated')),
    doc_id TEXT NOT NULL,
    canonical_doc_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    char_start INTEGER NOT NULL CHECK (char_start >= 0),
    char_end INTEGER NOT NULL CHECK (char_end >= char_start),
    hard_cut BOOLEAN NOT NULL DEFAULT FALSE,
    redacted_title TEXT NOT NULL,
    redacted_text TEXT NOT NULL,
    content_sha256 TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_content_sha
    ON rag.chunks (content_sha256);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_id
    ON rag.chunks (corpus_version, doc_id);

CREATE TABLE IF NOT EXISTS rag.embeddings (
    model_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    dim INTEGER NOT NULL DEFAULT 128 CHECK (dim = 128),
    is_zero_vector BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (model_id, content_sha256)
);

CREATE TABLE IF NOT EXISTS rag.membership (
    snapshot_id TEXT NOT NULL REFERENCES rag.snapshots(snapshot_id),
    corpus_version TEXT NOT NULL CHECK (corpus_version IN ('v1_raw', 'v2_curated')),
    chunk_id TEXT NOT NULL REFERENCES rag.chunks(chunk_id),
    is_visible BOOLEAN NOT NULL DEFAULT TRUE,
    is_tombstone BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (snapshot_id, corpus_version, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_rag_membership_active
    ON rag.membership (snapshot_id, corpus_version)
    WHERE is_visible = TRUE AND is_tombstone = FALSE;

CREATE TABLE IF NOT EXISTS rag.eval_pairs (
    eval_run_id TEXT NOT NULL,
    query_id TEXT NOT NULL,
    snapshot_id TEXT NOT NULL REFERENCES rag.snapshots(snapshot_id),
    category TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('dense', 'bm25', 'hybrid')),
    rank_a INTEGER NULL,
    rank_b INTEGER NULL,
    hit5_a BOOLEAN NOT NULL,
    hit5_b BOOLEAN NOT NULL,
    hit10_a BOOLEAN NOT NULL,
    hit10_b BOOLEAN NOT NULL,
    mrr10_a DOUBLE PRECISION NOT NULL,
    mrr10_b DOUBLE PRECISION NOT NULL,
    ndcg10_a DOUBLE PRECISION NOT NULL,
    ndcg10_b DOUBLE PRECISION NOT NULL,
    dup5_a DOUBLE PRECISION NOT NULL,
    dup5_b DOUBLE PRECISION NOT NULL,
    latency_ms_a DOUBLE PRECISION NOT NULL,
    latency_ms_b DOUBLE PRECISION NOT NULL,
    order_ab BOOLEAN NOT NULL DEFAULT TRUE,
    error_flag BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (eval_run_id, query_id, mode)
);
