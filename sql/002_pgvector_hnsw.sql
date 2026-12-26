-- Native pgvector 128-dim HNSW backend (only executed after probing vector extension)
ALTER TABLE rag.embeddings
    ADD COLUMN IF NOT EXISTS embedding_vec vector(128);

CREATE TABLE IF NOT EXISTS rag.vector_index_entries (
    snapshot_id TEXT NOT NULL REFERENCES rag.snapshots(snapshot_id),
    corpus_version TEXT NOT NULL CHECK (corpus_version IN ('v1_raw', 'v2_curated')),
    chunk_id TEXT NOT NULL REFERENCES rag.chunks(chunk_id),
    model_id TEXT NOT NULL,
    embedding_vec vector(128) NOT NULL,
    PRIMARY KEY (snapshot_id, corpus_version, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_rag_vec_hnsw_raw
    ON rag.vector_index_entries
    USING hnsw (embedding_vec vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE corpus_version = 'v1_raw';

CREATE INDEX IF NOT EXISTS idx_rag_vec_hnsw_curated
    ON rag.vector_index_entries
    USING hnsw (embedding_vec vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE corpus_version = 'v2_curated';
