-- Optional pg_trgm title trigram index (only executed after probing pg_trgm extension)
CREATE INDEX IF NOT EXISTS idx_rag_chunks_title_trgm
    ON rag.chunks
    USING gin (redacted_title gin_trgm_ops);
