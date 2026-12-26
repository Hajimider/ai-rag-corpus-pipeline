-- Fallback standard PostgreSQL 18 array backend when vector extension is unavailable
CREATE OR REPLACE FUNCTION rag.is_finite_float_array(arr DOUBLE PRECISION[])
RETURNS BOOLEAN
LANGUAGE SQL
IMMUTABLE
STRICT
AS $$
    SELECT NOT EXISTS (
        SELECT 1
        FROM unnest(arr) AS v
        WHERE v = 'NaN'::double precision
           OR v = 'Infinity'::double precision
           OR v = '-Infinity'::double precision
    );
$$;

ALTER TABLE rag.embeddings
    ADD COLUMN IF NOT EXISTS embedding_arr DOUBLE PRECISION[];

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_rag_embeddings_arr_dim_finite'
    ) THEN
        ALTER TABLE rag.embeddings
            ADD CONSTRAINT chk_rag_embeddings_arr_dim_finite
            CHECK (
                embedding_arr IS NULL
                OR (
                    array_ndims(embedding_arr) = 1
                    AND array_length(embedding_arr, 1) = 128
                    AND rag.is_finite_float_array(embedding_arr)
                )
            );
    END IF;
END $$;
