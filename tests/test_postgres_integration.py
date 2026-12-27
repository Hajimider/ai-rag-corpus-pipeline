"""Real PostgreSQL 18 integration test (executes automatically when DATABASE_URL is configured)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from corpus.config import EMBED_DIM
from corpus.governance.pipeline import run_governance_pipeline
from corpus.index.builder import build_and_publish_indexes
from corpus.index.store import PostgresCorpusStore
from corpus.ingest.loader import IngestResult, SourceFileMeta


@pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL not set; skipping live PostgreSQL 18 integration test.",
)
def test_live_postgres18_migrate_publish_idempotency_and_rollback(tmp_path: Path, demo_pipeline_bundle):
    db_url = os.environ["DATABASE_URL"]
    sql_dir = Path(__file__).resolve().parents[1] / "sql"
    wh = tmp_path / "pg_live_wh"

    store = PostgresCorpusStore(database_url=db_url, warehouse_dir=wh)
    caps = store.migrate(sql_dir=sql_dir)
    assert caps.adapter in ("pgvector_hnsw", "postgres_array_fallback")
    assert caps.pg_version is not None

    # Finite-vector constraint check (NaN must be rejected)
    bad_vec = np.zeros(EMBED_DIM, dtype=np.float32)
    bad_vec[0] = np.nan
    with pytest.raises(ValueError):
        store.upsert_embeddings("mdl_test", {"sha_nan": bad_vec})

    # Publish two small snapshots, verify idempotent rerun and rollback
    embedder = demo_pipeline_bundle["embedder"]
    base_ingest = demo_pipeline_bundle["ingest"]

    ing1 = IngestResult(
        mode="demo",
        records=base_ingest.records[:120],
        sources=[SourceFileMeta("pg_s1.csv", "demo/pg_s1.csv", 500, "pg_sha_1", 120, 120, {"title": "t", "abstract": "a", "subjects": "s"})],
        total_parsed_rows=120,
        total_loaded_rows=120,
    )
    gov1 = run_governance_pipeline(ing1, wh, tmp_path, persist_warehouse=True, run_exhaustive_audit=False)
    build_and_publish_indexes(gov1, embedder, store, wh, persist_view_files=True)

    # Idempotent rerun
    rerun = build_and_publish_indexes(gov1, embedder, store, wh, persist_view_files=False)
    assert rerun.incremental_summary["added_rows"] == 0
    assert rerun.incremental_summary["recomputed_embeddings"] == 0

    # Second snapshot + rollback
    ing2 = IngestResult(
        mode="demo",
        records=base_ingest.records[10:130],
        sources=[SourceFileMeta("pg_s1.csv", "demo/pg_s1.csv", 520, "pg_sha_2", 120, 120, {"title": "t", "abstract": "a", "subjects": "s"})],
        total_parsed_rows=120,
        total_loaded_rows=120,
    )
    gov2 = run_governance_pipeline(ing2, wh, tmp_path, parent_snapshot_id=gov1.snapshot_id, persist_warehouse=True, run_exhaustive_audit=False)
    build_and_publish_indexes(gov2, embedder, store, wh, persist_view_files=True)

    # If native pgvector HNSW is enabled, verify online HNSW cosine search & index usability
    if caps.has_vector:
        assert caps.adapter == "pgvector_hnsw"
        q_vec, is_zero = embedder.transform_query("transformer attention neural architecture optimization")
        assert not is_zero
        hits = store.search_hnsw(gov1.snapshot_id, "v2_curated", q_vec, top_k=5, ef_search=64)
        assert len(hits) == 5
        scores = [sc for _, sc in hits]
        assert all(-1.0001 <= sc <= 1.0001 for sc in scores)
        assert scores == sorted(scores, reverse=True)

    rolled = store.rollback_snapshot(gov1.snapshot_id)
    assert rolled["snapshot_id"] == gov1.snapshot_id
