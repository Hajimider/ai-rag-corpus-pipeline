"""Tests for frozen embedder, exact BM25, RRF, incremental idempotency, tombstones, rollback, and PG18 adapter probing."""

from __future__ import annotations

import csv
import io
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from corpus.config import tokenize_words
from corpus.governance.pipeline import run_governance_pipeline
from corpus.index.bm25 import BM25Index, bm25_exact_single_score
from corpus.index.builder import build_and_publish_indexes
from corpus.index.embedder import FrozenLocalEmbedder, OpenAIEmbeddingAdapter
from corpus.index.store import LocalWarehouseStore, PostgresCorpusStore
from corpus.ingest.loader import IngestResult, SourceFileMeta
from corpus.retrieval.engine import rrf_fuse


def test_frozen_embedder_guards_save_load_and_openai_disabled(tmp_path: Path, demo_pipeline_bundle):
    # Guard: too few docs (< 128) must be rejected
    tiny = FrozenLocalEmbedder(seed=2026)
    with pytest.raises(ValueError):
        tiny.fit(["tiny corpus doc"] * 10)

    # OpenAI adapter disabled by default
    oa = OpenAIEmbeddingAdapter(enabled=False)
    with pytest.raises(RuntimeError):
        oa.encode(["hello"])

    # Deterministic save/load roundtrip
    emb: FrozenLocalEmbedder = demo_pipeline_bundle["embedder"]
    p = tmp_path / "model.pkl"
    emb.save(p)
    reloaded = FrozenLocalEmbedder.load(p)
    assert reloaded.model_id == emb.model_id
    v1, z1 = emb.transform_query("contrastive bottleneck regularization")
    v2, z2 = reloaded.transform_query("contrastive bottleneck regularization")
    assert z1 == z2
    assert np.allclose(v1, v2, atol=1e-6)

    # Out-of-vocab query yields zero vector cleanly
    qv, is_z = reloaded.transform_query("zzzzxqjv unseenwordxyzzy qqqqq99999")
    assert is_z is True
    assert float(np.linalg.norm(qv)) == 0.0


def test_bm25_exact_formula_and_rrf_tie_break():
    docs = [
        "neural sparse retrieval with reciprocal rank fusion",
        "neural neural optimization for dense vector indexing",
        "conformal calibration under covariate shift",
    ]
    cids = ["chk:b", "chk:a", "chk:c"]
    idx = BM25Index.build(cids, docs)

    # Query with duplicate token ('neural neural retrieval') -> must deduplicate query terms!
    q = "neural neural retrieval"
    hits = idx.search(q, top_k=3)

    # Compute scalar reference
    df_map: Counter[str] = Counter()
    lengths = []
    for d in docs:
        toks = tokenize_words(d)
        lengths.append(len(toks))
        df_map.update(set(toks))
    avgdl = sum(lengths) / len(lengths)

    for ci, score in hits:
        expected = bm25_exact_single_score(q, docs[ci], len(docs), avgdl, df_map)
        assert abs(score - expected) < 1e-5

    # RRF tie-breaking: identical scores -> chunk_id ascending ('chk:a' before 'chk:b')
    fused = rrf_fuse(
        dense_hits=[(0, 0.9), (1, 0.8)],
        bm25_hits=[(1, 5.0), (0, 4.0)],
        chunk_ids=cids,
        top_k=2,
    )
    # Both idx 0 and idx 1 have score 1/61 + 1/62 -> tie breaks to cids[1]='chk:a' < cids[0]='chk:b'
    assert [ci for ci, _ in fused] == [1, 0]


def test_incremental_idempotency_tombstones_and_rollback(tmp_path: Path, demo_pipeline_bundle):
    wh = tmp_path / "inc_wh"
    store = LocalWarehouseStore(warehouse_dir=wh)
    embedder: FrozenLocalEmbedder = demo_pipeline_bundle["embedder"]
    base_ingest: IngestResult = demo_pipeline_bundle["ingest"]

    # Snapshot 1: first 300 records
    ing1 = IngestResult(
        mode="demo",
        records=base_ingest.records[:300],
        sources=[
            SourceFileMeta("s1.csv", "demo/s1.csv", 1000, "sha_v1", 300, 300, {"title": "t", "abstract": "a", "subjects": "s"})
        ],
        total_parsed_rows=300,
        total_loaded_rows=300,
    )
    gov1 = run_governance_pipeline(ing1, wh, tmp_path, persist_warehouse=True, run_exhaustive_audit=False)
    res1 = build_and_publish_indexes(gov1, embedder, store, wh, persist_view_files=True)
    assert res1.incremental_summary["recomputed_embeddings"] > 0

    # Same-batch rerun -> MUST have 0 added rows, 0 rechunked docs, 0 recomputed embeddings!
    res1_rerun = build_and_publish_indexes(gov1, embedder, store, wh, persist_view_files=False)
    inc = res1_rerun.incremental_summary
    assert inc["added_rows"] == 0
    assert inc["rechunked_docs"] == 0
    assert inc["recomputed_embeddings"] == 0
    assert inc["cache_hit_ratio"] == 1.0
    assert inc["is_idempotent_rerun"] is True

    # Snapshot 2: drop first 10 records and add 10 new records (delete + insert -> tombstones!)
    ing2 = IngestResult(
        mode="demo",
        records=base_ingest.records[10:310],
        sources=[
            SourceFileMeta("s1.csv", "demo/s1.csv", 1050, "sha_v2", 300, 300, {"title": "t", "abstract": "a", "subjects": "s"})
        ],
        total_parsed_rows=300,
        total_loaded_rows=300,
    )
    gov2 = run_governance_pipeline(
        ing2, wh, tmp_path, parent_snapshot_id=gov1.snapshot_id, persist_warehouse=True, run_exhaustive_audit=False
    )
    res2 = build_and_publish_indexes(gov2, embedder, store, wh, persist_view_files=True)
    assert gov2.snapshot_id != gov1.snapshot_id
    assert res2.incremental_summary["tombstoned_raw_chunks"] > 0
    assert res2.incremental_summary["cache_hits"] > 0  # unchanged 290 records reused cached embeddings!
    assert store.get_active_snapshot_id() == gov2.snapshot_id
    # Old snapshot still retains its original active chunks
    assert len(store.get_active_chunk_ids(gov1.snapshot_id, "v1_raw")) == len(gov1.raw_chunks)
    assert len(store.get_tombstone_chunk_ids(gov2.snapshot_id, "v1_raw")) > 0

    # Atomic rollback back to snapshot 1
    rolled = store.rollback_snapshot(gov1.snapshot_id)
    assert rolled["snapshot_id"] == gov1.snapshot_id
    assert store.get_active_snapshot_id() == gov1.snapshot_id
    assert store.get_snapshot(gov2.snapshot_id)["status"] == "rolled_back"


def test_postgres_dual_adapter_probe_fallback_and_native(tmp_path: Path, monkeypatch):
    """Simulate PG18 with and without pgvector/pg_trgm privileges; ensure vector(128) SQL never runs on fallback."""
    sql_dir = Path(__file__).resolve().parents[1] / "sql"

    for vector_ok, trgm_ok, expected_adapter in [
        (True, True, "pgvector_hnsw"),
        (False, False, "postgres_array_fallback"),
        (False, True, "postgres_array_fallback"),
    ]:
        executed_sql: list[str] = []

        class FakeCursor:
            def __init__(self, log: list[str] = executed_sql, v_ok: bool = vector_ok, t_ok: bool = trgm_ok):
                self._result = None
                self._log = log
                self._v_ok = v_ok
                self._t_ok = t_ok

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None):
                self._log.append(sql)
                if "SHOW server_version" in sql:
                    self._result = ("18.1",)
                elif "pg_extension" in sql:
                    self._result = (False,)
                elif "CREATE EXTENSION IF NOT EXISTS vector" in sql:
                    if not self._v_ok:
                        raise PermissionError("permission denied to create extension vector")
                elif "CREATE EXTENSION IF NOT EXISTS pg_trgm" in sql:
                    if not self._t_ok:
                        raise PermissionError("permission denied to create extension pg_trgm")

            def fetchone(self):
                return self._result

        class FakeConn:
            autocommit = False

            def cursor(self):
                return FakeCursor()

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        store = PostgresCorpusStore(database_url="postgresql://mock:mock@localhost/mock", warehouse_dir=tmp_path / f"pg_{vector_ok}_{trgm_ok}")
        monkeypatch.setattr(store, "_connect", lambda: FakeConn())
        caps = store.migrate(sql_dir=sql_dir)

        assert caps.adapter == expected_adapter
        assert caps.has_vector is vector_ok
        assert caps.has_pg_trgm is trgm_ok
        joined = "\n".join(executed_sql)
        if vector_ok:
            assert "vector(128)" in joined
            assert caps.degraded_reason is None
        else:
            assert "vector(128)" not in joined
            assert "DOUBLE PRECISION[]" in joined
            assert caps.degraded_reason is not None


def test_postgres_copy_rows_strips_nul_and_preserves_utf8_csv_escaping():
    """Verify _copy_rows strips NUL (0x00) bytes while preserving UTF-8, quotes, tabs, and newlines."""
    captured: list[tuple[str, str]] = []

    class FakeCopyCursor:
        def copy_expert(self, sql: str, file_obj: io.StringIO) -> None:
            captured.append((sql, file_obj.read()))

    cur = FakeCopyCursor()

    # Empty rows -> no-op
    PostgresCorpusStore._copy_rows(cur, "_tmp_chunks", ("id", "body"), [])
    assert captured == []

    rows = [
        (
            "chk:1",
            0,
            False,
            "Corrupted\x00 Title",
            "corrupted\x00\x01\x02\x07\x0b\x0cstream \x00end",
        ),
        (
            "chk:2",
            1,
            True,
            'UTF-8 中文 × ± éñ "quoted"',
            "line1\twith\ttabs, commas, and \"quotes\"\nline2\\emph{latex}\r\nline3",
        ),
        (
            "chk:3",
            2,
            False,
            "\x00only\x00nuls\x00",
            "plain text",
        ),
    ]

    PostgresCorpusStore._copy_rows(
        cur,
        "_tmp_chunks",
        ("chunk_id", "ordinal", "hard_cut", "redacted_title", "redacted_text"),
        rows,
        batch_size=2,
    )

    assert len(captured) == 2
    parsed_rows: list[list[str]] = []
    for sql, payload in captured:
        assert sql == "COPY _tmp_chunks (chunk_id, ordinal, hard_cut, redacted_title, redacted_text) FROM STDIN WITH (FORMAT csv)"
        assert "\x00" not in payload
        assert b"\x00" not in payload.encode("utf-8")
        parsed_rows.extend(csv.reader(io.StringIO(payload)))

    assert parsed_rows == [
        ["chk:1", "0", "False", "Corrupted Title", "corrupted\x01\x02\x07\x0b\x0cstream end"],
        [
            "chk:2",
            "1",
            "True",
            'UTF-8 中文 × ± éñ "quoted"',
            'line1\twith\ttabs, commas, and "quotes"\nline2\\emph{latex}\r\nline3',
        ],
        ["chk:3", "2", "False", "onlynuls", "plain text"],
    ]
