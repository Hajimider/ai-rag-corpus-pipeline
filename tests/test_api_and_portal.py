"""Tests for FastAPI endpoints, portal_snapshot strict privacy whitelist, and 6-combo benchmark."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from corpus.api.app import AppRuntime, create_app
from corpus.api.portal_export import (
    PORTAL_TOP_LEVEL_KEYS,
    build_portal_snapshot,
    export_portal_snapshot,
    validate_portal_snapshot,
)
from corpus.eval.benchmark import run_benchmark
from corpus.eval.runner import run_paired_evaluation
from corpus.index.store import BackendCapabilities, LocalWarehouseStore


def test_api_all_four_endpoints_and_error_codes(tmp_path: Path, demo_pipeline_bundle):
    # 1. Unavailable runtime -> /healthz returns 503, /v1/eval/comparison returns 404
    empty_store = LocalWarehouseStore(tmp_path / "empty_wh")
    unready_rt = AppRuntime(
        store=empty_store,
        engine=None,
        capabilities=BackendCapabilities(adapter="local_warehouse", degraded_reason="no active release"),
        release_id=None,
    )
    unready_client = TestClient(create_app(runtime=unready_rt))
    r_503 = unready_client.get("/healthz")
    assert r_503.status_code == 503
    assert r_503.json()["index_ready"] is False
    assert unready_client.get("/v1/eval/comparison").status_code == 404

    # 2. Ready runtime
    store = demo_pipeline_bundle["store"]
    engine = demo_pipeline_bundle["engine"]
    gov = demo_pipeline_bundle["gov"]
    rt = AppRuntime(
        store=store,
        engine=engine,
        capabilities=store.capabilities,
        release_id=gov.snapshot_id,
    )
    app = create_app(runtime=rt)
    client = TestClient(app)

    # /healthz -> 200
    r_ok = client.get("/healthz")
    assert r_ok.status_code == 200
    assert r_ok.json()["release_id"] == gov.snapshot_id
    assert r_ok.json()["index_ready"] is True

    # /v1/retrieval/search -> 200 & 422 validation
    r_search = client.post(
        "/v1/retrieval/search",
        json={"query": "contrastive bottleneck regularization", "corpus_version": "curated", "mode": "hybrid", "top_k": 5},
    )
    assert r_search.status_code == 200
    body = r_search.json()
    assert body["corpus_version"] == "v2_curated"
    assert len(body["results"]) == 5
    assert [h["rank"] for h in body["results"]] == [1, 2, 3, 4, 5]

    # Invalid queries -> 422
    assert client.post("/v1/retrieval/search", json={"query": "   ", "corpus_version": "raw", "mode": "hybrid"}).status_code == 422
    assert client.post("/v1/retrieval/search", json={"query": "ok", "corpus_version": "invalid", "mode": "hybrid"}).status_code == 422
    assert client.post("/v1/retrieval/search", json={"query": "ok", "corpus_version": "raw", "mode": "hybrid", "top_k": 101}).status_code == 422
    assert client.post("/v1/retrieval/search", json={"query": "x" * 1001, "corpus_version": "raw", "mode": "bm25"}).status_code == 422

    # /v1/corpus/snapshots cursor pagination
    r_snaps = client.get("/v1/corpus/snapshots?limit=1")
    assert r_snaps.status_code == 200
    assert len(r_snaps.json()["items"]) == 1

    # /v1/eval/comparison -> 202 when running, 200 when completed
    rt.eval_status_override = "running"
    assert client.get("/v1/eval/comparison").status_code == 202
    rt.eval_status_override = None

    run_paired_evaluation(
        engine=engine,
        query_set=demo_pipeline_bundle["queryset"],
        index_result=demo_pipeline_bundle["index_result"],
        store=store,
        n_resamples=200,
        seed=2026,
    )
    r_eval = client.get("/v1/eval/comparison")
    assert r_eval.status_code == 200
    assert r_eval.json()["query_set_summary"]["total_queries"] == 240


def test_portal_snapshot_strict_whitelist_and_privacy_rejection(tmp_path: Path, demo_pipeline_bundle):
    gov = demo_pipeline_bundle["gov"]
    idx_res = demo_pipeline_bundle["index_result"]
    eval_report = run_paired_evaluation(
        engine=demo_pipeline_bundle["engine"],
        query_set=demo_pipeline_bundle["queryset"],
        index_result=idx_res,
        store=demo_pipeline_bundle["store"],
        n_resamples=200,
        seed=2026,
    )

    clean = build_portal_snapshot(
        mode="demo",
        release_id=gov.snapshot_id,
        manifest_curated=gov.manifest_curated,
        index_summary=idx_res.index_summary,
        eval_report=eval_report,
        benchmark_report=None,
    )
    assert set(clean.keys()) == PORTAL_TOP_LEVEL_KEYS
    out_file = export_portal_snapshot(clean, tmp_path / "portal_snapshot.json")
    assert out_file.exists()

    # Reject extra top-level key
    bad_extra = copy.deepcopy(clean)
    bad_extra["extra_secret"] = 123
    with pytest.raises(ValueError):
        validate_portal_snapshot(bad_extra)

    # Reject forbidden nested keys (raw text, query_text, entity ID, connection_string)
    for bad_key in ("abstract", "query_text", "canonical_doc_id", "chunk_text", "database_url", "email"):
        bad = copy.deepcopy(clean)
        bad["stages"][bad_key] = "leaked"
        with pytest.raises(ValueError):
            validate_portal_snapshot(bad)

    # Reject forbidden string values (Windows path, Postgres DSN, email, URL, entity ID)
    for bad_val in (
        r"D:\Users\secret\data\raw\arxiv.csv",
        "/home/dev/secret.txt",
        "postgresql://user:pass@localhost:5432/db",
        "contact alice@example.com",
        "https://private.internal/doc",
        "demo_ent_00001",
    ):
        bad = copy.deepcopy(clean)
        bad["index"]["note"] = bad_val
        with pytest.raises(ValueError):
            validate_portal_snapshot(bad)


def test_six_combination_benchmark_zero_errors(demo_pipeline_bundle):
    rt = AppRuntime(
        store=demo_pipeline_bundle["store"],
        engine=demo_pipeline_bundle["engine"],
        capabilities=demo_pipeline_bundle["store"].capabilities,
        release_id=demo_pipeline_bundle["gov"].snapshot_id,
    )
    app = create_app(runtime=rt)
    queries = [q.query_text for q in demo_pipeline_bundle["queryset"].queries[:20]]

    bench = run_benchmark(
        queries=queries,
        app=app,
        warmup_requests=3,
        measured_requests=12,
        concurrency=4,
        top_k=10,
        seed=2026,
        adapter="local_warehouse",
        mode_label="demo",
    )
    assert bench["zero_failures"] is True
    assert len(bench["results"]) == 6
    combos = {(r["corpus_version"], r["mode"]) for r in bench["results"]}
    assert combos == {
        ("raw", "dense"),
        ("raw", "bm25"),
        ("raw", "hybrid"),
        ("curated", "dense"),
        ("curated", "bm25"),
        ("curated", "hybrid"),
    }
    for r in bench["results"]:
        assert r["error_rate"] == 0.0
        assert r["version_mismatch_count"] == 0
        assert r["p50_ms"] is not None and r["p95_ms"] is not None and r["p99_ms"] is not None
        assert r["rps"] > 0.0
