"""Shared pytest fixtures for fast deterministic testing."""

from __future__ import annotations

import pytest

from corpus.eval.query_set import build_frozen_query_set
from corpus.governance.pipeline import run_governance_pipeline
from corpus.index.builder import build_and_publish_indexes, fit_frozen_embedder
from corpus.index.store import LocalWarehouseStore
from corpus.ingest.demo_generator import generate_demo_corpus
from corpus.retrieval.engine import RetrievalEngine


@pytest.fixture(scope="session")
def demo_ingest():
    return generate_demo_corpus(seed=2026)


@pytest.fixture(scope="session")
def demo_queryset(demo_ingest):
    return build_frozen_query_set(demo_ingest.records, mode="demo", seed=2026)


@pytest.fixture(scope="session")
def demo_pipeline_bundle(tmp_path_factory: pytest.TempPathFactory, demo_ingest, demo_queryset):
    root = tmp_path_factory.mktemp("demo_bundle")
    wh = root / "warehouse"
    gov = run_governance_pipeline(
        ingest_result=demo_ingest,
        warehouse_dir=wh,
        project_root=root,
        seed=2026,
        persist_warehouse=True,
        run_exhaustive_audit=False,
    )
    embedder, _ = fit_frozen_embedder(
        gov=gov,
        excluded_canonical_ids=demo_queryset.target_canonical_ids,
        warehouse_dir=wh,
        seed=2026,
    )
    store = LocalWarehouseStore(warehouse_dir=wh)
    idx_res = build_and_publish_indexes(
        gov=gov,
        embedder=embedder,
        store=store,
        warehouse_dir=wh,
        persist_view_files=True,
    )
    engine = RetrievalEngine(
        embedder=embedder,
        raw_view=idx_res.raw_view,
        curated_view=idx_res.curated_view,
    )
    return {
        "root": root,
        "warehouse": wh,
        "ingest": demo_ingest,
        "queryset": demo_queryset,
        "gov": gov,
        "embedder": embedder,
        "store": store,
        "index_result": idx_res,
        "engine": engine,
    }
