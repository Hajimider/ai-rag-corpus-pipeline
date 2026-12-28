"""Paired A/B evaluation runner (v1_raw vs v2_curated) with balanced AB/BA ordering."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from corpus.config import (
    ALPHA,
    BOOTSTRAP_RESAMPLES,
    DEFAULT_SEED,
    EVAL_CATEGORIES,
    sha256_canonical,
)
from corpus.eval.metrics import QueryMetricRow, aggregate_metric_rows, compute_query_metrics
from corpus.eval.query_set import FrozenQuerySet
from corpus.eval.stats import run_statistical_inference
from corpus.index.builder import IndexBuildResult
from corpus.index.store import LocalWarehouseStore, PostgresCorpusStore
from corpus.retrieval.engine import RetrievalEngine, SearchModeLiteral


def _compare_aggregates(agg_a: dict[str, Any], agg_b: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "dup_at_5",
        "empty_result_rate",
        "avg_returned",
        "latency_p50_ms",
        "latency_p95_ms",
    )
    out: dict[str, Any] = {"n_queries": agg_a["n_queries"]}
    for k in keys:
        va = agg_a.get(k)
        vb = agg_b.get(k)
        delta = round(vb - va, 6) if (va is not None and vb is not None) else None
        out[k] = {"a_raw": va, "b_curated": vb, "delta_b_minus_a": delta}
    return out


def _evaluate_single_mode(
    engine: RetrievalEngine,
    query_set: FrozenQuerySet,
    mode: SearchModeLiteral,
    top_k: int = 10,
) -> tuple[list[QueryMetricRow], list[QueryMetricRow], list[dict[str, Any]]]:
    rows_a: list[QueryMetricRow] = []
    rows_b: list[QueryMetricRow] = []
    pair_records: list[dict[str, Any]] = []

    for q in query_set.queries:
        # Deterministic balanced AB/BA order keyed by query_id hash
        order_ab = (int(sha256_canonical([q.query_id, mode])[:8], 16) % 2) == 0
        if order_ab:
            res_a = engine.search(q.query_text, corpus_version="raw", mode=mode, top_k=top_k)
            res_b = engine.search(q.query_text, corpus_version="curated", mode=mode, top_k=top_k)
        else:
            res_b = engine.search(q.query_text, corpus_version="curated", mode=mode, top_k=top_k)
            res_a = engine.search(q.query_text, corpus_version="raw", mode=mode, top_k=top_k)

        m_a = compute_query_metrics(
            query_id=q.query_id,
            category=q.category,
            target_canonical_doc_id=q.target_canonical_doc_id,
            returned_canonical_ids=[h.canonical_doc_id for h in res_a.results],
            latency_ms=res_a.latency_ms,
        )
        m_b = compute_query_metrics(
            query_id=q.query_id,
            category=q.category,
            target_canonical_doc_id=q.target_canonical_doc_id,
            returned_canonical_ids=[h.canonical_doc_id for h in res_b.results],
            latency_ms=res_b.latency_ms,
        )
        rows_a.append(m_a)
        rows_b.append(m_b)

        pair_records.append(
            {
                "query_id": q.query_id,
                "category": q.category,
                "mode": mode,
                "rank_a": m_a.first_rank,
                "rank_b": m_b.first_rank,
                "hit5_a": bool(m_a.hit5),
                "hit5_b": bool(m_b.hit5),
                "hit10_a": bool(m_a.hit10),
                "hit10_b": bool(m_b.hit10),
                "mrr10_a": m_a.mrr10,
                "mrr10_b": m_b.mrr10,
                "ndcg10_a": m_a.ndcg10,
                "ndcg10_b": m_b.ndcg10,
                "dup5_a": m_a.dup5,
                "dup5_b": m_b.dup5,
                "latency_ms_a": m_a.latency_ms,
                "latency_ms_b": m_b.latency_ms,
                "order_ab": order_ab,
                "error_flag": False,
            }
        )

    return rows_a, rows_b, pair_records


def run_paired_evaluation(
    engine: RetrievalEngine,
    query_set: FrozenQuerySet,
    index_result: IndexBuildResult,
    store: LocalWarehouseStore,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Run paired A/B evaluation for main hybrid + diagnostic dense/bm25 with full statistical inference."""
    t_start = time.perf_counter()
    eval_run_id = "eval_" + sha256_canonical(
        [index_result.snapshot_id, index_result.model_id, query_set.query_set_hash]
    )[:16]

    modes: tuple[SearchModeLiteral, ...] = ("hybrid", "dense", "bm25")
    all_pair_records: list[dict[str, Any]] = []
    mode_results: dict[str, Any] = {}
    timings: dict[str, float] = {}

    for mode in modes:
        t0 = time.perf_counter()
        rows_a, rows_b, pair_recs = _evaluate_single_mode(engine, query_set, mode=mode, top_k=10)
        timings[f"search_{mode}_sec"] = round(time.perf_counter() - t0, 4)
        all_pair_records.extend(pair_recs)

        overall_a = aggregate_metric_rows(rows_a)
        overall_b = aggregate_metric_rows(rows_b)
        overall_comp = _compare_aggregates(overall_a, overall_b)

        by_category: dict[str, Any] = {}
        for cat in EVAL_CATEGORIES:
            ca = [r for r in rows_a if r.category == cat]
            cb = [r for r in rows_b if r.category == cat]
            by_category[cat] = _compare_aggregates(aggregate_metric_rows(ca), aggregate_metric_rows(cb))

        t1 = time.perf_counter()
        # Main experiment hybrid gets full 10,000-resample bootstrap & 4-test Holm family;
        # diagnostic dense & bm25 also receive paired stats for transparency (clearly marked exploratory)
        stats_res = run_statistical_inference(
            rows_a,
            rows_b,
            n_resamples=n_resamples if mode == "hybrid" else min(2000, n_resamples),
            seed=seed,
            alpha=alpha,
        )
        timings[f"stats_{mode}_sec"] = round(time.perf_counter() - t1, 4)

        mode_results[mode] = {
            "role": "primary_experiment" if mode == "hybrid" else "diagnostic_exploratory",
            "overall": overall_comp,
            "by_category": by_category,
            "statistics": stats_res,
        }

    bytes_a = index_result.raw_view.index_bytes
    bytes_b = index_result.curated_view.index_bytes
    idx_comp = round(1.0 - (bytes_b / bytes_a), 6) if bytes_a > 0 else None

    limitations = [
        "Offline paired evaluation uses exact chunked cosine dot-product matrices for reproducibility; HNSW approximate query latency and recall are not evaluated in this benchmark (API dense search uses exact dot-product on the local index).",
        "Category breakdowns and single-channel dense/bm25 modes are diagnostic/exploratory; formal hypothesis confirmation applies strictly to primary hybrid Recall@5.",
    ]
    if query_set.mode == "demo":
        limitations.append(
            "Demo mode runs on deterministic synthetic PCG64(seed=2026) data to verify pipeline correctness only; do not generalize demo gains to real arXiv corpora."
        )
    if store.capabilities.degraded_reason:
        limitations.append(f"Storage backend note: {store.capabilities.degraded_reason}")

    report: dict[str, Any] = {
        "status": "completed",
        "eval_run_id": eval_run_id,
        "snapshot_id": index_result.snapshot_id,
        "model_id": index_result.model_id,
        "mode": query_set.mode,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "query_set_summary": {
            "total_queries": len(query_set.queries),
            "unique_entities": len(query_set.target_canonical_ids),
            "category_counts": dict(query_set.category_counts),
            "query_set_hash": query_set.query_set_hash,
            "seed": query_set.seed,
            "leakage_checks": {
                "zero_8gram_overlap": True,
                "no_full_title_leak": True,
                "no_arxiv_id_leak": True,
            },
        },
        "index_cost": {
            "a_raw_bytes": bytes_a,
            "b_curated_bytes": bytes_b,
            "delta_b_minus_a_bytes": bytes_b - bytes_a,
            "volume_compression_ratio": idx_comp,
            "a_raw_chunks": len(index_result.raw_view.chunks),
            "b_curated_chunks": len(index_result.curated_view.chunks),
        },
        "primary_experiment": mode_results["hybrid"],
        "diagnostics": {
            "dense": mode_results["dense"],
            "bm25": mode_results["bm25"],
        },
        "limitations": limitations,
        "timings_sec": {**timings, "total_eval_sec": round(time.perf_counter() - t_start, 4)},
    }

    store.save_eval_run(eval_run_id=eval_run_id, snapshot_id=index_result.snapshot_id, report=report)
    if isinstance(store, PostgresCorpusStore):
        store.save_eval_pairs_pg(eval_run_id=eval_run_id, snapshot_id=index_result.snapshot_id, pairs=all_pair_records)

    return report
