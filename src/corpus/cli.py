"""CLI entrypoint (`rag-corpus`) for migration, end-to-end governance/eval, rollback, benchmark, and API serving."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from corpus.api.app import AppRuntime, create_app, load_runtime_from_warehouse
from corpus.api.portal_export import build_portal_snapshot, export_portal_snapshot
from corpus.config import BOOTSTRAP_RESAMPLES, DEFAULT_SEED, EVAL_CATEGORIES, Settings
from corpus.eval.benchmark import run_benchmark
from corpus.eval.query_set import build_frozen_query_set
from corpus.eval.runner import run_paired_evaluation
from corpus.governance.pipeline import run_governance_pipeline
from corpus.index.builder import build_and_publish_indexes, fit_frozen_embedder
from corpus.index.store import create_store
from corpus.ingest.demo_generator import generate_demo_corpus
from corpus.ingest.loader import load_arxiv_raw_csvs
from corpus.retrieval.engine import RetrievalEngine


def _write_eval_csv(eval_report: dict[str, Any], csv_path: Path) -> None:
    """Export concise sanitized metric comparison table to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    primary = eval_report["primary_experiment"]
    rows: list[dict[str, Any]] = []
    metric_keys = (
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "dup_at_5",
        "latency_p50_ms",
        "latency_p95_ms",
    )
    for scope, block in [("overall_hybrid", primary["overall"])] + [
        (f"category_{cat}", primary["by_category"][cat]) for cat in EVAL_CATEGORIES
    ]:
        for mk in metric_keys:
            m = block.get(mk, {})
            rows.append(
                {
                    "scope": scope,
                    "metric": mk,
                    "a_raw": m.get("a_raw"),
                    "b_curated": m.get("b_curated"),
                    "delta_b_minus_a": m.get("delta_b_minus_a"),
                }
            )
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scope", "metric", "a_raw", "b_curated", "delta_b_minus_a"])
        writer.writeheader()
        writer.writerows(rows)


def _cmd_migrate(args: argparse.Namespace) -> int:
    settings = Settings()
    store = create_store(
        warehouse_dir=settings.warehouse_dir,
        database_url=settings.database_url,
        sql_dir=settings.sql_dir,
    )
    print(json.dumps(store.capabilities.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _log_step(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts} UTC] [rag-corpus] {msg}", file=sys.stderr, flush=True)


def _cmd_run_all(args: argparse.Namespace) -> int:
    t_total = time.perf_counter()
    settings = Settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)

    mode = "demo" if args.demo else "full"
    seed = args.seed
    _log_step(f"Starting run-all (mode={mode}, seed={seed})")

    # 1. Ingest (read-only raw CSVs or deterministic PCG64 demo generator)
    t0 = time.perf_counter()
    if mode == "demo":
        ingest_res = generate_demo_corpus(seed=seed)
    else:
        ingest_res = load_arxiv_raw_csvs(
            data_raw_dir=settings.data_raw_dir,
            project_root=settings.project_root,
            sample_docs=args.sample_docs,
            seed=seed,
        )
    ingest_sec = round(time.perf_counter() - t0, 4)
    _log_step(f"Step 1/8 ingest done ({ingest_res.total_loaded_rows:,} rows) in {ingest_sec:.2f}s")

    # 2. Build frozen 240-query evaluation set BEFORE model fitting & governance inspection
    t0 = time.perf_counter()
    query_set = build_frozen_query_set(ingest_res.records, mode=mode, seed=seed)
    queryset_sec = round(time.perf_counter() - t0, 4)
    _log_step(f"Step 2/8 frozen queryset done ({len(query_set.queries)} queries) in {queryset_sec:.2f}s")

    # 3. Four-stage deterministic governance + immutable Parquet warehouse
    gov = run_governance_pipeline(
        ingest_result=ingest_res,
        warehouse_dir=settings.warehouse_dir,
        project_root=settings.project_root,
        sample_docs=args.sample_docs if mode == "full" else None,
        seed=seed,
        persist_warehouse=True,
        run_exhaustive_audit=True,
    )
    _log_step(
        f"Step 3/8 governance done (raw_chunks={len(gov.raw_chunks):,}, curated_chunks={len(gov.curated_chunks):,}) "
        f"in {gov.timings_sec.get('governance_total', 0.0):.2f}s"
    )

    # 4. Fit frozen local TF-IDF+SVD(128) model excluding all 240 evaluation entities
    t0 = time.perf_counter()
    embedder, model_sha = fit_frozen_embedder(
        gov=gov,
        excluded_canonical_ids=query_set.target_canonical_ids,
        warehouse_dir=settings.warehouse_dir,
        seed=seed,
    )
    model_fit_sec = round(time.perf_counter() - t0, 4)
    _log_step(f"Step 4/8 embedder fit done (model_id={embedder.model_id}) in {model_fit_sec:.2f}s")

    # 5. Connect store (PostgreSQL 18 dual adapter or local warehouse) & build A/B indexes
    store = create_store(
        warehouse_dir=settings.warehouse_dir,
        database_url=settings.database_url,
        sql_dir=settings.sql_dir,
    )
    _log_step(f"Step 5/8 indexing & publishing to adapter={store.capabilities.adapter}...")
    idx_res = build_and_publish_indexes(
        gov=gov,
        embedder=embedder,
        store=store,
        warehouse_dir=settings.warehouse_dir,
        persist_view_files=True,
    )
    _log_step(f"Step 5/8 index+publish done in {idx_res.timings_sec.get('index_total', 0.0):.2f}s ({idx_res.timings_sec})")

    # 6. Verify incremental idempotency on same-batch re-run (optional check when requested)
    if args.verify_idempotency:
        t_idem = time.perf_counter()
        rerun_idx = build_and_publish_indexes(
            gov=gov,
            embedder=embedder,
            store=store,
            warehouse_dir=settings.warehouse_dir,
            persist_view_files=False,
        )
        inc = rerun_idx.incremental_summary
        if inc["added_rows"] != 0 or inc["rechunked_docs"] != 0 or inc["recomputed_embeddings"] != 0:
            raise RuntimeError(f"Idempotency violation on same-batch rerun: {inc}")
        idx_res.index_summary["idempotent_rerun_verified"] = inc
        _log_step(f"Step 6/8 idempotency verified (0 added/rechunked/recomputed) in {time.perf_counter() - t_idem:.2f}s")

    # 7. Save frozen queries (internal warehouse only — NEVER exported to portal_snapshot.json)
    qset_path = settings.warehouse_dir / gov.snapshot_id / "eval_queryset_private.json"
    qset_path.write_text(
        json.dumps([q.to_dict() for q in query_set.queries], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 8. Paired 240-query statistical evaluation (hybrid primary + dense/bm25 diagnostics)
    t_eval = time.perf_counter()
    engine = RetrievalEngine(
        embedder=embedder,
        raw_view=idx_res.raw_view,
        curated_view=idx_res.curated_view,
    )
    eval_report = run_paired_evaluation(
        engine=engine,
        query_set=query_set,
        index_result=idx_res,
        store=store,
        n_resamples=args.bootstrap,
        seed=seed,
    )
    _log_step(f"Step 7/8 paired evaluation done in {time.perf_counter() - t_eval:.2f}s")

    # 9. Export sanitized artifacts & portal_snapshot.json
    # Preserve existing benchmark block only if matching release_id, else null
    portal_path = settings.artifacts_dir / "portal_snapshot.json"
    existing_bench = None
    if portal_path.exists():
        try:
            prev_portal = json.loads(portal_path.read_text(encoding="utf-8"))
            if prev_portal.get("release_id") == gov.snapshot_id:
                existing_bench = prev_portal.get("benchmark")
        except Exception:
            existing_bench = None

    portal_payload = build_portal_snapshot(
        mode=mode,
        release_id=gov.snapshot_id,
        manifest_curated=gov.manifest_curated,
        index_summary=idx_res.index_summary,
        eval_report=eval_report,
        benchmark_report=existing_bench,
    )
    export_portal_snapshot(portal_payload, portal_path)

    (settings.artifacts_dir / "evaluation_report.json").write_text(
        json.dumps(eval_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (settings.artifacts_dir / "governance_summary.json").write_text(
        json.dumps(
            {
                "snapshot_id": gov.snapshot_id,
                "mode": mode,
                "model_id": embedder.model_id,
                "model_file_sha256": model_sha,
                "stages": portal_payload["stages"],
                "index": portal_payload["index"],
                "timings_sec": {
                    "ingest": ingest_sec,
                    "queryset_build": queryset_sec,
                    **gov.timings_sec,
                    "model_fit": model_fit_sec,
                    **idx_res.timings_sec,
                    "total_pipeline_sec": round(time.perf_counter() - t_total, 4),
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _write_eval_csv(eval_report, settings.artifacts_dir / "eval_summary.csv")

    prim = eval_report["primary_experiment"]
    stats = prim["statistics"]
    summary = {
        "mode": mode,
        "snapshot_id": gov.snapshot_id,
        "adapter": store.capabilities.adapter,
        "degraded_reason": store.capabilities.degraded_reason,
        "raw_docs": gov.manifest_raw["doc_count"],
        "curated_docs": gov.manifest_curated["doc_count"],
        "raw_chunks": len(gov.raw_chunks),
        "curated_chunks": len(gov.curated_chunks),
        "doc_compression_ratio": gov.manifest_curated["document_compression_ratio"],
        "index_volume_compression_ratio": idx_res.index_summary["index_volume_compression_ratio"],
        "primary_hybrid_recall_at_5": prim["overall"]["recall_at_5"],
        "primary_hybrid_mrr_at_10": prim["overall"]["mrr_at_10"],
        "primary_hybrid_dup_at_5": prim["overall"]["dup_at_5"],
        "primary_verdict": stats["verdict"],
        "primary_holm_p": stats["primary_summary"]["holm_p"],
        "total_sec": round(time.perf_counter() - t_total, 4),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    settings = Settings()
    rt = load_runtime_from_warehouse(settings)
    if rt.engine is None or rt.release_id is None:
        print("Error: No active snapshot loaded. Run 'rag-corpus run-all --demo' (or --full) first.", file=sys.stderr)
        return 1

    qset_path = settings.warehouse_dir / rt.release_id / "eval_queryset_private.json"
    if not qset_path.exists():
        print(f"Error: Missing private query set for active snapshot '{rt.release_id}'.", file=sys.stderr)
        return 1
    q_items = json.loads(qset_path.read_text(encoding="utf-8"))
    queries = [item["query_text"] for item in q_items]

    app = create_app(runtime=rt, settings=settings) if not args.base_url else None
    bench = run_benchmark(
        queries=queries,
        app=app,
        base_url=args.base_url,
        warmup_requests=args.warmup,
        measured_requests=args.requests,
        concurrency=args.concurrency,
        top_k=args.top_k,
        seed=args.seed,
        adapter=rt.capabilities.adapter,
        mode_label=args.mode,
    )

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (settings.artifacts_dir / "benchmark_report.json").write_text(
        json.dumps(bench, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Atomically update portal_snapshot.json with benchmark results if present
    portal_path = settings.artifacts_dir / "portal_snapshot.json"
    if portal_path.exists():
        portal = json.loads(portal_path.read_text(encoding="utf-8"))
        portal["benchmark"] = bench
        export_portal_snapshot(portal, portal_path)

    print(json.dumps(bench, indent=2, ensure_ascii=False))
    return 0 if bench["zero_failures"] else 2


def _cmd_rollback(args: argparse.Namespace) -> int:
    settings = Settings()
    store = create_store(
        warehouse_dir=settings.warehouse_dir,
        database_url=settings.database_url,
        sql_dir=settings.sql_dir,
    )
    snap = store.rollback_snapshot(args.to)
    print(json.dumps({"rolled_back_to": snap["snapshot_id"], "status": snap["status"]}, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = Settings()
    rt: AppRuntime = load_runtime_from_warehouse(settings)
    app = create_app(runtime=rt, settings=settings)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-corpus",
        description="Multi-source LLM/RAG corpus governance, incremental indexing, and statistical retrieval evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mig = sub.add_parser("migrate", help="Probe PostgreSQL 18 extensions and run SQL migrations.")
    p_mig.set_defaults(func=_cmd_migrate)

    p_all = sub.add_parser("run-all", help="Run full ingest -> govern -> index -> 240-query paired evaluation -> portal export.")
    grp = p_all.add_mutually_exclusive_group(required=True)
    grp.add_argument("--demo", action="store_true", help="Run deterministic 4,000-doc PCG64(seed=2026) demo mode.")
    grp.add_argument("--full", action="store_true", help="Run read-only real ArXiv CSVs in data/raw/.")
    p_all.add_argument("--sample-docs", type=int, default=None, help="Optional proportional sample size for --full (e.g., 50000).")
    p_all.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES, help="Number of stratified bootstrap resamples (default 10000).")
    p_all.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic random seed (default 2026).")
    p_all.add_argument("--verify-idempotency", action="store_true", help="Re-run indexing on same batch to verify 0 added/rechunked/recomputed.")
    p_all.set_defaults(func=_cmd_run_all)

    p_bench = sub.add_parser("benchmark", help="Run 2x3 (6 combinations) 10-concurrency retrieval benchmark.")
    p_bench.add_argument("--mode", choices=["demo", "full"], default="demo")
    p_bench.add_argument("--warmup", type=int, default=100)
    p_bench.add_argument("--requests", type=int, default=100)
    p_bench.add_argument("--concurrency", type=int, default=10)
    p_bench.add_argument("--top-k", type=int, default=10)
    p_bench.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_bench.add_argument("--base-url", type=str, default=None, help="Optional live FastAPI server URL.")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_rb = sub.add_parser("rollback", help="Atomically roll back active release pointer to a prior snapshot.")
    p_rb.add_argument("--to", required=True, help="Target snapshot_id to roll back to.")
    p_rb.set_defaults(func=_cmd_rollback)

    p_srv = sub.add_parser("serve", help="Serve FastAPI retrieval & evaluation API.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
