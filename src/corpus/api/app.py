"""FastAPI service exposing /healthz, /v1/retrieval/search, /v1/corpus/snapshots, and /v1/eval/comparison."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from corpus.api.schemas import (
    HealthResponseSchema,
    SearchHitSchema,
    SearchRequest,
    SearchResponseSchema,
    SnapshotItemSchema,
    SnapshotListResponseSchema,
)
from corpus.config import Settings
from corpus.governance.chunking import ChunkRecord
from corpus.index.bm25 import BM25Index
from corpus.index.builder import ViewIndex
from corpus.index.embedder import FrozenLocalEmbedder
from corpus.index.store import BackendCapabilities, LocalWarehouseStore, create_store
from corpus.retrieval.engine import RetrievalEngine

logger = logging.getLogger("corpus.api")


@dataclass
class AppRuntime:
    store: LocalWarehouseStore
    engine: RetrievalEngine | None
    capabilities: BackendCapabilities
    release_id: str | None
    eval_status_override: str | None = None  # Allows testing HTTP 202 'running' state cleanly


def _load_view_from_disk(
    warehouse_dir: Path,
    snapshot_id: str,
    corpus_version: str,
    model_id: str,
) -> ViewIndex:
    idx_dir = warehouse_dir / snapshot_id / corpus_version / "index"
    embeddings = np.load(idx_dir / "dense_embeddings.npy")
    zero_mask = np.load(idx_dir / "zero_mask.npy")
    meta_rows = json.loads((idx_dir / "chunks_meta.json").read_text(encoding="utf-8"))

    chunks: list[ChunkRecord] = []
    chunk_ids: list[str] = []
    texts: list[str] = []
    for row in meta_rows:
        c = ChunkRecord(
            chunk_id=row["chunk_id"],
            corpus_version=corpus_version,
            doc_id=row["doc_id"],
            canonical_doc_id=row["canonical_doc_id"],
            ordinal=int(row["ordinal"]),
            char_start=int(row["char_start"]),
            char_end=int(row["char_end"]),
            hard_cut=False,
            redacted_title=row["redacted_title"],
            redacted_text=row["redacted_text"],
            content_sha256=row["content_sha256"],
            token_estimate=0,
        )
        chunks.append(c)
        chunk_ids.append(c.chunk_id)
        texts.append(f"{c.redacted_title} {c.redacted_text}")

    bm25 = BM25Index.build(chunk_ids=chunk_ids, texts=texts)
    index_bytes = int(embeddings.nbytes + bm25.byte_size())
    return ViewIndex(
        corpus_version=corpus_version,
        snapshot_id=snapshot_id,
        model_id=model_id,
        chunks=chunks,
        chunk_ids=chunk_ids,
        embeddings=embeddings,
        zero_mask=zero_mask,
        bm25=bm25,
        index_bytes=index_bytes,
        zero_vector_count=int(np.sum(zero_mask)),
    )


def load_runtime_from_warehouse(settings: Settings) -> AppRuntime:
    """Reload active published snapshot, frozen model, and A/B indexes from warehouse/PostgreSQL."""
    store = create_store(
        warehouse_dir=settings.warehouse_dir,
        database_url=settings.database_url,
        sql_dir=settings.sql_dir,
    )
    active_id = store.get_active_snapshot_id()
    if not active_id:
        return AppRuntime(
            store=store,
            engine=None,
            capabilities=store.capabilities,
            release_id=None,
        )

    snap = store.get_snapshot(active_id)
    if not snap:
        return AppRuntime(
            store=store,
            engine=None,
            capabilities=store.capabilities,
            release_id=None,
        )

    model_id = snap["model_id"]
    model_path = settings.warehouse_dir / "models" / f"{model_id}.pkl"
    if not model_path.exists():
        return AppRuntime(
            store=store,
            engine=None,
            capabilities=store.capabilities,
            release_id=None,
        )

    embedder = FrozenLocalEmbedder.load(model_path)
    raw_view = _load_view_from_disk(settings.warehouse_dir, active_id, "v1_raw", model_id)
    curated_view = _load_view_from_disk(settings.warehouse_dir, active_id, "v2_curated", model_id)
    engine = RetrievalEngine(embedder=embedder, raw_view=raw_view, curated_view=curated_view)
    return AppRuntime(
        store=store,
        engine=engine,
        capabilities=store.capabilities,
        release_id=active_id,
    )


def create_app(
    runtime: AppRuntime | None = None,
    settings: Settings | None = None,
    portal_dir: Path | None = None,
) -> FastAPI:
    """Construct the FastAPI application with safe request logging and optional portal mounting."""
    cfg = settings or Settings()
    rt = runtime if runtime is not None else load_runtime_from_warehouse(cfg)

    app = FastAPI(
        title="AI RAG Corpus Governance & Paired Retrieval Evaluation API",
        version="1.0.0",
    )
    app.state.runtime = rt

    @app.middleware("http")
    async def safe_audit_log_middleware(request: Request, call_next):
        req_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        # Contract: log ONLY request_id, version, mode, status, latency (NEVER query text or PII)
        corpus_ver = getattr(request.state, "corpus_version", "-")
        search_mode = getattr(request.state, "search_mode", "-")
        logger.info(
            "req_id=%s path=%s corpus_version=%s mode=%s status=%d latency_ms=%.2f",
            req_id,
            request.url.path,
            corpus_ver,
            search_mode,
            response.status_code,
            elapsed_ms,
        )
        response.headers["X-Request-ID"] = req_id
        return response

    @app.get("/healthz", response_model=HealthResponseSchema)
    def healthz() -> JSONResponse:
        cur_rt: AppRuntime = app.state.runtime
        ready = cur_rt.engine is not None and cur_rt.release_id is not None
        payload = HealthResponseSchema(
            status="ok" if ready else "unavailable",
            release_id=cur_rt.release_id,
            adapter=cur_rt.capabilities.adapter,
            model_id=cur_rt.engine.model_id if cur_rt.engine else None,
            index_ready=ready,
            pg_trgm_enabled=cur_rt.capabilities.has_pg_trgm,
            degraded_reason=cur_rt.capabilities.degraded_reason,
        )
        return JSONResponse(status_code=200 if ready else 503, content=payload.model_dump())

    @app.post("/v1/retrieval/search", response_model=SearchResponseSchema)
    def retrieval_search(req: SearchRequest, request: Request) -> SearchResponseSchema:
        request.state.corpus_version = req.corpus_version
        request.state.search_mode = req.mode
        cur_rt: AppRuntime = app.state.runtime
        if cur_rt.engine is None:
            raise HTTPException(status_code=503, detail="No active retrieval snapshot loaded.")

        res = cur_rt.engine.search(
            query=req.query,
            corpus_version=req.corpus_version,
            mode=req.mode,
            top_k=req.top_k,
        )
        return SearchResponseSchema(
            snapshot_id=res.snapshot_id,
            model_id=res.model_id,
            corpus_version=res.corpus_version,
            mode=res.requested_mode,
            actual_mode=res.actual_mode,
            latency_ms=res.latency_ms,
            results=[
                SearchHitSchema(
                    rank=h.rank,
                    chunk_id=h.chunk_id,
                    canonical_doc_id=h.canonical_doc_id,
                    title=h.title,
                    snippet=h.snippet,
                    score=h.score,
                )
                for h in res.results
            ],
        )

    @app.get("/v1/corpus/snapshots", response_model=SnapshotListResponseSchema)
    def list_snapshots(
        cursor: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> SnapshotListResponseSchema:
        cur_rt: AppRuntime = app.state.runtime
        raw_items, next_cursor = cur_rt.store.list_snapshots(cursor=cursor, limit=limit)
        items: list[SnapshotItemSchema] = []
        for s in raw_items:
            man = s.get("manifest", {})
            man_cur = man.get("v2_curated", {})
            idx_sum = man.get("index_summary", {})
            sources = man_cur.get("sources", [])
            src_counts = {src.get("source_name", "unknown"): src.get("sampled_rows", 0) for src in sources}
            st = man_cur.get("stages", {})
            stage_counts = {
                "stage1_out": st.get("stage1_normalize_pii", {}).get("output_docs"),
                "stage2_out": st.get("stage2_dedup_lsh", {}).get("output_docs"),
                "stage3_out": st.get("stage3_quality", {}).get("output_docs"),
                "raw_chunks": st.get("stage4_chunking", {}).get("raw_chunks"),
                "curated_chunks": st.get("stage4_chunking", {}).get("curated_chunks"),
            }
            items.append(
                SnapshotItemSchema(
                    snapshot_id=s["snapshot_id"],
                    parent_snapshot_id=s.get("parent_snapshot_id"),
                    mode=s.get("mode", "unknown"),
                    status=s.get("status", "unknown"),
                    adapter=s.get("adapter", cur_rt.capabilities.adapter),
                    rollback_status="rolled_back" if s.get("status") == "rolled_back" else "normal",
                    created_at=s.get("created_at", ""),
                    source_counts=src_counts,
                    stage_counts=stage_counts,
                    index_summary={
                        "v1_raw_bytes": idx_sum.get("v1_raw", {}).get("index_bytes"),
                        "v2_curated_bytes": idx_sum.get("v2_curated", {}).get("index_bytes"),
                        "volume_compression_ratio": idx_sum.get("index_volume_compression_ratio"),
                    },
                    incremental_summary=s.get("incremental_summary", {}),
                )
            )
        return SnapshotListResponseSchema(
            items=items,
            next_cursor=next_cursor,
            total_returned=len(items),
        )

    @app.get("/v1/eval/comparison")
    def get_eval_comparison(eval_run_id: str | None = Query(default=None)) -> JSONResponse:
        cur_rt: AppRuntime = app.state.runtime
        active_snap = cur_rt.release_id or cur_rt.store.get_active_snapshot_id()
        if not active_snap:
            raise HTTPException(status_code=404, detail="No active snapshot available for evaluation lookup.")

        if cur_rt.eval_status_override == "running":
            return JSONResponse(
                status_code=202,
                content={
                    "status": "running",
                    "snapshot_id": active_snap,
                    "detail": "Paired evaluation is currently in progress for this snapshot.",
                },
            )

        entry = cur_rt.store.get_eval_run(snapshot_id=active_snap, eval_run_id=eval_run_id)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"No evaluation report found for active snapshot '{active_snap}'.",
            )
        if entry.get("status") == "running":
            return JSONResponse(
                status_code=202,
                content={
                    "status": "running",
                    "eval_run_id": entry.get("eval_run_id"),
                    "snapshot_id": active_snap,
                },
            )
        return JSONResponse(status_code=200, content=entry["report"])

    # Mount static portal at / if portal/index.html exists
    p_dir = portal_dir if portal_dir is not None else (cfg.project_root / "portal")
    portal_index = p_dir / "index.html"
    if portal_index.exists():
        @app.get("/", include_in_schema=False)
        def serve_portal_index() -> FileResponse:
            return FileResponse(portal_index)

        app.mount("/portal", StaticFiles(directory=str(p_dir)), name="portal")

    return app
