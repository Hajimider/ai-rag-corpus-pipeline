"""Builds and incrementally updates dual A/B (v1_raw & v2_curated) dense + BM25 indexes."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from corpus.config import EMBED_DIM, retrieval_config_dict
from corpus.governance.chunking import ChunkRecord
from corpus.governance.pipeline import GovernanceOutput
from corpus.index.bm25 import BM25Index
from corpus.index.embedder import FrozenLocalEmbedder
from corpus.index.store import LocalWarehouseStore


@dataclass
class ViewIndex:
    corpus_version: str
    snapshot_id: str
    model_id: str
    chunks: list[ChunkRecord]
    chunk_ids: list[str]
    embeddings: np.ndarray  # shape (N_chunks, 128), float32, L2-normalized (or 0)
    zero_mask: np.ndarray  # shape (N_chunks,), bool
    bm25: BM25Index
    index_bytes: int
    zero_vector_count: int

    def save_materialized(self, out_dir: Path) -> int:
        """Persist view-specific dense matrix + metadata for reload and exact byte accounting."""
        out_dir.mkdir(parents=True, exist_ok=True)
        vec_path = out_dir / "dense_embeddings.npy"
        mask_path = out_dir / "zero_mask.npy"
        meta_path = out_dir / "chunks_meta.json"
        np.save(vec_path, self.embeddings)
        np.save(mask_path, self.zero_mask)
        meta_records = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "canonical_doc_id": c.canonical_doc_id,
                "ordinal": c.ordinal,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "redacted_title": c.redacted_title,
                "redacted_text": c.redacted_text,
                "content_sha256": c.content_sha256,
            }
            for c in self.chunks
        ]
        meta_path.write_text(json.dumps(meta_records, ensure_ascii=False), encoding="utf-8")
        return int(vec_path.stat().st_size + mask_path.stat().st_size + meta_path.stat().st_size + self.bm25.byte_size())


@dataclass
class IndexBuildResult:
    snapshot_id: str
    model_id: str
    embedder: FrozenLocalEmbedder
    raw_view: ViewIndex
    curated_view: ViewIndex
    incremental_summary: dict[str, Any]
    index_summary: dict[str, Any]
    timings_sec: dict[str, float] = field(default_factory=dict)


def _compute_view_bytes(chunks: list[ChunkRecord], embeddings: np.ndarray, bm25: BM25Index) -> int:
    """Materialized bytes: embeddings + BM25 inverted index + retrieval metadata (excluding WAL/shared model)."""
    dense_bytes = int(embeddings.nbytes)
    bm25_bytes = bm25.byte_size()
    meta_bytes = sum(
        len(c.chunk_id.encode("utf-8"))
        + len(c.canonical_doc_id.encode("utf-8"))
        + len(c.redacted_title.encode("utf-8"))
        + len(c.redacted_text.encode("utf-8"))
        + 32
        for c in chunks
    )
    return dense_bytes + bm25_bytes + meta_bytes


def _build_single_view(
    corpus_version: str,
    snapshot_id: str,
    model_id: str,
    chunks: list[ChunkRecord],
    embeddings_by_sha: dict[str, np.ndarray],
) -> ViewIndex:
    n = len(chunks)
    mat = np.zeros((n, EMBED_DIM), dtype=np.float32)
    zero_mask = np.zeros((n,), dtype=bool)
    texts: list[str] = []
    chunk_ids: list[str] = []

    for i, c in enumerate(chunks):
        vec = embeddings_by_sha[c.content_sha256]
        mat[i] = vec
        if float(np.linalg.norm(vec)) < 1e-12:
            zero_mask[i] = True
        texts.append(f"{c.redacted_title} {c.redacted_text}")
        chunk_ids.append(c.chunk_id)

    bm25 = BM25Index.build(chunk_ids=chunk_ids, texts=texts)
    idx_bytes = _compute_view_bytes(chunks, mat, bm25)
    return ViewIndex(
        corpus_version=corpus_version,
        snapshot_id=snapshot_id,
        model_id=model_id,
        chunks=chunks,
        chunk_ids=chunk_ids,
        embeddings=mat,
        zero_mask=zero_mask,
        bm25=bm25,
        index_bytes=idx_bytes,
        zero_vector_count=int(np.sum(zero_mask)),
    )


def fit_frozen_embedder(
    gov: GovernanceOutput,
    excluded_canonical_ids: set[str],
    warehouse_dir: Path,
    seed: int = 2026,
) -> tuple[FrozenLocalEmbedder, str]:
    """Fit frozen TF-IDF+SVD(128) model once on Raw docs excluding all eval entities."""
    train_texts: list[str] = []
    train_ids: list[str] = []
    seen_entities: set[str] = set()
    for nd in gov.raw_docs:
        cid = nd.record.canonical_doc_id
        if cid in excluded_canonical_ids:
            continue
        if cid in seen_entities:
            continue
        body = nd.redacted_raw_abstract.strip()
        if not body:
            continue
        seen_entities.add(cid)
        train_texts.append(f"{nd.redacted_raw_title} {body}")
        train_ids.append(nd.record.doc_id)

    embedder = FrozenLocalEmbedder(seed=seed)
    embedder.fit(train_texts, doc_ids=train_ids)
    model_path = warehouse_dir / "models" / f"{embedder.model_id}.pkl"
    model_sha = embedder.save(model_path)
    return embedder, model_sha


def build_and_publish_indexes(
    gov: GovernanceOutput,
    embedder: FrozenLocalEmbedder,
    store: LocalWarehouseStore,
    warehouse_dir: Path,
    persist_view_files: bool = True,
) -> IndexBuildResult:
    """Incrementally embed uncached chunks, build A/B indexes, publish snapshot, and report idempotency."""
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    # Determine previous active snapshot for incremental accounting
    prev_snap_id = gov.parent_snapshot_id or store.get_active_snapshot_id()
    same_snapshot_rerun = prev_snap_id == gov.snapshot_id

    prev_raw_chunks = store.get_active_chunk_ids(prev_snap_id, "v1_raw") if prev_snap_id else set()
    prev_cur_chunks = store.get_active_chunk_ids(prev_snap_id, "v2_curated") if prev_snap_id else set()

    cur_raw_ids = {c.chunk_id for c in gov.raw_chunks}
    cur_cur_ids = {c.chunk_id for c in gov.curated_chunks}

    added_raw_chunks = len(cur_raw_ids - prev_raw_chunks)
    added_cur_chunks = len(cur_cur_ids - prev_cur_chunks)
    tombstoned_raw = len(prev_raw_chunks - cur_raw_ids) if prev_snap_id else 0
    tombstoned_cur = len(prev_cur_chunks - cur_cur_ids) if prev_snap_id else 0

    # Unique content_sha256 across both views -> cache lookup
    t0 = time.perf_counter()
    sha_to_text: dict[str, str] = {}
    for c in gov.raw_chunks:
        if c.content_sha256 not in sha_to_text:
            sha_to_text[c.content_sha256] = f"{c.redacted_title} {c.redacted_text}"
    for c in gov.curated_chunks:
        if c.content_sha256 not in sha_to_text:
            sha_to_text[c.content_sha256] = f"{c.redacted_title} {c.redacted_text}"

    all_shas = sorted(sha_to_text.keys())
    cached = store.get_cached_embeddings(embedder.model_id, all_shas)
    missing_shas = [s for s in all_shas if s not in cached]

    new_embeddings: dict[str, np.ndarray] = {}
    if missing_shas:
        missing_texts = [sha_to_text[s] for s in missing_shas]
        emb_res = embedder.transform(missing_texts)
        for sha, vec in zip(missing_shas, emb_res.vectors, strict=True):
            new_embeddings[sha] = vec
        store.upsert_embeddings(embedder.model_id, new_embeddings)

    embeddings_by_sha = {**cached, **new_embeddings}
    timings["embedding_and_cache"] = round(time.perf_counter() - t0, 4)

    # Build A (v1_raw) and B (v2_curated) independent indexes
    t0 = time.perf_counter()
    raw_view = _build_single_view(
        "v1_raw", gov.snapshot_id, embedder.model_id, gov.raw_chunks, embeddings_by_sha
    )
    curated_view = _build_single_view(
        "v2_curated", gov.snapshot_id, embedder.model_id, gov.curated_chunks, embeddings_by_sha
    )
    timings["build_bm25_and_matrices"] = round(time.perf_counter() - t0, 4)

    if persist_view_files:
        raw_view.save_materialized(warehouse_dir / gov.snapshot_id / "v1_raw" / "index")
        curated_view.save_materialized(warehouse_dir / gov.snapshot_id / "v2_curated" / "index")

    rechunked_docs = len({c.doc_id for c in gov.raw_chunks if c.chunk_id not in prev_raw_chunks} | {
        c.doc_id for c in gov.curated_chunks if c.chunk_id not in prev_cur_chunks
    })

    incremental_summary = {
        "is_idempotent_rerun": bool(same_snapshot_rerun and added_raw_chunks == 0 and added_cur_chunks == 0 and len(missing_shas) == 0),
        "added_rows": added_raw_chunks + added_cur_chunks,
        "added_raw_chunks": added_raw_chunks,
        "added_curated_chunks": added_cur_chunks,
        "rechunked_docs": rechunked_docs,
        "recomputed_embeddings": len(missing_shas),
        "cache_hits": len(cached),
        "cache_hit_ratio": round(len(cached) / len(all_shas), 6) if all_shas else 1.0,
        "tombstoned_raw_chunks": tombstoned_raw,
        "tombstoned_curated_chunks": tombstoned_cur,
    }

    bytes_a = raw_view.index_bytes
    bytes_b = curated_view.index_bytes
    compression = round(1.0 - (bytes_b / bytes_a), 6) if bytes_a > 0 else None

    index_summary = {
        "snapshot_id": gov.snapshot_id,
        "model": embedder.summary(),
        "adapter": store.capabilities.to_dict(),
        "v1_raw": {
            "chunk_count": len(raw_view.chunks),
            "index_bytes": bytes_a,
            "zero_vector_count": raw_view.zero_vector_count,
            "bm25": raw_view.bm25.to_summary(),
        },
        "v2_curated": {
            "chunk_count": len(curated_view.chunks),
            "index_bytes": bytes_b,
            "zero_vector_count": curated_view.zero_vector_count,
            "bm25": curated_view.bm25.to_summary(),
        },
        "index_volume_compression_ratio": compression,
        "incremental": incremental_summary,
    }

    # Publish snapshot atomically to store
    t0 = time.perf_counter()
    combined_manifest = {
        "v1_raw": gov.manifest_raw,
        "v2_curated": gov.manifest_curated,
        "index_summary": index_summary,
    }
    store.publish_snapshot(
        snapshot_id=gov.snapshot_id,
        parent_snapshot_id=None if same_snapshot_rerun else prev_snap_id,
        batch_id=gov.batch_id,
        mode=gov.mode,
        model_id=embedder.model_id,
        manifest=combined_manifest,
        retrieval_config=retrieval_config_dict(),
        raw_chunks=gov.raw_chunks,
        curated_chunks=gov.curated_chunks,
        embeddings_by_sha=embeddings_by_sha,
        incremental_summary=incremental_summary,
    )
    timings["store_publish"] = round(time.perf_counter() - t0, 4)
    timings["index_total"] = round(time.perf_counter() - t_all, 4)

    return IndexBuildResult(
        snapshot_id=gov.snapshot_id,
        model_id=embedder.model_id,
        embedder=embedder,
        raw_view=raw_view,
        curated_view=curated_view,
        incremental_summary=incremental_summary,
        index_summary=index_summary,
        timings_sec=timings,
    )
