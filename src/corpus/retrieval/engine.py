"""Deterministic retrieval engine supporting Dense, BM25, and RRF Hybrid across raw & curated views."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from corpus.config import CANDIDATE_DEPTH, RRF_K
from corpus.index.builder import ViewIndex
from corpus.index.embedder import FrozenLocalEmbedder

CorpusVersionLiteral = Literal["raw", "curated"]
SearchModeLiteral = Literal["dense", "bm25", "hybrid"]


@dataclass(slots=True)
class SearchHit:
    rank: int
    chunk_id: str
    canonical_doc_id: str
    title: str
    snippet: str
    score: float


@dataclass
class SearchResponse:
    snapshot_id: str
    model_id: str
    corpus_version: str
    requested_mode: str
    actual_mode: str
    latency_ms: float
    results: list[SearchHit]
    query_zero_vector: bool = False


def exact_dense_search(
    view: ViewIndex,
    query_vec: np.ndarray,
    query_is_zero: bool,
    top_k: int = CANDIDATE_DEPTH,
    block_size: int = 16384,
) -> list[tuple[int, float]]:
    """Chunked exact cosine similarity search skipping zero vectors, tie-breaking by chunk_id asc."""
    n = len(view.chunks)
    if query_is_zero or n == 0 or top_k <= 0:
        return []

    k = min(top_k, n)
    # Keep top candidates block-by-block to keep memory bounded
    cand_indices_parts: list[np.ndarray] = []
    cand_scores_parts: list[np.ndarray] = []

    q = np.asarray(query_vec, dtype=np.float32)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = view.embeddings[start:end]
        sims = block @ q  # float32 dot product (vectors are L2-normalized)
        # Mask zero vectors out with -inf
        zmask = view.zero_mask[start:end]
        if np.any(zmask):
            sims = np.where(zmask, -np.inf, sims)

        valid = np.flatnonzero(np.isfinite(sims))
        if len(valid) == 0:
            continue
        v_sims = sims[valid]
        local_k = min(k, len(valid))
        if len(valid) > local_k * 2:
            thresh = float(np.partition(v_sims, len(v_sims) - local_k)[len(v_sims) - local_k])
            keep = v_sims >= (thresh - 1e-7)
            kept_local = valid[keep]
            cand_indices_parts.append(kept_local + start)
            cand_scores_parts.append(sims[kept_local])
        else:
            cand_indices_parts.append(valid + start)
            cand_scores_parts.append(v_sims)

    if not cand_indices_parts:
        return []

    all_idx = np.concatenate(cand_indices_parts)
    all_sc = np.concatenate(cand_scores_parts)

    ranked = [(int(ci), float(sc), view.chunk_ids[int(ci)]) for ci, sc in zip(all_idx, all_sc, strict=True)]
    ranked.sort(key=lambda item: (-item[1], item[2]))
    return [(ci, sc) for ci, sc, _ in ranked[:k]]


def rrf_fuse(
    dense_hits: list[tuple[int, float]],
    bm25_hits: list[tuple[int, float]],
    chunk_ids: list[str],
    top_k: int,
    rrf_k: int = RRF_K,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: 1/(60 + rank) (1-indexed), tie-break by chunk_id ascending."""
    fused: dict[int, float] = {}
    for rank_idx, (ci, _) in enumerate(dense_hits, start=1):
        fused[ci] = fused.get(ci, 0.0) + 1.0 / (rrf_k + rank_idx)
    for rank_idx, (ci, _) in enumerate(bm25_hits, start=1):
        fused[ci] = fused.get(ci, 0.0) + 1.0 / (rrf_k + rank_idx)

    if not fused:
        return []

    ranked = [(ci, sc, chunk_ids[ci]) for ci, sc in fused.items()]
    ranked.sort(key=lambda item: (-item[1], item[2]))
    return [(ci, sc) for ci, sc, _ in ranked[:top_k]]


class RetrievalEngine:
    """Version-routed deterministic retrieval engine over frozen A (raw) & B (curated) views."""

    def __init__(
        self,
        embedder: FrozenLocalEmbedder,
        raw_view: ViewIndex,
        curated_view: ViewIndex,
        candidate_depth: int = CANDIDATE_DEPTH,
        rrf_k: int = RRF_K,
    ) -> None:
        self.embedder = embedder
        self.views: dict[str, ViewIndex] = {
            "raw": raw_view,
            "v1_raw": raw_view,
            "curated": curated_view,
            "v2_curated": curated_view,
        }
        self.candidate_depth = candidate_depth
        self.rrf_k = rrf_k
        self.snapshot_id = raw_view.snapshot_id
        self.model_id = embedder.model_id

    def search(
        self,
        query: str,
        corpus_version: CorpusVersionLiteral = "curated",
        mode: SearchModeLiteral = "hybrid",
        top_k: int = 10,
    ) -> SearchResponse:
        if corpus_version not in self.views:
            raise ValueError(f"Unsupported corpus_version: {corpus_version}")
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"Unsupported mode: {mode}")

        t0 = time.perf_counter()
        view = self.views[corpus_version]
        depth = max(self.candidate_depth, top_k)

        query_is_zero = False
        actual_mode: str = mode

        if mode == "dense":
            q_vec, query_is_zero = self.embedder.transform_query(query)
            scored = exact_dense_search(view, q_vec, query_is_zero, top_k=top_k)
        elif mode == "bm25":
            scored = view.bm25.search(query, top_k=top_k)
        else:
            q_vec, query_is_zero = self.embedder.transform_query(query)
            dense_cands = exact_dense_search(view, q_vec, query_is_zero, top_k=depth)
            bm25_cands = view.bm25.search(query, top_k=depth)
            if query_is_zero and bm25_cands:
                actual_mode = "hybrid_bm25_only_zero_vec"
            scored = rrf_fuse(dense_cands, bm25_cands, view.chunk_ids, top_k=top_k, rrf_k=self.rrf_k)

        hits: list[SearchHit] = []
        for rank_idx, (ci, score) in enumerate(scored, start=1):
            ch = view.chunks[ci]
            snippet = ch.redacted_text[:320]
            hits.append(
                SearchHit(
                    rank=rank_idx,
                    chunk_id=ch.chunk_id,
                    canonical_doc_id=ch.canonical_doc_id,
                    title=ch.redacted_title,
                    snippet=snippet,
                    score=round(float(score), 8),
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return SearchResponse(
            snapshot_id=view.snapshot_id,
            model_id=self.model_id,
            corpus_version=view.corpus_version,
            requested_mode=mode,
            actual_mode=actual_mode,
            latency_ms=latency_ms,
            results=hits,
            query_zero_vector=query_is_zero,
        )
