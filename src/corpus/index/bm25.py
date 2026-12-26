"""Fast vectorized sparse CSC BM25 index (k1=1.2, b=0.75) matching the exact contract formula."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
from scipy import sparse

from corpus.config import BM25_B, BM25_K1, tokenize_words


class BM25Index:
    """Chunk-level BM25 index with exact deduplicated-query-term scoring in sub-millisecond time.

    Exact formula per unique query term q:
      idf(q) = ln(1 + (N - df(q) + 0.5) / (df(q) + 0.5))
      score(d, q) = idf(q) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
    """

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.chunk_ids: list[str] = []
        self.n_docs: int = 0
        self.avgdl: float = 0.0
        self.df: np.ndarray = np.zeros(0, dtype=np.int32)
        self.idf: np.ndarray = np.zeros(0, dtype=np.float64)
        self.weight_csc: sparse.csc_matrix = sparse.csc_matrix((0, 0), dtype=np.float32)

    @classmethod
    def build(
        cls,
        chunk_ids: list[str],
        texts: list[str],
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> BM25Index:
        idx = cls(k1=k1, b=b)
        idx.chunk_ids = list(chunk_ids)
        n_docs = len(texts)
        idx.n_docs = n_docs
        if n_docs == 0:
            return idx

        vocab: dict[str, int] = {}
        doc_lengths = np.empty(n_docs, dtype=np.float64)

        rows: list[int] = []
        cols: list[int] = []
        tfs: list[float] = []

        for doc_i, text in enumerate(texts):
            toks = tokenize_words(text)
            doc_lengths[doc_i] = float(len(toks))
            if not toks:
                continue
            counts = Counter(toks)
            for term, cnt in counts.items():
                tid = vocab.get(term)
                if tid is None:
                    tid = len(vocab)
                    vocab[term] = tid
                rows.append(doc_i)
                cols.append(tid)
                tfs.append(float(cnt))

        idx.vocab = vocab
        n_terms = len(vocab)
        avgdl = float(doc_lengths.mean()) if n_docs > 0 else 0.0
        idx.avgdl = avgdl

        if n_terms == 0 or not rows:
            idx.df = np.zeros(n_terms, dtype=np.int32)
            idx.idf = np.zeros(n_terms, dtype=np.float64)
            idx.weight_csc = sparse.csc_matrix((n_docs, n_terms), dtype=np.float32)
            return idx

        row_arr = np.asarray(rows, dtype=np.int32)
        col_arr = np.asarray(cols, dtype=np.int32)
        tf_arr = np.asarray(tfs, dtype=np.float64)

        df = np.bincount(col_arr, minlength=n_terms).astype(np.int32)
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

        denom_scale = (doc_lengths[row_arr] / avgdl) if avgdl > 0.0 else np.zeros_like(tf_arr)
        denom = tf_arr + k1 * (1.0 - b + b * denom_scale)
        weights = (idf[col_arr] * tf_arr * (k1 + 1.0) / denom).astype(np.float32)

        idx.df = df
        idx.idf = idf
        idx.weight_csc = sparse.csc_matrix(
            (weights, (row_arr, col_arr)),
            shape=(n_docs, n_terms),
            dtype=np.float32,
        )
        return idx

    def search(self, query: str, top_k: int = 100) -> list[tuple[int, float]]:
        """Return top_k (chunk_idx, bm25_score) sorted by (-score, chunk_id asc)."""
        if self.n_docs == 0 or top_k <= 0 or self.weight_csc.shape[1] == 0:
            return []

        unique_terms = set(tokenize_words(query))
        term_ids = [self.vocab[t] for t in unique_terms if t in self.vocab]
        if not term_ids:
            return []

        # Sum CSC columns directly into a dense score vector (sub-millisecond on 100k+ chunks)
        scores = np.zeros(self.n_docs, dtype=np.float64)
        indptr = self.weight_csc.indptr
        indices = self.weight_csc.indices
        data = self.weight_csc.data
        for tid in term_ids:
            s = indptr[tid]
            e = indptr[tid + 1]
            if e > s:
                scores[indices[s:e]] += data[s:e]

        nz = np.flatnonzero(scores > 0.0)
        if len(nz) == 0:
            return []

        nz_scores = scores[nz]
        k = min(top_k, len(nz))
        if len(nz) > k * 4:
            # Partition slightly wider than k to preserve exact tie-breaking at boundary score
            kth_val = float(np.partition(nz_scores, len(nz_scores) - k)[len(nz_scores) - k])
            cand_mask = nz_scores >= (kth_val - 1e-12)
            cand_indices = nz[cand_mask]
        else:
            cand_indices = nz

        ranked = [
            (int(ci), float(scores[ci]), self.chunk_ids[int(ci)])
            for ci in cand_indices
        ]
        ranked.sort(key=lambda item: (-item[1], item[2]))
        return [(ci, sc) for ci, sc, _ in ranked[:k]]

    def byte_size(self) -> int:
        """Materialized byte footprint of inverted index & vocabulary metadata."""
        matrix_bytes = (
            self.weight_csc.data.nbytes
            + self.weight_csc.indices.nbytes
            + self.weight_csc.indptr.nbytes
        )
        vocab_bytes = sum(len(k.encode("utf-8")) + 8 for k in self.vocab)
        meta_bytes = self.df.nbytes + self.idf.nbytes
        return int(matrix_bytes + vocab_bytes + meta_bytes)

    def to_summary(self) -> dict[str, Any]:
        return {
            "n_chunks": self.n_docs,
            "vocab_size": len(self.vocab),
            "avgdl": round(self.avgdl, 4),
            "k1": self.k1,
            "b": self.b,
            "nnz": int(self.weight_csc.nnz),
            "byte_size": self.byte_size(),
        }


def bm25_exact_single_score(
    query: str,
    doc_text: str,
    n_docs: int,
    avgdl: float,
    df_map: dict[str, int],
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> float:
    """Reference scalar BM25 implementation for unit test verification."""
    q_terms = set(tokenize_words(query))
    d_toks = tokenize_words(doc_text)
    dl = len(d_toks)
    if dl == 0 or avgdl <= 0.0:
        return 0.0
    tf_map = Counter(d_toks)
    total = 0.0
    for term in q_terms:
        tf = tf_map.get(term, 0)
        if tf == 0:
            continue
        df = df_map.get(term, 0)
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        total += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
    return total
