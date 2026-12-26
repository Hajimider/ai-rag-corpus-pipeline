"""Frozen zero-network local embedding model: TF-IDF (30k, min_df=2) + TruncatedSVD(128) + L2 norm."""

from __future__ import annotations

import hashlib
import os
import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from corpus.config import (
    DEFAULT_SEED,
    EMBED_DIM,
    SVD_N_ITER,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    sha256_canonical,
    tokenize_words,
)

_NORM_EPS = 1e-12


class OpenAIEmbeddingAdapter:
    """Explicitly opt-in external embedding adapter stub (disabled by default; never auto-fallback)."""

    def __init__(self, enabled: bool | None = None) -> None:
        if enabled is None:
            enabled = os.getenv("OPENAI_EMBEDDING_ENABLED", "false").lower() == "true"
        self.enabled = enabled

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self.enabled:
            raise RuntimeError(
                "OpenAIEmbeddingAdapter is disabled by default. "
                "Local zero-network TF-IDF+SVD(128) is active and never auto-falls back to external APIs."
            )
        raise NotImplementedError(
            "External OpenAI embedding calls require an explicitly configured client and isolated vector space."
        )


@dataclass
class EmbedResult:
    vectors: np.ndarray  # shape (N, 128), float32
    zero_mask: np.ndarray  # shape (N,), bool
    zero_count: int


class FrozenLocalEmbedder:
    """Deterministic local TF-IDF + TruncatedSVD(128) + L2 normalizer shared across A/B views."""

    def __init__(
        self,
        max_features: int = TFIDF_MAX_FEATURES,
        min_df: int = TFIDF_MIN_DF,
        n_components: int = EMBED_DIM,
        n_iter: int = SVD_N_ITER,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.n_components = n_components
        self.n_iter = n_iter
        self.seed = seed
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.model_id: str = ""
        self.train_sample_digest: str = ""
        self.train_doc_count: int = 0
        self.vocab_size: int = 0

    def fit(
        self,
        texts: list[str],
        doc_ids: list[str] | None = None,
        max_train_docs: int = 30000,
    ) -> FrozenLocalEmbedder:
        """Fit once on frozen independent Raw training entities (already excluding eval entities)."""
        if not texts:
            raise ValueError("Cannot fit FrozenLocalEmbedder on empty training corpus.")

        # Deterministic subsampling if training pool exceeds max_train_docs
        n_all = len(texts)
        if n_all > max_train_docs:
            rng = np.random.Generator(np.random.PCG64(self.seed))
            chosen = np.sort(rng.choice(n_all, size=max_train_docs, replace=False))
            train_texts = [texts[int(i)] for i in chosen]
            train_ids = [doc_ids[int(i)] for i in chosen] if doc_ids else [str(int(i)) for i in chosen]
        else:
            train_texts = list(texts)
            train_ids = list(doc_ids) if doc_ids else [str(i) for i in range(n_all)]

        if len(train_texts) < self.n_components:
            raise ValueError(
                f"Training corpus too small ({len(train_texts)} docs) for {self.n_components}-dim SVD; blocking release."
            )

        # Build deterministic vocabulary: min_df filter, sorted by (total_tf desc, term asc), capped at max_features
        df_counter: Counter[str] = Counter()
        tf_counter: Counter[str] = Counter()
        for text in train_texts:
            toks = tokenize_words(text)
            if not toks:
                continue
            tf_counter.update(toks)
            df_counter.update(set(toks))

        eligible_terms = [t for t, df in df_counter.items() if df >= self.min_df]
        eligible_terms.sort(key=lambda t: (-tf_counter[t], t))
        selected_terms = eligible_terms[: self.max_features]

        if len(selected_terms) < self.n_components:
            raise ValueError(
                f"Vocabulary size ({len(selected_terms)}) < embedding dimension ({self.n_components}); blocking release."
            )

        vocab = {term: idx for idx, term in enumerate(selected_terms)}
        vectorizer = TfidfVectorizer(
            tokenizer=tokenize_words,
            preprocessor=None,
            lowercase=False,
            token_pattern=None,
            vocabulary=vocab,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            dtype=np.float32,
        )
        tfidf_mat = vectorizer.fit_transform(train_texts)
        if tfidf_mat.shape[0] < self.n_components or tfidf_mat.shape[1] < self.n_components:
            raise ValueError(
                f"TF-IDF matrix shape {tfidf_mat.shape} has dimension < {self.n_components}; blocking release."
            )

        svd = TruncatedSVD(
            n_components=self.n_components,
            algorithm="randomized",
            n_iter=self.n_iter,
            random_state=self.seed,
        )
        svd.fit(tfidf_mat)

        self.vectorizer = vectorizer
        self.svd = svd
        self.train_doc_count = len(train_texts)
        self.vocab_size = len(selected_terms)
        self.train_sample_digest = sha256_canonical(train_ids)[:16]
        self.model_id = self._compute_model_fingerprint()
        return self

    def _compute_model_fingerprint(self) -> str:
        assert self.vectorizer is not None and self.svd is not None
        h = hashlib.sha256()
        h.update(f"tfidf_svd_{self.n_components}_s{self.seed}".encode())
        h.update(self.train_sample_digest.encode("utf-8"))
        h.update(np.asarray(self.vectorizer.idf_, dtype=np.float64).tobytes())
        h.update(np.asarray(self.svd.components_, dtype=np.float32).tobytes())
        return "mdl_" + h.hexdigest()[:16]

    def transform(self, texts: list[str], batch_size: int = 8192) -> EmbedResult:
        """Transform texts into L2-normalized 128-dim float32 embeddings, flagging zero vectors."""
        if self.vectorizer is None or self.svd is None:
            raise RuntimeError("FrozenLocalEmbedder must be fitted before calling transform().")
        n = len(texts)
        if n == 0:
            return EmbedResult(
                vectors=np.zeros((0, self.n_components), dtype=np.float32),
                zero_mask=np.zeros((0,), dtype=bool),
                zero_count=0,
            )

        out = np.empty((n, self.n_components), dtype=np.float32)
        zero_mask = np.zeros((n,), dtype=bool)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            X = self.vectorizer.transform(texts[start:end])
            proj = self.svd.transform(X).astype(np.float32, copy=False)
            norms = np.linalg.norm(proj, axis=1)
            is_zero = norms < _NORM_EPS
            zero_mask[start:end] = is_zero
            safe_norms = np.where(is_zero, 1.0, norms).astype(np.float32)
            proj = proj / safe_norms[:, None]
            proj[is_zero] = 0.0
            out[start:end] = proj

        return EmbedResult(
            vectors=out,
            zero_mask=zero_mask,
            zero_count=int(np.sum(zero_mask)),
        )

    def transform_query(self, query: str) -> tuple[np.ndarray, bool]:
        """Transform a single query string into (128-dim float32 vector, is_zero)."""
        res = self.transform([query])
        return res.vectors[0], bool(res.zero_mask[0])

    def save(self, path: Path) -> str:
        """Persist frozen model and return SHA-256 of serialized file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "n_components": self.n_components,
            "n_iter": self.n_iter,
            "seed": self.seed,
            "model_id": self.model_id,
            "train_sample_digest": self.train_sample_digest,
            "train_doc_count": self.train_doc_count,
            "vocab_size": self.vocab_size,
            "vocab": self.vectorizer.vocabulary_ if self.vectorizer else {},
            "idf": self.vectorizer.idf_ if self.vectorizer else None,
            "svd": self.svd,
        }
        data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def load(cls, path: Path) -> FrozenLocalEmbedder:
        payload = pickle.loads(path.read_bytes())
        obj = cls(
            max_features=payload["max_features"],
            min_df=payload["min_df"],
            n_components=payload["n_components"],
            n_iter=payload["n_iter"],
            seed=payload["seed"],
        )
        vec = TfidfVectorizer(
            tokenizer=tokenize_words,
            preprocessor=None,
            lowercase=False,
            token_pattern=None,
            vocabulary=payload["vocab"],
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            dtype=np.float32,
        )
        # Restore fitted attributes cleanly without refitting
        vec.idf_ = payload["idf"]
        vec._tfidf._idf_diag = None  # let sklearn compute lazily or build diag
        from scipy.sparse import diags

        n_feat = len(payload["vocab"])
        vec._tfidf._idf_diag = diags(
            payload["idf"],
            offsets=0,
            shape=(n_feat, n_feat),
            format="csr",
            dtype=np.float64,
        )
        vec.fixed_vocabulary_ = True
        obj.vectorizer = vec
        obj.svd = payload["svd"]
        obj.model_id = payload["model_id"]
        obj.train_sample_digest = payload["train_sample_digest"]
        obj.train_doc_count = payload["train_doc_count"]
        obj.vocab_size = payload["vocab_size"]
        return obj

    def summary(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "type": "tfidf_truncated_svd_l2",
            "embed_dim": self.n_components,
            "max_features": self.max_features,
            "min_df": self.min_df,
            "vocab_size": self.vocab_size,
            "svd_n_iter": self.n_iter,
            "seed": self.seed,
            "train_doc_count": self.train_doc_count,
            "train_sample_digest": self.train_sample_digest,
        }
