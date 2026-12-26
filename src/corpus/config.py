"""Shared configuration, deterministic hashing, and tokenization utilities."""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from corpus import __version__

DEFAULT_SEED = 2026
CODE_VERSION = __version__

# Governance parameters
PRINTABLE_MIN_RATIO = 0.95
LATIN_MIN_RATIO = 0.60

MINHASH_NUM_PERM = 128
MINHASH_BANDS = 16
MINHASH_ROWS = 8
MINHASH_VERSION = "mh128_b16r8_p2147483647_v1"
SHINGLE_SIZE = 5
JACCARD_NUM = 4
JACCARD_DEN = 5  # 5 * inter >= 4 * union  <=> J >= 0.80

QUALITY_MIN_CHARS = 120
QUALITY_MAX_CHARS = 12000
QUALITY_MIN_WORDS = 30
QUALITY_MAX_WORDS = 2000
QUALITY_MIN_ALNUM_RATIO = 0.60
QUALITY_MAX_3GRAM_DUP = 0.30
QUALITY_MAX_PUNCT_RATIO = 0.35
QUALITY_FOOTER_MAX_COVERAGE = 0.20
FOOTER_TEMPLATE_VERSION = "footer_templates_v1"
LATEX_MAPPING_VERSION = "latex_expand_v1"

CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
CHUNK_RULE_VERSION = f"unicode_c{CHUNK_CHARS}_o{CHUNK_OVERLAP}_v1"

# Model & retrieval parameters
EMBED_DIM = 128
TFIDF_MAX_FEATURES = 30000
TFIDF_MIN_DF = 2
SVD_N_ITER = 5
BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60
CANDIDATE_DEPTH = 100

# Evaluation parameters
EVAL_CATEGORIES = (
    "technical_concept",
    "cross_version_near_dup",
    "noise_template_robustness",
    "fine_grained_comparison",
)
EVAL_PER_CATEGORY = 60
EVAL_TOTAL_QUERIES = 240
BOOTSTRAP_RESAMPLES = 10000
ALPHA = 0.05

# Compiled regexes for Unicode word & token estimation
# Matches sequences of Unicode word chars excluding underscore, or individual non-ws punctuation/symbols
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TOKEN_RE = re.compile(r"[^\W_]+|[^\s\w]|_", re.UNICODE)


def tokenize_words(text: str) -> list[str]:
    """Extract lowercase Unicode word tokens consistently across governance, TF-IDF, and BM25."""
    if not text:
        return []
    return _WORD_RE.findall(text.lower())


def estimate_tokens(text: str) -> int:
    """Estimate tokens as Unicode word runs or single non-whitespace punctuation/symbol tokens."""
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


def _encode_canonical(obj: Any, buf: list[bytes]) -> None:
    """Length-prefixed UTF-8 deterministic encoding with sorted mapping keys."""
    if obj is None:
        buf.append(b"N;")
    elif isinstance(obj, bool):
        buf.append(b"B1;" if obj else b"B0;")
    elif isinstance(obj, int):
        raw = str(obj).encode("utf-8")
        buf.append(f"I{len(raw)}:".encode("ascii") + raw + b";")
    elif isinstance(obj, float):
        raw = repr(obj).encode("utf-8")
        buf.append(f"F{len(raw)}:".encode("ascii") + raw + b";")
    elif isinstance(obj, str):
        raw = obj.encode("utf-8")
        buf.append(f"S{len(raw)}:".encode("ascii") + raw + b";")
    elif isinstance(obj, bytes):
        buf.append(f"Y{len(obj)}:".encode("ascii") + obj + b";")
    elif isinstance(obj, (list, tuple)):
        buf.append(f"L{len(obj)}:[".encode("ascii"))
        for item in obj:
            _encode_canonical(item, buf)
        buf.append(b"];")
    elif isinstance(obj, dict):
        items = sorted(obj.items(), key=lambda kv: str(kv[0]))
        buf.append(f"D{len(items)}:{{".encode("ascii"))
        for k, v in items:
            _encode_canonical(str(k), buf)
            _encode_canonical(v, buf)
        buf.append(b"};")
    else:
        raw = str(obj).encode("utf-8")
        buf.append(f"U{len(raw)}:".encode("ascii") + raw + b";")


def sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest using UTF-8, sorted keys, and length-prefixed encoding."""
    buf: list[bytes] = []
    _encode_canonical(obj, buf)
    h = hashlib.sha256()
    for part in buf:
        h.update(part)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """SHA-256 of raw UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> tuple[str, int]:
    """Compute SHA-256 hex digest and exact byte size of a file."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def is_latin_letter(ch: str) -> bool:
    """Return True if Unicode character is a Latin script letter."""
    if not ch:
        return False
    cat = unicodedata.category(ch)
    if not cat.startswith("L"):
        return False
    if "a" <= ch <= "z" or "A" <= ch <= "Z":
        return True
    name = unicodedata.name(ch, "")
    return "LATIN" in name


def to_relative_posix(path: Path, root: Path) -> str:
    """Convert path to a relative POSIX string (never persisting absolute host paths)."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def governance_config_dict() -> dict[str, Any]:
    """Return canonical governance configuration dictionary for batch_id & manifests."""
    return {
        "seed": DEFAULT_SEED,
        "printable_min_ratio": PRINTABLE_MIN_RATIO,
        "latin_min_ratio": LATIN_MIN_RATIO,
        "latex_mapping_version": LATEX_MAPPING_VERSION,
        "minhash_num_perm": MINHASH_NUM_PERM,
        "minhash_bands": MINHASH_BANDS,
        "minhash_rows": MINHASH_ROWS,
        "minhash_version": MINHASH_VERSION,
        "shingle_size": SHINGLE_SIZE,
        "jaccard_threshold": f"{JACCARD_NUM}/{JACCARD_DEN}",
        "quality_rules": {
            "q1_chars": [QUALITY_MIN_CHARS, QUALITY_MAX_CHARS],
            "q2_words": [QUALITY_MIN_WORDS, QUALITY_MAX_WORDS],
            "q3_alnum_min": QUALITY_MIN_ALNUM_RATIO,
            "q4_3gram_dup_max": QUALITY_MAX_3GRAM_DUP,
            "q5_punct_max": QUALITY_MAX_PUNCT_RATIO,
            "q6_footer_max": QUALITY_FOOTER_MAX_COVERAGE,
            "footer_template_version": FOOTER_TEMPLATE_VERSION,
        },
        "chunking": {
            "chunk_chars": CHUNK_CHARS,
            "overlap": CHUNK_OVERLAP,
            "rule_version": CHUNK_RULE_VERSION,
        },
    }


def retrieval_config_dict() -> dict[str, Any]:
    """Return canonical retrieval configuration dictionary."""
    return {
        "embed_dim": EMBED_DIM,
        "tfidf_max_features": TFIDF_MAX_FEATURES,
        "tfidf_min_df": TFIDF_MIN_DF,
        "svd_n_iter": SVD_N_ITER,
        "svd_seed": DEFAULT_SEED,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "rrf_k": RRF_K,
        "candidate_depth": CANDIDATE_DEPTH,
    }


def compute_batch_id(mode: str, input_digests: list[dict[str, Any]], sample_docs: int | None = None) -> str:
    """Deterministic batch_id from mode, sorted input digests, governance config, and code version."""
    sorted_inputs = sorted(input_digests, key=lambda x: (str(x.get("source_name", "")), str(x.get("sha256", ""))))
    payload = {
        "mode": mode,
        "sample_docs": sample_docs,
        "inputs": sorted_inputs,
        "governance_config": governance_config_dict(),
        "code_version": CODE_VERSION,
    }
    return sha256_canonical(payload)[:16]


@dataclass
class Settings:
    """Runtime paths and connection configuration (loaded from environment)."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    data_raw_dir: Path = field(init=False)
    warehouse_dir: Path = field(init=False)
    artifacts_dir: Path = field(init=False)
    sql_dir: Path = field(init=False)
    database_url: str | None = field(default=None)
    seed: int = DEFAULT_SEED
    openai_embedding_enabled: bool = False

    def __post_init__(self) -> None:
        root = self.project_root.resolve()
        self.project_root = root
        self.data_raw_dir = self._resolve_dir(os.getenv("RAG_DATA_RAW_DIR", "data/raw"))
        self.warehouse_dir = self._resolve_dir(os.getenv("RAG_WAREHOUSE_DIR", "warehouse"))
        self.artifacts_dir = self._resolve_dir(os.getenv("RAG_ARTIFACTS_DIR", "artifacts"))
        self.sql_dir = root / "sql"
        if self.database_url is None:
            env_url = os.getenv("DATABASE_URL") or os.getenv("RAG_DATABASE_URL")
            self.database_url = env_url.strip() if env_url and env_url.strip() else None
        self.seed = int(os.getenv("RAG_SEED", str(DEFAULT_SEED)))
        self.openai_embedding_enabled = os.getenv("OPENAI_EMBEDDING_ENABLED", "false").lower() == "true"

    def _resolve_dir(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (self.project_root / p)
