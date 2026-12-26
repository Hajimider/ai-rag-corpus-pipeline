"""Stage 3: Six-rule quality distribution auditing and deterministic filtering (Q1-Q6)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from corpus.config import (
    FOOTER_TEMPLATE_VERSION,
    QUALITY_FOOTER_MAX_COVERAGE,
    QUALITY_MAX_3GRAM_DUP,
    QUALITY_MAX_CHARS,
    QUALITY_MAX_PUNCT_RATIO,
    QUALITY_MAX_WORDS,
    QUALITY_MIN_ALNUM_RATIO,
    QUALITY_MIN_CHARS,
    QUALITY_MIN_WORDS,
    tokenize_words,
)
from corpus.governance.dedup import ClusterMember
from corpus.governance.normalize import NormalizedDoc

QUALITY_RULES = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")

# Versioned footer template patterns (copyright notice, subscription prompt, download prompt)
_FOOTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(?:copyright|all rights reserved|unauthorized redistribution|terms of use)\b"),
    re.compile(r"(?i)\b(?:subscribe to our|weekly newsletter|instant alerts|sign up for updates)\b"),
    re.compile(r"(?i)\b(?:click here to download|download the full pdf|download our mobile app|free pdf download)\b"),
)


@dataclass(slots=True)
class DocQualityEval:
    doc_id: str
    char_len: int
    word_count: int
    alnum_ratio: float
    trigram_dup_ratio: float
    punct_symbol_ratio: float
    footer_coverage: float
    fail_bitmask: int
    failed_rules: list[str]
    primary_fail_rule: str | None
    passed: bool


@dataclass
class QualityResult:
    passed_docs: list[NormalizedDoc]
    dropped_docs: list[NormalizedDoc]
    evaluations: list[DocQualityEval]
    affected_cluster_members: list[str]
    stats: dict[str, Any] = field(default_factory=dict)


def _compute_quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p01": None, "p05": None, "p50": None, "p95": None, "p99": None}
    arr = np.asarray(values, dtype=np.float64)
    qs = np.percentile(arr, [1, 5, 50, 95, 99], method="linear")
    return {
        "p01": round(float(qs[0]), 6),
        "p05": round(float(qs[1]), 6),
        "p50": round(float(qs[2]), 6),
        "p95": round(float(qs[3]), 6),
        "p99": round(float(qs[4]), 6),
    }


def evaluate_doc_quality(doc_id: str, text: str) -> DocQualityEval:
    """Compute all Q1-Q6 quality metrics and failure bitmask for a single document."""
    stripped = text.strip()
    char_len = len(stripped)
    words = tokenize_words(stripped)
    word_count = len(words)

    non_ws = 0
    alnum = 0
    punct_sym = 0
    for ch in stripped:
        if ch.isspace():
            continue
        non_ws += 1
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N"):
            alnum += 1
        elif cat[0] in ("P", "S"):
            punct_sym += 1

    alnum_ratio = (alnum / non_ws) if non_ws > 0 else 0.0
    punct_symbol_ratio = (punct_sym / non_ws) if non_ws > 0 else 0.0

    # Q4: word-level 3-gram repetition ratio: 1 - unique / total
    if word_count >= 3:
        total_3 = word_count - 2
        uniq_3 = len({(words[i], words[i + 1], words[i + 2]) for i in range(total_3)})
        trigram_dup_ratio = 1.0 - (uniq_3 / total_3)
        q4_fail = trigram_dup_ratio > QUALITY_MAX_3GRAM_DUP
    else:
        trigram_dup_ratio = 0.0
        q4_fail = False  # No valid denominator -> caught by Q1/Q2 length rules first

    # Q6: final paragraph matches registered footer template AND covers >= 20% of full text
    footer_coverage = 0.0
    if char_len > 0:
        paragraphs = [p.strip() for p in stripped.split("\n\n") if p.strip()]
        if paragraphs:
            last_para = paragraphs[-1]
            if any(pat.search(last_para) for pat in _FOOTER_PATTERNS):
                footer_coverage = len(last_para) / char_len

    checks = (
        ("Q1", not (QUALITY_MIN_CHARS <= char_len <= QUALITY_MAX_CHARS)),
        ("Q2", not (QUALITY_MIN_WORDS <= word_count <= QUALITY_MAX_WORDS)),
        ("Q3", non_ws == 0 or alnum_ratio < QUALITY_MIN_ALNUM_RATIO),
        ("Q4", q4_fail),
        ("Q5", non_ws > 0 and punct_symbol_ratio > QUALITY_MAX_PUNCT_RATIO),
        ("Q6", footer_coverage >= QUALITY_FOOTER_MAX_COVERAGE),
    )

    fail_bitmask = 0
    failed_rules: list[str] = []
    primary_fail: str | None = None
    for bit_idx, (rule_name, failed) in enumerate(checks):
        if failed:
            fail_bitmask |= (1 << bit_idx)
            failed_rules.append(rule_name)
            if primary_fail is None:
                primary_fail = rule_name

    return DocQualityEval(
        doc_id=doc_id,
        char_len=char_len,
        word_count=word_count,
        alnum_ratio=alnum_ratio,
        trigram_dup_ratio=trigram_dup_ratio,
        punct_symbol_ratio=punct_symbol_ratio,
        footer_coverage=footer_coverage,
        fail_bitmask=fail_bitmask,
        failed_rules=failed_rules,
        primary_fail_rule=primary_fail,
        passed=(primary_fail is None),
    )


def run_stage3_quality(
    representatives: list[NormalizedDoc],
    doc_to_cluster: dict[str, str] | None = None,
    cluster_members: dict[str, list[ClusterMember]] | None = None,
) -> QualityResult:
    """Evaluate Q1-Q6 on post-dedup representatives, recording independent hits, primary drops, and quantiles."""
    passed_docs: list[NormalizedDoc] = []
    dropped_docs: list[NormalizedDoc] = []
    evaluations: list[DocQualityEval] = []
    affected_members: list[str] = []

    independent_hits = {r: 0 for r in QUALITY_RULES}
    exclusive_primary_drops = {r: 0 for r in QUALITY_RULES}

    metrics_before: dict[str, list[float]] = {
        "Q1_char_len": [],
        "Q2_word_count": [],
        "Q3_alnum_ratio": [],
        "Q4_trigram_dup_ratio": [],
        "Q5_punct_symbol_ratio": [],
        "Q6_footer_coverage": [],
    }
    metrics_after: dict[str, list[float]] = {k: [] for k in metrics_before}

    for nd in representatives:
        ev = evaluate_doc_quality(nd.record.doc_id, nd.norm_abstract)
        evaluations.append(ev)

        metrics_before["Q1_char_len"].append(float(ev.char_len))
        metrics_before["Q2_word_count"].append(float(ev.word_count))
        metrics_before["Q3_alnum_ratio"].append(ev.alnum_ratio)
        metrics_before["Q4_trigram_dup_ratio"].append(ev.trigram_dup_ratio)
        metrics_before["Q5_punct_symbol_ratio"].append(ev.punct_symbol_ratio)
        metrics_before["Q6_footer_coverage"].append(ev.footer_coverage)

        for r in ev.failed_rules:
            independent_hits[r] += 1

        if ev.passed:
            passed_docs.append(nd)
            metrics_after["Q1_char_len"].append(float(ev.char_len))
            metrics_after["Q2_word_count"].append(float(ev.word_count))
            metrics_after["Q3_alnum_ratio"].append(ev.alnum_ratio)
            metrics_after["Q4_trigram_dup_ratio"].append(ev.trigram_dup_ratio)
            metrics_after["Q5_punct_symbol_ratio"].append(ev.punct_symbol_ratio)
            metrics_after["Q6_footer_coverage"].append(ev.footer_coverage)
        else:
            dropped_docs.append(nd)
            assert ev.primary_fail_rule is not None
            exclusive_primary_drops[ev.primary_fail_rule] += 1
            if doc_to_cluster and cluster_members:
                cid = doc_to_cluster.get(nd.record.doc_id)
                if cid and cid in cluster_members:
                    affected_members.extend(m.doc_id for m in cluster_members[cid])

    n_in = len(representatives)
    n_out = len(passed_docs)
    n_dropped = n_in - n_out
    assert sum(exclusive_primary_drops.values()) == n_dropped

    quantiles_before = {k: _compute_quantiles(v) for k, v in metrics_before.items()}
    quantiles_after = {k: _compute_quantiles(v) for k, v in metrics_after.items()}

    stats = {
        "input_docs": n_in,
        "output_docs": n_out,
        "dropped_docs": n_dropped,
        "compression_ratio": round(1.0 - (n_out / n_in), 6) if n_in > 0 else None,
        "footer_template_version": FOOTER_TEMPLATE_VERSION,
        "independent_rule_hits": independent_hits,
        "exclusive_primary_drops": exclusive_primary_drops,
        "affected_cluster_members_count": len(affected_members),
        "quantiles_before": quantiles_before,
        "quantiles_after": quantiles_after,
    }

    return QualityResult(
        passed_docs=passed_docs,
        dropped_docs=dropped_docs,
        evaluations=evaluations,
        affected_cluster_members=affected_members,
        stats=stats,
    )
