"""Exact statistical inference: McNemar exact, Wilcoxon exact DP, Holm-Bonferroni, and Stratified Paired Bootstrap."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binom, rankdata

from corpus.config import ALPHA, BOOTSTRAP_RESAMPLES, DEFAULT_SEED, EVAL_CATEGORIES
from corpus.eval.metrics import QueryMetricRow, nearest_rank_percentile


def exact_mcnemar_test(hit_a: list[int] | np.ndarray, hit_b: list[int] | np.ndarray) -> dict[str, Any]:
    """Two-sided exact McNemar test on paired binary hits.

    Contingency table:
      a = both hit, b = only A hit, c = only B hit, d = both miss.
    Exact p-value: min(1, 2 * P[Binomial(b+c, 0.5) <= min(b, c)]), or 1.0 when b+c == 0.
    """
    arr_a = np.asarray(hit_a, dtype=np.int64)
    arr_b = np.asarray(hit_b, dtype=np.int64)
    if arr_a.shape != arr_b.shape:
        raise ValueError("Paired hit arrays must have identical length.")
    n = int(arr_a.size)

    a = int(np.sum((arr_a == 1) & (arr_b == 1)))
    b = int(np.sum((arr_a == 1) & (arr_b == 0)))  # only A
    c = int(np.sum((arr_a == 0) & (arr_b == 1)))  # only B
    d = int(np.sum((arr_a == 0) & (arr_b == 0)))
    assert a + b + c + d == n

    discordant = b + c
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(b, c)
        p_val = float(min(1.0, 2.0 * binom.cdf(k, discordant, 0.5)))

    return {
        "test": "mcnemar_exact_two_sided",
        "n_total": n,
        "table": {"both_hit": a, "only_a": b, "only_b": c, "both_miss": d},
        "discordant_pairs": discordant,
        "statistic": min(b, c),
        "p_value": p_val,
    }


def exact_wilcoxon_signed_rank(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
) -> dict[str, Any]:
    """Two-sided exact Wilcoxon signed-rank test via doubled-integer-rank subset-sum DP.

    Contract rules:
    - Compute diff = round(B - A, 12); drop exact zeros.
    - Assign average ranks to |diff| (handles ties).
    - Report effective n_eff, W+, W-, statistic = min(W+, W-).
    - Compute exact two-sided tail probability via subset-sum DP over doubled integer ranks (2 * rank).
    - When all diffs are zero (n_eff == 0), p = 1.0.
    """
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError("Paired score arrays must have identical length.")

    diffs = np.round(arr_b - arr_a, 12)
    nonzero_mask = diffs != 0.0
    nz = diffs[nonzero_mask]
    n_eff = int(nz.size)

    if n_eff == 0:
        return {
            "test": "wilcoxon_exact_signed_rank_dp",
            "n_total": int(arr_a.size),
            "n_effective": 0,
            "n_positive": 0,
            "n_negative": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "statistic": 0.0,
            "p_value": 1.0,
            "diff_summary": {"mean": 0.0, "median": 0.0, "skew_note": "all_zero_differences"},
        }

    abs_nz = np.abs(nz)
    ranks = rankdata(abs_nz, method="average")
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    stat = min(w_plus, w_minus)

    # Exact doubled-integer ranks: every average rank is a multiple of 0.5 -> 2*rank is an exact integer
    r2 = [int(round(2.0 * float(r))) for r in ranks]
    total_r2 = sum(r2)
    t_int = int(round(2.0 * stat))

    # Subset-sum probability DP normalized by 0.5 at every step (exact distribution, no overflow!)
    dp = np.zeros(total_r2 + 1, dtype=np.float64)
    dp[0] = 1.0
    cur_max = 0
    for w in r2:
        next_max = cur_max + w
        # Shift & average in-place on active slice [0..next_max]
        prev = dp[: cur_max + 1].copy()
        dp[: next_max + 1] *= 0.5
        dp[w : next_max + 1] += prev * 0.5
        cur_max = next_max

    p_lower = float(np.sum(dp[: t_int + 1]))
    p_val = float(min(1.0, 2.0 * p_lower))

    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(nz))
    return {
        "test": "wilcoxon_exact_signed_rank_dp",
        "n_total": int(arr_a.size),
        "n_effective": n_eff,
        "n_positive": int(np.sum(nz > 0.0)),
        "n_negative": int(np.sum(nz < 0.0)),
        "w_plus": round(w_plus, 6),
        "w_minus": round(w_minus, 6),
        "statistic": round(stat, 6),
        "p_value": p_val,
        "diff_summary": {
            "mean_all": round(mean_diff, 6),
            "median_nonzero": round(median_diff, 6),
            "symmetry_note": "Wilcoxon evaluates signed-rank location; mean gain is quantified separately via paired bootstrap CI.",
        },
    }


def holm_bonferroni_adjust(p_values: dict[str, float], alpha: float = ALPHA) -> dict[str, dict[str, Any]]:
    """Step-down Holm-Bonferroni correction across a test family."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (name, raw_p) in enumerate(ordered):
        mult = m - rank_idx
        adj_p = min(1.0, max(running_max, raw_p * mult))
        running_max = adj_p
        adjusted[name] = adj_p

    return {
        name: {
            "raw_p": float(raw_p),
            "holm_p": float(adjusted[name]),
            "significant_at_alpha": bool(adjusted[name] < alpha),
            "alpha": alpha,
        }
        for name, raw_p in p_values.items()
    }


def stratified_paired_bootstrap(
    rows_a: list[QueryMetricRow],
    rows_b: list[QueryMetricRow],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Stratified paired bootstrap using PCG64(seed=2026) drawing with replacement per stratum."""
    if len(rows_a) != len(rows_b):
        raise ValueError("A and B metric rows must be strictly paired with identical length.")
    n = len(rows_a)
    if n == 0:
        return {"n_resamples": n_resamples, "seed": seed, "intervals": {}}

    # Verify strict query_id alignment
    for ra, rb in zip(rows_a, rows_b, strict=True):
        if ra.query_id != rb.query_id or ra.category != rb.category:
            raise ValueError(f"Unpaired query rows: {ra.query_id} vs {rb.query_id}")

    # Group indices by stratum
    strata_indices: list[np.ndarray] = []
    strata_names: list[str] = []
    for cat in EVAL_CATEGORIES:
        idxs = [i for i, r in enumerate(rows_a) if r.category == cat]
        if idxs:
            strata_indices.append(np.asarray(idxs, dtype=np.int64))
            strata_names.append(cat)

    # Also include any custom category in small synthetic tests
    known = set(EVAL_CATEGORIES)
    extra_cats = sorted({r.category for r in rows_a if r.category not in known})
    for cat in extra_cats:
        idxs = [i for i, r in enumerate(rows_a) if r.category == cat]
        strata_indices.append(np.asarray(idxs, dtype=np.int64))
        strata_names.append(cat)

    # Pre-extract paired diff vectors for fast vectorized bootstrap
    diff_hit1 = np.asarray([rb.hit1 - ra.hit1 for ra, rb in zip(rows_a, rows_b, strict=True)], dtype=np.float64)
    diff_hit5 = np.asarray([rb.hit5 - ra.hit5 for ra, rb in zip(rows_a, rows_b, strict=True)], dtype=np.float64)
    diff_hit10 = np.asarray([rb.hit10 - ra.hit10 for ra, rb in zip(rows_a, rows_b, strict=True)], dtype=np.float64)
    diff_mrr10 = np.asarray([rb.mrr10 - ra.mrr10 for ra, rb in zip(rows_a, rows_b, strict=True)], dtype=np.float64)
    diff_ndcg10 = np.asarray([rb.ndcg10 - ra.ndcg10 for ra, rb in zip(rows_a, rows_b, strict=True)], dtype=np.float64)
    diff_dup5 = np.asarray([rb.dup5 - ra.dup5 for ra, rb in zip(rows_a, rows_b, strict=True)], dtype=np.float64)
    lat_a = np.asarray([ra.latency_ms for ra in rows_a], dtype=np.float64)
    lat_b = np.asarray([rb.latency_ms for rb in rows_b], dtype=np.float64)

    rng = np.random.Generator(np.random.PCG64(seed))

    # Draw stratified indices in batches to keep memory modest and speed fast (~0.2s for 10,000 resamples)
    boot_diffs: dict[str, np.ndarray] = {
        "recall_at_1": np.empty(n_resamples, dtype=np.float64),
        "recall_at_5": np.empty(n_resamples, dtype=np.float64),
        "recall_at_10": np.empty(n_resamples, dtype=np.float64),
        "mrr_at_10": np.empty(n_resamples, dtype=np.float64),
        "ndcg_at_10": np.empty(n_resamples, dtype=np.float64),
        "dup_at_5": np.empty(n_resamples, dtype=np.float64),
        "latency_p95_ms": np.empty(n_resamples, dtype=np.float64),
    }

    p95_pos = max(0, min(n - 1, math.ceil(0.95 * n) - 1))
    batch_size = 1000
    for start in range(0, n_resamples, batch_size):
        bsz = min(batch_size, n_resamples - start)
        parts = [
            s_idx[rng.integers(0, len(s_idx), size=(bsz, len(s_idx)))]
            for s_idx in strata_indices
        ]
        sample_idx = np.concatenate(parts, axis=1)  # shape (bsz, n)

        boot_diffs["recall_at_1"][start : start + bsz] = diff_hit1[sample_idx].mean(axis=1)
        boot_diffs["recall_at_5"][start : start + bsz] = diff_hit5[sample_idx].mean(axis=1)
        boot_diffs["recall_at_10"][start : start + bsz] = diff_hit10[sample_idx].mean(axis=1)
        boot_diffs["mrr_at_10"][start : start + bsz] = diff_mrr10[sample_idx].mean(axis=1)
        boot_diffs["ndcg_at_10"][start : start + bsz] = diff_ndcg10[sample_idx].mean(axis=1)
        boot_diffs["dup_at_5"][start : start + bsz] = diff_dup5[sample_idx].mean(axis=1)

        # Nearest-rank p95 latency diff per bootstrap sample
        la_s = np.partition(lat_a[sample_idx], p95_pos, axis=1)[:, p95_pos]
        lb_s = np.partition(lat_b[sample_idx], p95_pos, axis=1)[:, p95_pos]
        boot_diffs["latency_p95_ms"][start : start + bsz] = lb_s - la_s

    observed_diffs = {
        "recall_at_1": float(diff_hit1.mean()),
        "recall_at_5": float(diff_hit5.mean()),
        "recall_at_10": float(diff_hit10.mean()),
        "mrr_at_10": float(diff_mrr10.mean()),
        "ndcg_at_10": float(diff_ndcg10.mean()),
        "dup_at_5": float(diff_dup5.mean()),
        "latency_p95_ms": float(
            (nearest_rank_percentile(lat_b.tolist(), 95.0) or 0.0)
            - (nearest_rank_percentile(lat_a.tolist(), 95.0) or 0.0)
        ),
    }

    intervals: dict[str, dict[str, float]] = {}
    for metric_name, samples in boot_diffs.items():
        lo, hi = np.percentile(samples, [2.5, 97.5], method="linear")
        intervals[metric_name] = {
            "delta_b_minus_a": round(observed_diffs[metric_name], 6),
            "ci95_low": round(float(lo), 6),
            "ci95_high": round(float(hi), 6),
            "boot_std": round(float(np.std(samples, ddof=1)), 6),
        }

    return {
        "method": "stratified_paired_bootstrap",
        "rng": "PCG64",
        "seed": seed,
        "n_resamples": n_resamples,
        "strata": {name: int(len(idx)) for name, idx in zip(strata_names, strata_indices, strict=True)},
        "intervals": intervals,
    }


def run_statistical_inference(
    rows_a: list[QueryMetricRow],
    rows_b: list[QueryMetricRow],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Run full 4-test family (McNemar Hit@5/Hit@10 + Wilcoxon MRR@10/NDCG@10), Holm correction, Bootstrap CI, and primary Recall@5 decision."""
    hit5_a = [int(r.hit5) for r in rows_a]
    hit5_b = [int(r.hit5) for r in rows_b]
    hit10_a = [int(r.hit10) for r in rows_a]
    hit10_b = [int(r.hit10) for r in rows_b]
    mrr_a = [r.mrr10 for r in rows_a]
    mrr_b = [r.mrr10 for r in rows_b]
    ndcg_a = [r.ndcg10 for r in rows_a]
    ndcg_b = [r.ndcg10 for r in rows_b]

    mcnemar_hit5 = exact_mcnemar_test(hit5_a, hit5_b)
    mcnemar_hit10 = exact_mcnemar_test(hit10_a, hit10_b)
    wilcoxon_mrr10 = exact_wilcoxon_signed_rank(mrr_a, mrr_b)
    wilcoxon_ndcg10 = exact_wilcoxon_signed_rank(ndcg_a, ndcg_b)

    raw_family_p = {
        "hit_at_5": mcnemar_hit5["p_value"],
        "hit_at_10": mcnemar_hit10["p_value"],
        "mrr_at_10": wilcoxon_mrr10["p_value"],
        "ndcg_at_10": wilcoxon_ndcg10["p_value"],
    }
    holm = holm_bonferroni_adjust(raw_family_p, alpha=alpha)
    bootstrap = stratified_paired_bootstrap(rows_a, rows_b, n_resamples=n_resamples, seed=seed)

    # Pre-registered primary endpoint decision rule: Recall@5 (B - A)
    r5_ci = bootstrap["intervals"]["recall_at_5"]
    r5_delta = r5_ci["delta_b_minus_a"]
    r5_lo = r5_ci["ci95_low"]
    r5_hi = r5_ci["ci95_high"]
    r5_holm_p = holm["hit_at_5"]["holm_p"]

    if r5_delta > 0.0 and r5_lo > 0.0 and r5_holm_p < alpha:
        verdict = "significant_improvement"
    elif r5_delta < 0.0 and r5_hi < 0.0 and r5_holm_p < alpha:
        verdict = "significant_regression"
    else:
        verdict = "insufficient_evidence"

    return {
        "primary_metric": "recall_at_5",
        "alpha": alpha,
        "verdict": verdict,
        "primary_summary": {
            "delta_b_minus_a": r5_delta,
            "ci95_low": r5_lo,
            "ci95_high": r5_hi,
            "raw_p": holm["hit_at_5"]["raw_p"],
            "holm_p": r5_holm_p,
        },
        "tests": {
            "hit_at_5": {**mcnemar_hit5, "holm_p": holm["hit_at_5"]["holm_p"], "significant": holm["hit_at_5"]["significant_at_alpha"]},
            "hit_at_10": {**mcnemar_hit10, "holm_p": holm["hit_at_10"]["holm_p"], "significant": holm["hit_at_10"]["significant_at_alpha"]},
            "mrr_at_10": {**wilcoxon_mrr10, "holm_p": holm["mrr_at_10"]["holm_p"], "significant": holm["mrr_at_10"]["significant_at_alpha"]},
            "ndcg_at_10": {**wilcoxon_ndcg10, "holm_p": holm["ndcg_at_10"]["holm_p"], "significant": holm["ndcg_at_10"]["significant_at_alpha"]},
        },
        "holm_family": holm,
        "bootstrap": bootstrap,
    }
