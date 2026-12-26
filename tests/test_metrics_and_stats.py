"""Hand-calculated tests for all 6 retrieval metrics, McNemar exact, Wilcoxon exact DP, Holm, and Bootstrap."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom, wilcoxon

from corpus.eval.metrics import (
    QueryMetricRow,
    aggregate_metric_rows,
    compute_query_metrics,
    nearest_rank_percentile,
)
from corpus.eval.stats import (
    exact_mcnemar_test,
    exact_wilcoxon_signed_rank,
    holm_bonferroni_adjust,
    run_statistical_inference,
    stratified_paired_bootstrap,
)


def test_hand_calculated_six_metrics_edge_cases():
    # Case 1: target at rank 3, with duplicate target at rank 5 and duplicate non-target at rank 1,2
    # Top-5 entities: [eX, eX, eT, eY, eT] -> unique=3, m=5 -> Dup@5 = (5-3)/5 = 0.4
    # First hit rank r=3 (duplicate at rank 5 ignored): Hit@1=0, Hit@5=1, Hit@10=1, MRR@10=1/3, NDCG@10=1/log2(4)=0.5
    m1 = compute_query_metrics("q1", "technical_concept", "eT", ["eX", "eX", "eT", "eY", "eT", "eZ"], latency_ms=12.0)
    assert m1.first_rank == 3
    assert m1.hit1 == 0.0
    assert m1.hit5 == 1.0
    assert m1.hit10 == 1.0
    assert abs(m1.mrr10 - (1.0 / 3.0)) < 1e-12
    assert abs(m1.ndcg10 - 0.5) < 1e-12
    assert abs(m1.dup5 - 0.4) < 1e-12

    # Case 2: target at rank 11 (outside top 10) -> all hits 0, MRR=0, NDCG=0
    m2 = compute_query_metrics(
        "q2", "technical_concept", "eT", [f"e{i}" for i in range(10)] + ["eT"], latency_ms=20.0
    )
    assert m2.first_rank == 11
    assert m2.hit10 == 0.0
    assert m2.mrr10 == 0.0
    assert m2.ndcg10 == 0.0
    assert m2.dup5 == 0.0

    # Case 3: empty result -> Dup@5 = 0.0, is_empty=True
    m3 = compute_query_metrics("q3", "technical_concept", "eT", [], latency_ms=5.0)
    assert m3.first_rank is None
    assert m3.dup5 == 0.0
    assert m3.is_empty is True

    agg = aggregate_metric_rows([m1, m2, m3])
    assert agg["n_queries"] == 3
    assert abs(agg["empty_result_rate"] - (1.0 / 3.0)) < 1e-5
    assert nearest_rank_percentile([5.0, 12.0, 20.0], 95.0) == 20.0


def test_exact_mcnemar_test_all_cases():
    # Normal discordant case: b=2 (only A), c=12 (only B)
    hit_a = [1] * 20 + [1] * 2 + [0] * 12 + [0] * 6
    hit_b = [1] * 20 + [0] * 2 + [1] * 12 + [0] * 6
    res = exact_mcnemar_test(hit_a, hit_b)
    assert res["n_total"] == 40
    assert res["table"] == {"both_hit": 20, "only_a": 2, "only_b": 12, "both_miss": 6}
    expected_p = min(1.0, 2.0 * float(binom.cdf(2, 14, 0.5)))
    assert abs(res["p_value"] - expected_p) < 1e-12

    # All equal (no discordant pairs) -> p = 1.0
    eq = exact_mcnemar_test([1, 0, 1, 0], [1, 0, 1, 0])
    assert eq["discordant_pairs"] == 0
    assert eq["p_value"] == 1.0

    # One-sided (b=0, c=8) -> 2 * (0.5^8) = 2/256
    one = exact_mcnemar_test([0] * 8, [1] * 8)
    assert abs(one["p_value"] - (2.0 / 256.0)) < 1e-12


def test_exact_wilcoxon_signed_rank_dp_no_ties_ties_and_zeros():
    # 1. No ties -> must match scipy.stats.wilcoxon(method='exact') to ~1e-12
    a = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    b = np.array([0.25, 0.15, 0.62, 0.85, 0.50, 0.91, 0.68, 1.0])  # one zero diff at idx 4
    res = exact_wilcoxon_signed_rank(a, b)
    sp = wilcoxon(b - a, zero_method="wilcox", alternative="two-sided", method="exact")
    assert res["n_effective"] == 7
    assert abs(res["statistic"] - float(sp.statistic)) < 1e-9
    assert abs(res["p_value"] - float(sp.pvalue)) < 1e-12

    # 2. Ties present (all diffs = +0.5 except one -0.5):
    # n_eff = 5, all |diff| tied at rank 3.0 -> doubled ranks r2 = [6, 6, 6, 6, 6]
    # W+ = 12, W- = 3 -> stat = 3 (t_int = 6)
    # Exact subset sum P(W2 <= 6): subsets of size 0 (1) + size 1 (5) = 6 out of 32 -> two-sided = 12/32 = 0.375
    res_ties = exact_wilcoxon_signed_rank([0.0] * 5, [0.5, 0.5, 0.5, 0.5, -0.5])
    assert res_ties["w_plus"] == 12.0
    assert res_ties["w_minus"] == 3.0
    assert abs(res_ties["p_value"] - (12.0 / 32.0)) < 1e-12

    # 3. All zeros -> p = 1.0
    res_zero = exact_wilcoxon_signed_rank([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert res_zero["n_effective"] == 0
    assert res_zero["p_value"] == 1.0


def test_holm_bonferroni_and_stratified_bootstrap_reproducibility():
    holm = holm_bonferroni_adjust(
        {"t1": 0.005, "t2": 0.02, "t3": 0.04, "t4": 0.50},
        alpha=0.05,
    )
    assert abs(holm["t1"]["holm_p"] - 0.02) < 1e-12
    assert abs(holm["t2"]["holm_p"] - 0.06) < 1e-12
    assert abs(holm["t3"]["holm_p"] - 0.08) < 1e-12
    assert abs(holm["t4"]["holm_p"] - 0.50) < 1e-12
    assert holm["t1"]["significant_at_alpha"] is True
    assert holm["t2"]["significant_at_alpha"] is False

    # Construct 40-query paired data (10 per category) where B clearly outperforms A
    cats = [
        "technical_concept",
        "cross_version_near_dup",
        "noise_template_robustness",
        "fine_grained_comparison",
    ]
    rows_a, rows_b = [], []
    for ci, cat in enumerate(cats):
        for i in range(10):
            qid = f"Q_{ci}_{i}"
            # A misses most, B hits most
            ra = QueryMetricRow(qid, cat, None if i < 7 else 2, 0.0, 0.0 if i < 7 else 1.0, 0.0 if i < 7 else 1.0, 0.0 if i < 7 else 0.5, 0.0 if i < 7 else 1.0 / math.log2(3), 0.2, 10, False, 5.0)
            rb = QueryMetricRow(qid, cat, 1 if i < 9 else None, 1.0 if i < 9 else 0.0, 1.0 if i < 9 else 0.0, 1.0 if i < 9 else 0.0, 1.0 if i < 9 else 0.0, 1.0 if i < 9 else 0.0, 0.0, 10, False, 3.0)
            rows_a.append(ra)
            rows_b.append(rb)

    b1 = stratified_paired_bootstrap(rows_a, rows_b, n_resamples=1000, seed=2026)
    b2 = stratified_paired_bootstrap(rows_a, rows_b, n_resamples=1000, seed=2026)
    assert b1 == b2

    inf = run_statistical_inference(rows_a, rows_b, n_resamples=1000, seed=2026)
    assert inf["verdict"] == "significant_improvement"

    # Reversed (A > B) -> significant_regression
    inf_rev = run_statistical_inference(rows_b, rows_a, n_resamples=1000, seed=2026)
    assert inf_rev["verdict"] == "significant_regression"

    # Identical (A == B) -> insufficient_evidence (not a failure!)
    inf_eq = run_statistical_inference(rows_a, rows_a, n_resamples=500, seed=2026)
    assert inf_eq["verdict"] == "insufficient_evidence"
