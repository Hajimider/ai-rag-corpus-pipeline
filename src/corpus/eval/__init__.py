"""Evaluation package: frozen 240-query builder, retrieval metrics, exact stats, paired runner, and benchmark."""

from corpus.eval.benchmark import run_benchmark
from corpus.eval.metrics import (
    QueryMetricRow,
    aggregate_metric_rows,
    compute_query_metrics,
    nearest_rank_percentile,
)
from corpus.eval.query_set import (
    EvalQuery,
    FrozenQuerySet,
    build_frozen_query_set,
    has_ngram_overlap,
    validate_query_set_integrity,
)
from corpus.eval.runner import run_paired_evaluation
from corpus.eval.stats import (
    exact_mcnemar_test,
    exact_wilcoxon_signed_rank,
    holm_bonferroni_adjust,
    run_statistical_inference,
    stratified_paired_bootstrap,
)

__all__ = [
    "EvalQuery",
    "FrozenQuerySet",
    "QueryMetricRow",
    "aggregate_metric_rows",
    "build_frozen_query_set",
    "compute_query_metrics",
    "exact_mcnemar_test",
    "exact_wilcoxon_signed_rank",
    "has_ngram_overlap",
    "holm_bonferroni_adjust",
    "nearest_rank_percentile",
    "run_benchmark",
    "run_paired_evaluation",
    "run_statistical_inference",
    "stratified_paired_bootstrap",
    "validate_query_set_integrity",
]
