"""Retrieval quality, duplication, index volume, and latency scoring metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class QueryMetricRow:
    query_id: str
    category: str
    first_rank: int | None  # 1-indexed first hit rank, or None if unretrieved (inf)
    hit1: float
    hit5: float
    hit10: float
    mrr10: float
    ndcg10: float
    dup5: float
    returned_count: int
    is_empty: bool
    latency_ms: float


def nearest_rank_percentile(values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile (e.g., percentile=95 -> sorted[ceil(0.95*n)-1])."""
    if not values:
        return None
    if not (0.0 < percentile <= 100.0):
        raise ValueError("percentile must be in (0, 100].")
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((percentile / 100.0) * len(ordered)) - 1))
    return float(ordered[idx])


def compute_query_metrics(
    query_id: str,
    category: str,
    target_canonical_doc_id: str,
    returned_canonical_ids: list[str],
    latency_ms: float = 0.0,
) -> QueryMetricRow:
    """Compute Recall@1/5/10, MRR@10, NDCG@10, and Dup@5 for a single query ranking.

    Rules from architecture contract:
    - Find first 1-indexed rank r where returned_canonical_ids[r-1] == target_canonical_doc_id.
      Duplicate hits do NOT count twice. Missing -> inf (None).
    - Hit@k = 1[r <= k] for k in {1, 5, 10}.
    - MRR@10 = 1/r if r <= 10 else 0.
    - NDCG@10 = 1/log2(r + 1) if r <= 10 else 0.
    - Dup@5: m = min(5, len(returned)); if m == 0 -> 0.0; else (m - unique_entities_in_top_m) / m.
    """
    first_rank: int | None = None
    for idx, cid in enumerate(returned_canonical_ids, start=1):
        if cid == target_canonical_doc_id:
            first_rank = idx
            break

    hit1 = 1.0 if (first_rank is not None and first_rank <= 1) else 0.0
    hit5 = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
    hit10 = 1.0 if (first_rank is not None and first_rank <= 10) else 0.0
    mrr10 = (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0
    ndcg10 = (1.0 / math.log2(first_rank + 1.0)) if (first_rank is not None and first_rank <= 10) else 0.0

    m = min(5, len(returned_canonical_ids))
    if m == 0:
        dup5 = 0.0
    else:
        unique_entities = len(set(returned_canonical_ids[:m]))
        dup5 = (m - unique_entities) / m

    return QueryMetricRow(
        query_id=query_id,
        category=category,
        first_rank=first_rank,
        hit1=hit1,
        hit5=hit5,
        hit10=hit10,
        mrr10=mrr10,
        ndcg10=ndcg10,
        dup5=dup5,
        returned_count=len(returned_canonical_ids),
        is_empty=(len(returned_canonical_ids) == 0),
        latency_ms=float(latency_ms),
    )


def aggregate_metric_rows(rows: list[QueryMetricRow]) -> dict[str, Any]:
    """Macro-average retrieval quality metrics, empty rate, avg returned, and nearest-rank latency p50/p95."""
    n = len(rows)
    if n == 0:
        return {
            "n_queries": 0,
            "recall_at_1": None,
            "recall_at_5": None,
            "recall_at_10": None,
            "mrr_at_10": None,
            "ndcg_at_10": None,
            "dup_at_5": None,
            "empty_result_rate": None,
            "avg_returned": None,
            "latency_p50_ms": None,
            "latency_p95_ms": None,
        }

    latencies = [r.latency_ms for r in rows]
    p50 = nearest_rank_percentile(latencies, 50.0)
    p95 = nearest_rank_percentile(latencies, 95.0)

    return {
        "n_queries": n,
        "recall_at_1": round(sum(r.hit1 for r in rows) / n, 6),
        "recall_at_5": round(sum(r.hit5 for r in rows) / n, 6),
        "recall_at_10": round(sum(r.hit10 for r in rows) / n, 6),
        "mrr_at_10": round(sum(r.mrr10 for r in rows) / n, 6),
        "ndcg_at_10": round(sum(r.ndcg10 for r in rows) / n, 6),
        "dup_at_5": round(sum(r.dup5 for r in rows) / n, 6),
        "empty_result_rate": round(sum(1 for r in rows if r.is_empty) / n, 6),
        "avg_returned": round(sum(r.returned_count for r in rows) / n, 4),
        "latency_p50_ms": round(p50, 4) if p50 is not None else None,
        "latency_p95_ms": round(p95, 4) if p95 is not None else None,
    }
