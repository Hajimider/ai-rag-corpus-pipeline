"""Tests for 240-query unique entity isolation, zero 8-gram leakage, and paired A/B evaluation."""

from __future__ import annotations

from corpus.config import EVAL_CATEGORIES
from corpus.eval.query_set import has_ngram_overlap, validate_query_set_integrity
from corpus.eval.runner import run_paired_evaluation


def test_queryset_240_unique_entities_and_zero_leakage(demo_ingest, demo_queryset):
    assert len(demo_queryset.queries) == 240
    assert len(demo_queryset.target_canonical_ids) == 240
    for cat in EVAL_CATEGORIES:
        assert demo_queryset.category_counts[cat] == 60

    report = validate_query_set_integrity(demo_queryset.queries, demo_ingest.records)
    assert report["overlap_8gram_violations"] == 0
    assert report["full_title_violations"] == 0
    assert report["arxiv_id_violations"] == 0

    # Sanity check that has_ngram_overlap catches an actual 8-gram leak
    src = "One two three four five six seven eight nine ten."
    assert has_ngram_overlap("Prefix one two three four five six seven eight suffix", [src], n=8) is True
    assert has_ngram_overlap("Prefix one two three four five six seven suffix", [src], n=8) is False


def test_eval_entities_isolated_from_model_training_and_paired_eval(demo_pipeline_bundle):
    embedder = demo_pipeline_bundle["embedder"]
    qset = demo_pipeline_bundle["queryset"]
    gov = demo_pipeline_bundle["gov"]
    # Training entity count must not exceed total unique raw entities minus 240 eval entities
    unique_raw_non_empty = {
        nd.record.canonical_doc_id for nd in gov.raw_docs if nd.redacted_raw_abstract.strip()
    }
    assert embedder.train_doc_count <= len(unique_raw_non_empty - qset.target_canonical_ids)

    # Run full paired evaluation on demo bundle (fast bootstrap count for unit test speed)
    report = run_paired_evaluation(
        engine=demo_pipeline_bundle["engine"],
        query_set=qset,
        index_result=demo_pipeline_bundle["index_result"],
        store=demo_pipeline_bundle["store"],
        n_resamples=500,
        seed=2026,
    )
    assert report["status"] == "completed"
    assert report["query_set_summary"]["total_queries"] == 240
    assert report["query_set_summary"]["unique_entities"] == 240

    prim = report["primary_experiment"]
    assert prim["role"] == "primary_experiment"
    assert prim["overall"]["n_queries"] == 240
    # Verify 2x2 McNemar contingency table sums strictly to 240
    tbl5 = prim["statistics"]["tests"]["hit_at_5"]["table"]
    tbl10 = prim["statistics"]["tests"]["hit_at_10"]["table"]
    assert sum(tbl5.values()) == 240
    assert sum(tbl10.values()) == 240
    assert prim["statistics"]["verdict"] in {
        "significant_improvement",
        "significant_regression",
        "insufficient_evidence",
    }
    assert "dense" in report["diagnostics"]
    assert "bm25" in report["diagnostics"]
    assert report["index_cost"]["volume_compression_ratio"] > 0.0
