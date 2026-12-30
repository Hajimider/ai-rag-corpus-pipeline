"""Fast CI-safe unit tests for governance trade-off analytics, provenance audit, and ops review queue."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from corpus.ops.governance_tradeoffs import (
    OPS_QUEUE_COLUMNS,
    SENSITIVITY_CSV_COLUMNS,
    run_synthetic_governance_tradeoffs,
    write_governance_deliverables,
)


def test_synthetic_governance_tradeoffs_determinism_and_structure():
    res1 = run_synthetic_governance_tradeoffs(n_base_docs=96, seed=2026)
    res2 = run_synthetic_governance_tradeoffs(n_base_docs=96, seed=2026)

    assert res1.scope == "synthetic_ci_fixture"
    assert res1.sensitivity_rows == res2.sensitivity_rows
    assert res1.stratum_audit_rows == res2.stratum_audit_rows
    assert res1.ops_review_queue == res2.ops_review_queue

    # Verify both dedup policies and chunk granularities are represented
    policies = {r["stratum_or_policy"] for r in res1.sensitivity_rows}
    granularities = {r["chunk_granularity"] for r in res1.sensitivity_rows}
    assert {
        "raw_no_dedup",
        "exact_dedup_only",
        "exact_plus_lsh_j0.95",
        "exact_plus_lsh_j0.85",
        "exact_plus_lsh_j0.80_prod",
        "exact_plus_lsh_j0.75_aggressive",
        "aggressive_svd_cosine_0.85_overdedup",
    }.issubset(policies)
    assert {"chunk_128w", "chunk_256w_default", "chunk_512w"} == granularities

    # Deduplication reduces retained docs and index footprint monotonically from raw -> prod -> over-dedup
    by_key = {(r["stratum_or_policy"], r["chunk_granularity"]): r for r in res1.sensitivity_rows}
    raw_row = by_key[("raw_no_dedup", "chunk_256w_default")]
    prod_row = by_key[("exact_plus_lsh_j0.80_prod", "chunk_256w_default")]
    fine_row = by_key[("exact_plus_lsh_j0.80_prod", "chunk_128w")]
    coarse_row = by_key[("exact_plus_lsh_j0.80_prod", "chunk_512w")]

    assert prod_row["retained_docs"] < raw_row["retained_docs"]
    assert prod_row["index_footprint_mb"] < raw_row["index_footprint_mb"]
    assert prod_row["dup_at_5"] <= raw_row["dup_at_5"]

    # Chunk granularity monotonicity: chunk_128w produces more chunks than chunk_256w_default > chunk_512w
    assert fine_row["retained_chunks"] > prod_row["retained_chunks"] > coarse_row["retained_chunks"]


def test_provenance_audit_leakage_guards_and_strata():
    res = run_synthetic_governance_tradeoffs(n_base_docs=96, seed=2026)
    prov = res.provenance_audit

    assert prov["total_queries"] == 24
    assert prov["unique_target_entities"] == 24
    assert prov["leakage_checks"]["all_passed"] is True
    assert prov["leakage_checks"]["overlap_8gram_violations"] == 0
    assert prov["leakage_checks"]["full_title_violations"] == 0
    assert prov["leakage_checks"]["arxiv_id_violations"] == 0
    assert "not_user_logs" in prov["provenance_source"]

    sections = {r["section"] for r in res.stratum_audit_rows}
    assert "stratum_audit_eval_category" in sections
    assert "stratum_audit_arxiv_subject" in sections


def test_write_governance_deliverables_csv_and_markdown_no_path_leaks(tmp_path: Path):
    res = run_synthetic_governance_tradeoffs(n_base_docs=96, seed=2026)
    sens_csv = tmp_path / "artifacts" / "governance_sensitivity_tradeoffs.csv"
    ops_csv = tmp_path / "artifacts" / "content_ops_review_queue_sample.csv"
    report_md = tmp_path / "reports" / "corpus_governance_tradeoff_report.md"

    write_governance_deliverables(
        result=res,
        sensitivity_csv_path=sens_csv,
        ops_queue_csv_path=ops_csv,
        report_md_path=report_md,
    )

    assert sens_csv.exists()
    assert ops_csv.exists()
    assert report_md.exists()

    # Validate sensitivity CSV schema
    with sens_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == SENSITIVITY_CSV_COLUMNS
        rows = list(reader)
        assert len(rows) == len(res.sensitivity_rows) + len(res.stratum_audit_rows)

    # Validate content-ops queue CSV schema and blank human-feedback columns
    with ops_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == OPS_QUEUE_COLUMNS
        ops_rows = list(reader)
        assert len(ops_rows) > 0
        for row in ops_rows:
            assert row["ops_reviewer_verdict"] == ""
            assert row["false_merge_flag"] == ""
            assert row["restore_to_index_flag"] == ""
            assert row["review_notes"] == ""

    # Validate Markdown report content and zero absolute path leaks
    md_text = report_md.read_text(encoding="utf-8")
    assert "TF-IDF" in md_text
    assert "TruncatedSVD" in md_text
    assert "NOT real production user query logs" in md_text
    # Ensure no Windows drive paths (e.g., C:\ or D:\) or /Users/ leaked into deliverables
    abs_path_re = re.compile(r"(?:[A-Za-z]:\\|/Users/|/home/)")
    for p in (sens_csv, ops_csv, report_md):
        assert not abs_path_re.search(p.read_text(encoding="utf-8")), f"Absolute path leak in {p.name}"
