"""Tests for ingestion schema-drift, demo generator, PII redaction, exact/near dedup, Q1-Q6, and chunking."""

from __future__ import annotations

from pathlib import Path

from corpus.config import sha256_canonical
from corpus.governance.chunking import chunk_document, reconstruct_from_chunks
from corpus.governance.dedup import (
    build_word_shingles,
    exact_jaccard_counts,
    passes_jaccard_threshold,
    run_deduplication,
)
from corpus.governance.normalize import (
    normalize_text,
    redact_pii,
    run_stage1_normalization,
)
from corpus.governance.quality import evaluate_doc_quality, run_stage3_quality
from corpus.ingest.demo_generator import generate_demo_corpus
from corpus.ingest.loader import RawRecord, load_arxiv_raw_csvs, parse_subjects_safely


def _make_raw(
    idx: int,
    title: str,
    abstract: str,
    source_name: str = "src_a.csv",
    subjects: list[str] | None = None,
) -> RawRecord:
    subjs = subjects or ["cs.LG"]
    raw_sha = sha256_canonical([title, abstract, repr(subjs)])
    srid = f"{source_name}::{idx:06d}::{raw_sha[:8]}"
    return RawRecord(
        source_name=source_name,
        source_row_id=srid,
        doc_id=f"doc:{idx:06d}",
        canonical_doc_id=f"ent:{idx:06d}",
        row_index=idx,
        title=title,
        abstract=abstract,
        subjects=subjs,
        raw_row_sha256=raw_sha,
    )


def test_demo_generator_ground_truth_and_determinism():
    res1 = generate_demo_corpus(seed=2026)
    res2 = generate_demo_corpus(seed=2026)
    assert res1.total_loaded_rows == 4000
    assert res1.ground_truth["counts"] == {
        "total": 4000,
        "base": 2800,
        "exact_dup": 400,
        "near_dup": 400,
        "low_quality_short": 100,
        "low_quality_gibberish": 100,
        "low_quality_high_rep": 100,
        "synthetic_pii": 100,
    }
    assert [r.doc_id for r in res1.records] == [r.doc_id for r in res2.records]
    assert [r.raw_row_sha256 for r in res1.records] == [r.raw_row_sha256 for r in res2.records]


def test_csv_schema_drift_and_safe_subjects(tmp_path: Path):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "arxiv_data.csv").write_text(
        'titles,summaries,terms\n'
        '"Paper A","First line\nsecond line abstract.","[\'cs.LG\', \'stat.ML\']"\n'
        '"Paper B","","[\'cs.CV\']"\n',
        encoding="utf-8",
    )
    (raw_dir / "arxiv_data_210930-054931.csv").write_text(
        'terms,titles,abstracts\n'
        '"[\'cs.CL\']","Paper C","Abstract from second schema with abstracts column."\n',
        encoding="utf-8",
    )

    ing = load_arxiv_raw_csvs(raw_dir, project_root=tmp_path)
    assert ing.total_parsed_rows == 3
    assert len(ing.records) == 3
    assert ing.sources[0].field_mapping["abstract"] == "summaries"
    assert ing.sources[1].field_mapping["abstract"] == "abstracts"
    assert ing.records[0].subjects == ["cs.LG", "stat.ML"]
    # Missing abstract still enters Raw
    assert ing.records[1].abstract == ""
    # Safe subject parser rejects unsafe expressions gracefully
    assert parse_subjects_safely("['cs.AI', 'cs.LG']") == ["cs.AI", "cs.LG"]
    assert parse_subjects_safely("__import__('os').system('echo hi')") == ["__import__('os').system('echo hi')"]


def test_pii_redaction_priority_and_academic_false_positive_guards():
    text = (
        "Visit https://lab.example.org/code?u=user@example.org or www.demo-site.org/path. "
        "Email alice.smith@univ.edu or call +1-555-234-5678 and (415) 555-0199. "
        "Benchmarked during 2019-2023 on arXiv:2109.05493v2 with pi=3.14159265 and range 1000 - 2000 - 3000."
    )
    res = redact_pii(text)
    assert res.url_hits == 2
    assert res.email_hits == 1  # email embedded in URL must not double-count due to URL priority
    assert res.phone_hits == 2
    assert "[REDACTED_URL]" in res.text
    assert "[REDACTED_EMAIL]" in res.text
    assert "[REDACTED_PHONE]" in res.text
    assert "alice.smith@univ.edu" not in res.text
    assert "+1-555-234-5678" not in res.text
    # False-positive guards: academic years, arXiv ID, decimal, and math subtraction stay intact!
    assert "2019-2023" in res.text
    assert "arXiv:2109.05493v2" in res.text
    assert "3.14159265" in res.text
    assert "1000 - 2000 - 3000" in res.text


def test_stage1_html_latex_printable_and_language():
    raw = (
        "<script>alert(1);</script><style>body{display:none;}</style>"
        "<p>We study \\textbf{contrastive} learning with \\emph{exact} bounds $x \\leq y$.</p>"
        "<p>Second paragraph &amp; analysis.</p>"
    )
    cleaned = normalize_text(raw, preserve_paragraphs=True)
    assert "alert" not in cleaned
    assert "display:none" not in cleaned
    assert "contrastive learning with exact bounds" in cleaned
    assert "<=" in cleaned
    assert "\n\n" in cleaned
    assert "& analysis." in cleaned

    recs = [
        _make_raw(0, "Good", "This is a clean English scientific abstract covering neural optimization and convergence." * 2),
        _make_raw(1, "Empty", "   "),
        _make_raw(2, "BadPrint", "abc\x00\x01\x02\x03\x04\x05\x06def" * 10),
        _make_raw(3, "NonLatin", "这是一个完全使用中文撰写的测试文档，没有足够的拉丁字母内容。" * 5),
    ]
    st1 = run_stage1_normalization(recs)
    assert st1.stats["output_docs"] == 1
    assert st1.stats["reject_reasons"]["empty_body"] == 1
    assert st1.stats["reject_reasons"]["low_printable_ratio"] == 1
    assert st1.stats["reject_reasons"]["non_latin_language"] == 1


def test_exact_dedup_priority_and_jaccard_080_boundary():
    assert passes_jaccard_threshold(4, 5) is True  # J = 0.80 exactly -> accept
    assert passes_jaccard_threshold(80, 100) is True
    assert passes_jaccard_threshold(79, 100) is False  # J = 0.79 -> reject
    assert passes_jaccard_threshold(0, 0) is False

    body = "Deterministic neural architecture search under strict computational constraints improves stability across tasks."
    r1 = _make_raw(1, "T1", body, source_name="src_b.csv")
    r2 = _make_raw(2, "T1", body.upper(), source_name="src_a.csv")  # casefold identical, smaller source_row_id
    st1 = run_stage1_normalization([r1, r2])
    dedup = run_deduplication(st1.passed_docs, seed=2026, run_exhaustive_audit=False)
    assert len(dedup.representatives) == 1
    assert dedup.representatives[0].record.source_row_id == r2.source_row_id


def test_near_dedup_no_transitive_chaining():
    """Verify A≈B (J>=0.80) and B≈C (J>=0.80) with J(A,C)<0.80 does NOT merge C into A's cluster."""
    # Construct 100 unique words w0..w99 -> 96 5-gram shingles
    # Doc A: base 100 words (priority 1 via source_row_id 'a_...')
    # Doc B: replaces word 0 and word 99 -> affects 2 shingles => J(A,B) = 94/98 = 0.959 >= 0.80
    # Wait: to get J(A,B)>=0.80, J(B,C)>=0.80, and J(A,C)<0.80:
    # Let base have 60 unique words (56 5-grams).
    # Modify 2 interior positions spaced apart so each edit invalidates 5 shingles:
    # A = base
    # B = modify positions 10 -> 5 shingles changed: inter(A,B)=51, union(A,B)=61, J=0.836 >= 0.80
    # C = modify positions 10 AND 30 -> vs B: inter(B,C)=51, union(B,C)=61, J=0.836 >= 0.80
    #                                   vs A: inter(A,C)=46, union(A,C)=66, J=0.697 < 0.80!
    base = [f"tok{i:03d}" for i in range(60)]
    words_a = list(base)
    words_b = list(base)
    words_b[10] = "changedb"
    words_c = list(words_b)
    words_c[30] = "changedc"

    sa = build_word_shingles(words_a)
    sb = build_word_shingles(words_b)
    sc = build_word_shingles(words_c)
    i_ab, u_ab, _ = exact_jaccard_counts(sa, sb)
    i_bc, u_bc, _ = exact_jaccard_counts(sb, sc)
    i_ac, u_ac, _ = exact_jaccard_counts(sa, sc)
    assert passes_jaccard_threshold(i_ab, u_ab) is True
    assert passes_jaccard_threshold(i_bc, u_bc) is True
    assert passes_jaccard_threshold(i_ac, u_ac) is False

    rec_a = _make_raw(1, "Doc A", " ".join(words_a), source_name="a_first.csv")
    rec_b = _make_raw(2, "Doc B", " ".join(words_b), source_name="b_second.csv")
    rec_c = _make_raw(3, "Doc C", " ".join(words_c), source_name="c_third.csv")

    st1 = run_stage1_normalization([rec_a, rec_b, rec_c])
    dedup = run_deduplication(st1.passed_docs, seed=2026, run_exhaustive_audit=False)

    # A and B merge into A's cluster; C MUST remain a separate cluster (no transitive chaining!)
    assert dedup.doc_to_rep[rec_b.doc_id] == rec_a.doc_id
    assert dedup.doc_to_rep[rec_c.doc_id] == rec_c.doc_id
    assert dedup.doc_to_cluster[rec_a.doc_id] != dedup.doc_to_cluster[rec_c.doc_id]
    assert len(dedup.representatives) == 2


def test_stage3_quality_q1_to_q6_and_conservation():
    # Good doc
    good_text = " ".join(f"word{i}" for i in range(45)) + "."
    assert evaluate_doc_quality("g", good_text).passed is True

    # Q1 fail: < 120 chars
    q1_ev = evaluate_doc_quality("q1", "short text only")
    assert q1_ev.primary_fail_rule == "Q1"

    # Q2 fail: >= 120 chars but < 30 words
    q2_ev = evaluate_doc_quality("q2", " ".join(["supercalifragilistic"] * 10))
    assert q2_ev.primary_fail_rule == "Q2"

    # Q3 fail: alnum < 0.60 while passing Q1/Q2
    q3_text = (" ".join(f"word{i}" for i in range(35))) + (" " + "!@#$%^&*()" * 30)
    q3_ev = evaluate_doc_quality("q3", q3_text)
    assert q3_ev.primary_fail_rule == "Q3"

    # Q4 fail: 3-gram repetition > 0.30
    q4_text = " ".join(["alpha beta gamma delta"] * 12)
    q4_ev = evaluate_doc_quality("q4", q4_text)
    assert q4_ev.primary_fail_rule == "Q4"

    # Q5 fail: punct/symbol > 0.35 while alnum >= 0.60 (e.g., 62% alnum + 38% punct)
    q5_words = " ".join(f"w{i:02d}x" for i in range(40))  # 160 alnum chars
    q5_punct = "!" * 98  # 98 / (160 + 98) = 0.3798 > 0.35, alnum = 160/258 = 0.620 >= 0.60
    q5_ev = evaluate_doc_quality("q5", f"{q5_words} {q5_punct}")
    assert q5_ev.primary_fail_rule == "Q5"

    # Q6 fail: footer template in final paragraph covering >= 20%
    body_para = " ".join(f"term{i:02d}" for i in range(35)) + "."
    footer_para = (
        "Copyright 2025 All Rights Reserved. Subscribe to our weekly newsletter "
        "and click here to download the full PDF archive immediately from our portal."
    )
    q6_ev = evaluate_doc_quality("q6", f"{body_para}\n\n{footer_para}")
    assert q6_ev.primary_fail_rule == "Q6"
    # Footer < 20% coverage passes Q6
    long_body = " ".join(f"scientificterm{i:02d}" for i in range(60)) + "."
    assert evaluate_doc_quality("q6_ok", f"{long_body}\n\n{footer_para}").passed is True

    recs = [
        _make_raw(0, "G", good_text),
        _make_raw(1, "Q1", "short text only"),
        _make_raw(2, "Q2", " ".join(["supercalifragilistic"] * 10)),
        _make_raw(3, "Q4", q4_text),
        _make_raw(4, "Q6", f"{body_para}\n\n{footer_para}"),
    ]
    st1 = run_stage1_normalization(recs)
    st3 = run_stage3_quality(st1.passed_docs)
    assert sum(st3.stats["exclusive_primary_drops"].values()) == st3.stats["dropped_docs"]
    assert st3.stats["output_docs"] == 1
    assert st3.stats["quantiles_before"]["Q1_char_len"]["p50"] is not None


def test_stage4_chunking_lossless_reconstruction_and_boundaries():
    # Case 1: multi-paragraph text exceeding 900 chars
    p1 = "Paragraph one explains optimization stability. " * 14
    p2 = "Paragraph two introduces sparse projection bounds. " * 14
    p3 = "Paragraph three summarizes empirical ablation gains. " * 14
    body_paras = f"{p1.strip()}\n\n{p2.strip()}\n\n{p3.strip()}"
    chunks = chunk_document("v2_curated", "doc:1", "ent:1", "Title", body_paras)
    assert len(chunks) >= 2
    assert all(chunks[i].char_start < chunks[i + 1].char_start for i in range(len(chunks) - 1))
    assert reconstruct_from_chunks(chunks) == body_paras

    # Case 2: unpunctuated long string forcing hard cut, still lossless!
    long_hard = "a" * 2150
    hard_chunks = chunk_document("v1_raw", "doc:2", "ent:2", "Hard", long_hard)
    assert any(c.hard_cut for c in hard_chunks)
    assert reconstruct_from_chunks(hard_chunks) == long_hard

    # Case 3: empty body -> zero chunks (non-indexable)
    assert chunk_document("v1_raw", "doc:3", "ent:3", "Empty", "   ") == []
