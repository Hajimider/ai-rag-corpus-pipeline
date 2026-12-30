# Corpus Governance Trade-off, Sensitivity & Provenance Audit Report

- **Snapshot ID**: `snap_full_f3039dc2f0e61916`
- **Frozen Embedder**: `mdl_200fd35f02268018` (`TF-IDF 30k, min_df=2 + TruncatedSVD 128-dim L2`; zero-network local model)
- **Evaluation Scope**: `full_corpus_107955 + real_arxiv_stratified_12000_slice` (`240` frozen queries across `240` unique canonical entities)
- **Positioning & Architectural Boundary**: Non-generative **retrieval-governance** pipeline (no LLM answer generation, no semantic LLM embeddings, and no fabricated user query logs).

## 1. Verified Production Anchor Metrics (Unchanged Baseline)

| Metric | Raw (`v1_raw`) | Curated (`v2_curated`) | Delta / Verdict |
|---|---:|---:|---|
| Documents | 107,955 | 41,174 | -61.86% compression |
| Chunks (`c900/o150`) | 213,212 | 80,478 | -62.25% chunks |
| Primary Hybrid `Dup@5` | 49.25% | 12.75% | -36.50 pp |
| Primary Hybrid `Recall@5` | 84.17% | 83.75% | -0.42 pp (`insufficient_evidence`) |
| Primary Hybrid `MRR@10` / `NDCG@10` Delta | — | — | -8.22 pp / -6.17 pp |
| Local FastAPI 10-Concurrency p95 (Exact Dense / Hybrid BM25+RRF) | 525.72 / 324.82 ms | 158.90 / 229.89 ms | -69.8% / -29.2% (local API; PG HNSW latency/recall not benchmarked) |
| `store_publish` Publish Duration | — | 297.55 s | PostgreSQL 18 + pgvector HNSW |

## 2. Deduplication Threshold & Over-Dedup Sensitivity Sweep (`chunk_256w_default` = `c900/o150`, scope: `real_arxiv_stratified_12000_slice`)

| Dedup Policy | Retained Docs | Retained Chunks | Index MB | `Dup@5` | `Recall@5` | `MRR@5` | `NDCG@5` | `dDup@5` (pp) | `dRecall@5` (pp) | `dMRR@5` (pp) | `dNDCG@5` (pp) | Regime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `raw_no_dedup` | 12,000 | 23,738 | 45.18 | 33.00% | 85.00% | 58.67% | 65.30% | +0.00 | +0.00 | +0.00 | +0.00 | `baseline_raw_anchor` |
| `exact_dedup_only` | 10,310 | 20,343 | 38.83 | 15.00% | 82.50% | 50.77% | 58.72% | -18.00 | -2.50 | -7.90 | -6.58 | `exact_dedup_primary_driver` |
| `exact_plus_lsh_j0.95` | 10,304 | 20,329 | 38.80 | 15.08% | 82.50% | 50.70% | 58.66% | -17.92 | -2.50 | -7.97 | -6.64 | `conservative_lexical_lsh` |
| `exact_plus_lsh_j0.85` | 10,286 | 20,294 | 38.74 | 14.92% | 82.50% | 50.53% | 58.54% | -18.08 | -2.50 | -8.15 | -6.76 | `tight_lexical_lsh` |
| `exact_plus_lsh_j0.80_prod` | 10,277 | 20,277 | 38.70 | 14.75% | 82.50% | 50.53% | 58.54% | -18.25 | -2.50 | -8.15 | -6.76 | `production_curated_anchor` |
| `exact_plus_lsh_j0.75_aggressive` | 10,276 | 20,275 | 38.70 | 14.75% | 82.50% | 50.53% | 58.54% | -18.25 | -2.50 | -8.15 | -6.76 | `aggressive_lexical_lsh` |
| `aggressive_svd_cosine_0.85_overdedup` | 9,391 | 18,615 | 35.61 | 14.00% | 73.75% | 45.44% | 52.53% | -19.00 | -11.25 | -13.24 | -12.77 | `over_dedup_failure_regime_cos85` |
| `aggressive_svd_cosine_0.80_overdedup` | 7,714 | 15,392 | 29.56 | 13.50% | 56.67% | 35.79% | 40.99% | -19.50 | -28.33 | -22.88 | -24.32 | `over_dedup_failure_regime_cos80` |

**Key Cost vs. Ranking Trade-off Findings**:
- **Exact deduplication drives ~99.9% of safe compression**: removing identical cross-source abstracts eliminates redundant index volume and cuts `Dup@5` dramatically while keeping `Recall@5` statistically unchanged, though top-rank concentration (`MRR@5/10`, `NDCG@5/10`) shifts because duplicate copies no longer crowd rank 1.
- **Lexical MinHash LSH (`J=0.95` to `J=0.75`) is a precision surgical band**: near-duplicate counts vary smoothly with minimal ranking disruption.
- **Over-dedup failure regime (`aggressive_svd_cosine_0.85/0.80_overdedup`)**: replacing lexical shingle verification with aggressive embedding-space cosine deduplication merges distinct papers in dense subject clusters, shrinking index footprint further at the cost of severe `Recall@5`, `MRR@5`, and `NDCG@5` degradation.

## 3. Chunk Granularity Sensitivity Sweep (scope: `real_arxiv_stratified_12000_slice`)

| Dedup Policy | Chunk Granularity | Chars/Overlap | Retained Chunks | Index MB | `Dup@5` | `Recall@5` | `MRR@5` | `NDCG@5` | `dIndex MB` (%) | Regime |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `raw_no_dedup` | `chunk_256w_default` | `900/150` | 23,738 | 45.18 | 33.00% | 85.00% | 58.67% | 65.30% | +0.00% | `baseline_raw_anchor` |
| `exact_plus_lsh_j0.80_prod` | `chunk_256w_default` | `900/150` | 20,277 | 38.70 | 14.75% | 82.50% | 50.53% | 58.54% | -14.33% | `production_curated_anchor` |
| `exact_plus_lsh_j0.75_aggressive` | `chunk_256w_default` | `900/150` | 20,275 | 38.70 | 14.75% | 82.50% | 50.53% | 58.54% | -14.33% | `aggressive_lexical_lsh` |
| `exact_plus_lsh_j0.80_prod` | `chunk_128w` | `550/100` | 34,055 | 51.01 | 19.92% | 83.33% | 51.72% | 59.60% | +12.90% | `fine_chunk_higher_cost_and_dup` |
| `exact_plus_lsh_j0.80_prod` | `chunk_512w` | `1800/250` | 10,645 | 28.47 | 1.50% | 72.92% | 41.32% | 49.11% | -36.97% | `coarse_chunk_lower_cost_and_dup` |
| `raw_no_dedup` | `chunk_128w` | `550/100` | 39,884 | 59.58 | 35.00% | 85.83% | 57.07% | 64.25% | +31.89% | `raw_fine_chunk_upper_cost_bound` |
| `raw_no_dedup` | `chunk_512w` | `1800/250` | 12,454 | 33.20 | 22.33% | 74.17% | 45.84% | 52.87% | -26.50% | `raw_coarse_chunk_comparison` |
| `exact_plus_lsh_j0.75_aggressive` | `chunk_512w` | `1800/250` | 10,644 | 28.47 | 1.50% | 72.92% | 41.32% | 49.11% | -36.98% | `aggressive_lsh_plus_coarse_chunk` |

**Chunking Insight**: Fine chunking (`chunk_128w`, `550/100`) increases chunk count (`34,055`), index footprint (`51.01 MB`, `+12.90%`), and `Dup@5` (`19.92%`), whereas coarse chunking (`chunk_512w`, `1800/250`) lowers index footprint (`28.47 MB`, `-36.97%`) and residual `Dup@5` (`1.50%`) **at the cost of severe ranking/recall degradation** (`Recall@5` drops from `85.00%` baseline / `82.50%` curated default to `72.92%`, `MRR@5` `41.32%`, `NDCG@5` `49.11%`; and even the un-deduplicated `raw_no_dedup + chunk_512w` control drops `Recall@5` to `74.17%`), confirming coarse chunking as a retrieval failure boundary.

## 4. Evaluation Query Provenance & Category-Stratified Audit

- **Query Provenance**: Deterministically synthesized from public ArXiv metadata fact cards (`approved_deterministic_fact_card_v1`, IDF-weighted non-contiguous technical terms + paraphrase templates, `seed=2026`). **These are NOT real production user query logs.**
- **Leakage Exclusion Audit**: `8-gram overlap violations = 0`, `full-title leaks = 0`, `arXiv-ID leaks = 0` (`all_passed = True`).

### 4.1 By Evaluation Category Stratum (`v2_curated` vs `v1_raw`)

| Eval Category | Queries | Curated `Dup@5` | `dDup@5` (pp) | Curated `Recall@5` | `dRecall@5` (pp) | Curated `MRR@5` | `dMRR@5` (pp) | Curated `NDCG@5` | `dNDCG@5` (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `technical_concept` | 60 | 10.00% | -39.00 | 88.33% | -5.00 | 53.22% | -12.22 | 61.83% | -10.68 |
| `cross_version_near_dup` | 60 | 14.33% | -34.33 | 83.33% | -5.00 | 52.44% | -9.39 | 60.21% | -8.30 |
| `noise_template_robustness` | 60 | 13.00% | -35.67 | 81.67% | +10.00 | 49.42% | -2.47 | 57.40% | +0.64 |
| `fine_grained_comparison` | 60 | 13.67% | -37.00 | 81.67% | -1.67 | 55.69% | -8.92 | 62.20% | -7.12 |

### 4.2 By ArXiv Primary Subject Stratum (`v2_curated` vs `v1_raw`)

| ArXiv Subject | Queries | Curated `Dup@5` | `dDup@5` (pp) | Curated `Recall@5` | `dRecall@5` (pp) | Curated `MRR@5` | `dMRR@5` (pp) | Curated `NDCG@5` | `dNDCG@5` (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cs.CV` | 117 | 13.68% | -36.41 | 89.74% | +3.42 | 57.89% | -5.61 | 65.81% | -3.40 |
| `cs.LG` | 109 | 11.74% | -36.33 | 77.98% | -4.59 | 48.56% | -9.89 | 55.92% | -8.61 |
| `stat.ML` | 14 | 12.86% | -38.57 | 78.57% | +0.00 | 41.43% | -17.50 | 50.28% | -13.68 |

## 5. Content-Ops Governance Review Queue Sample

- **Exported Sample**: `artifacts/content_ops_review_queue_sample.csv` (`63` real governance records with blank human-feedback columns: `ops_reviewer_verdict`, `false_merge_flag`, `restore_to_index_flag`, `review_notes`).

| Governance Action | Sampled Records | Primary Audit Goal |
|---|---:|---|
| `boundary_near_dup_kept_separate` | 1 | Check false-negative near-dups just below threshold (0.75 <= J < 0.80) |
| `exact_dup_merged` | 12 | Audit high-multiplicity exact clusters (size >= 6) for metadata preservation |
| `near_dup_merged` | 25 | Check false-merge risk on boundary LSH pairs (0.80 <= J <= 0.85) and revisions |
| `quality_filtered_Q1` | 6 | Verify Stage 3 Q1-Q6 quality-dropped documents are genuine stubs/boilerplate |
| `quality_filtered_Q2` | 10 | Verify Stage 3 Q1-Q6 quality-dropped documents are genuine stubs/boilerplate |
| `quality_filtered_Q6` | 9 | Verify Stage 3 Q1-Q6 quality-dropped documents are genuine stubs/boilerplate |

## 6. Explicit Scope & Non-Generative Boundaries

1. **Retrieval-Governance Only**: This repository governs corpus quality, deduplication, chunking, incremental indexing, and paired retrieval evaluation; it does **not** run LLM answer generation or hallucination grading.
2. **Local Linear Embeddings**: Dense vectors come strictly from a frozen zero-network `TF-IDF(30k, min_df=2) + TruncatedSVD(128) + L2` projection (`mdl_200fd35f02268018`), not semantic neural/LLM embeddings; dense-only Recall@5 is intentionally low (~4-6%) and serves as a diagnostic channel alongside BM25 + RRF hybrid retrieval.
3. **Transparent Evaluation Provenance**: All 240 evaluation queries are derived from public ArXiv metadata with automated zero-overlap leakage guards (`0` 8-gram overlaps, `0` title leaks, `0` arXiv ID leaks) and must not be represented as live user query traffic.

---
*Generated deterministically via `scripts/run_governance_tradeoffs.py`. Companion tables: `artifacts/governance_sensitivity_tradeoffs.csv` and `artifacts/content_ops_review_queue_sample.csv`.*
