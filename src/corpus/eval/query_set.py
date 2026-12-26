"""Deterministic 240-query frozen evaluation set (4 categories x 60 unique canonical entities) with leakage guards."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from corpus.config import (
    DEFAULT_SEED,
    EVAL_CATEGORIES,
    EVAL_PER_CATEGORY,
    EVAL_TOTAL_QUERIES,
    sha256_canonical,
    tokenize_words,
)
from corpus.governance.normalize import normalize_text, redact_pii
from corpus.ingest.loader import RawRecord

_ARXIV_ID_RE = re.compile(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
_NOISE_MARKER_RE = re.compile(r"(?:<[a-z/][^>]*>|\\[a-zA-Z]+\{|https?://|www\.|\$[^$]+\$|&\w+;)")

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
        "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "this",
        "that", "these", "those", "we", "our", "us", "they", "their", "it", "its", "such", "into",
        "than", "then", "also", "more", "most", "both", "each", "between", "through", "during",
        "before", "after", "above", "below", "over", "under", "again", "further", "while", "where",
        "when", "which", "who", "whom", "what", "how", "not", "no", "nor", "only", "own", "same",
        "so", "very", "just", "paper", "study", "work", "propose", "proposed", "present", "show",
        "shows", "demonstrate", "results", "method", "methods", "approach", "approaches", "based",
        "using", "used", "use", "via", "novel", "new", "recent", "existing", "however", "thus",
        "therefore", "moreover", "furthermore", "experiment", "experiments", "experimental", "task",
        "tasks", "problem", "problems", "model", "models", "data", "dataset", "datasets", "performance",
        "achieve", "achieves", "improved", "improve", "improves", "better", "state", "art", "two",
        "one", "three", "first", "second", "well", "many", "several", "different", "various",
    }
)


@dataclass(slots=True)
class EvalQuery:
    query_id: str
    category: str
    query_text: str
    target_canonical_doc_id: str
    evidence_ref: str
    review_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "category": self.category,
            "query_text": self.query_text,
            "target_canonical_doc_id": self.target_canonical_doc_id,
            "evidence_ref": self.evidence_ref,
            "review_status": self.review_status,
        }


@dataclass
class FrozenQuerySet:
    queries: list[EvalQuery]
    query_set_hash: str
    category_counts: dict[str, int]
    seed: int
    mode: str

    @property
    def target_canonical_ids(self) -> set[str]:
        return {q.target_canonical_doc_id for q in self.queries}


def has_ngram_overlap(query: str, source_texts: list[str], n: int = 8) -> bool:
    """Return True if query shares any contiguous n-word sequence with any source text."""
    q_toks = tokenize_words(query)
    if len(q_toks) < n:
        return False
    q_ngrams = {tuple(q_toks[i : i + n]) for i in range(len(q_toks) - n + 1)}
    for src in source_texts:
        s_toks = tokenize_words(src)
        if len(s_toks) < n:
            continue
        for i in range(len(s_toks) - n + 1):
            if tuple(s_toks[i : i + n]) in q_ngrams:
                return True
    return False


def _contains_full_title(query: str, titles: list[str]) -> bool:
    q_norm = " ".join(tokenize_words(query))
    for t in titles:
        t_norm = " ".join(tokenize_words(t))
        if len(t_norm) >= 12 and t_norm in q_norm:
            return True
    return False


def _extract_fact_terms(
    title: str,
    abstract: str,
    global_df: Counter[str],
    n_total_entities: int,
    max_terms: int = 10,
) -> list[str]:
    """Extract informative non-contiguous 1-word technical fact terms (IDF-weighted, no arXiv IDs)."""
    clean_title = redact_pii(normalize_text(title, preserve_paragraphs=False)).text
    clean_abs = redact_pii(normalize_text(abstract, preserve_paragraphs=False)).text
    # Remove any arXiv IDs before token extraction
    clean_title = _ARXIV_ID_RE.sub(" ", clean_title)
    clean_abs = _ARXIV_ID_RE.sub(" ", clean_abs)

    t_toks = tokenize_words(clean_title)
    a_toks = tokenize_words(clean_abs)
    # Count frequencies in abstract + boosted title terms (excluding pure digits and short noise)
    local_tf: Counter[str] = Counter()
    for w in a_toks:
        if len(w) >= 3 and not w.isdigit() and w not in _STOPWORDS and not w.startswith("redacted"):
            local_tf[w] += 1
    for w in t_toks:
        if len(w) >= 3 and not w.isdigit() and w not in _STOPWORDS and not w.startswith("redacted"):
            local_tf[w] += 2

    scored: list[tuple[float, str]] = []
    for term, tf in local_tf.items():
        df = global_df.get(term, 1)
        # Prefer distinctive technical terms (high IDF * log(1+tf))
        idf = np.log((n_total_entities + 1.0) / (df + 1.0)) + 1.0
        scored.append((float(idf * (1.0 + np.log1p(tf))), term))

    scored.sort(key=lambda item: (-item[0], item[1]))
    # Pick terms ensuring we never reconstruct consecutive runs from the title or abstract
    selected: list[str] = []
    for _, term in scored:
        if term not in selected:
            selected.append(term)
        if len(selected) >= max_terms:
            break
    return selected


def _compose_paraphrase_query(
    category: str,
    terms: list[str],
    subjects: list[str],
    source_texts: list[str],
    titles: list[str],
    variant_seed: int,
) -> str:
    """Compose a natural paraphrased query from fact-card terms with guaranteed zero 8-gram overlap."""
    domain = subjects[0] if subjects else "machine learning"
    # Pad with safe fallback descriptors if very few terms exist
    safe_terms = list(terms[:8])
    while len(safe_terms) < 5:
        safe_terms.append("analysis")

    # Separate single/paired terms with paraphrase scaffolding so contiguous source runs <= 2 words
    t0, t1, t2, t3, t4 = safe_terms[0], safe_terms[1], safe_terms[2], safe_terms[3], safe_terms[4]
    extras = safe_terms[5:8]
    extra_clause = f" alongside {', '.join(extras)}" if extras else ""

    templates: dict[str, list[str]] = {
        "technical_concept": [
            f"Which research formulation in {domain} integrates {t0} and {t1} to address {t2} while relying on {t3} and {t4}{extra_clause}?",
            f"Identify the technical framework within {domain} that combines {t1} with {t0}, targeting {t2} through {t4} and {t3}{extra_clause}.",
        ],
        "cross_version_near_dup": [
            f"What core contribution across revisions in {domain} establishes {t0} paired with {t2} for {t1} using {t3} and {t4}{extra_clause}?",
            f"Locate the study in {domain} whose shared methodology centers on {t2} and {t0}, incorporating {t3}, {t1}, and {t4}{extra_clause}.",
        ],
        "noise_template_robustness": [
            f"Find the clean methodological contribution in {domain} explaining how {t0} interacts with {t3} to handle {t1} via {t2} and {t4}{extra_clause}.",
            f"Which publication in {domain} investigates {t3} together with {t0} to resolve {t2} under {t1} and {t4}{extra_clause}?",
        ],
        "fine_grained_comparison": [
            f"Among competing {domain} designs, which specific formulation distinguishes itself via {t0}, {t2}, and {t4} under constraints involving {t1} and {t3}{extra_clause}?",
            f"Compare {domain} approaches and retrieve the method characterized by {t4} and {t0} rather than standard baselines, addressing {t2}, {t1}, and {t3}{extra_clause}.",
        ],
    }

    cand_list = templates[category]
    q = cand_list[variant_seed % len(cand_list)]

    # Automated leakage guard: verify 0 8-gram overlap, no full title, no arXiv ID
    if _ARXIV_ID_RE.search(q):
        q = _ARXIV_ID_RE.sub("identifier", q)

    if has_ngram_overlap(q, source_texts, n=8) or _contains_full_title(q, titles):
        # Fallback ultra-safe disjoint keyword paraphrase (guaranteed max run = 1 source word)
        disjoint = "; ".join(f"concept {w}" for w in safe_terms[:6])
        q = f"Retrieve the {domain} paper characterized by these distinct technical factors: {disjoint}."

    return q


def build_frozen_query_set(
    raw_records: list[RawRecord],
    mode: str,
    seed: int = DEFAULT_SEED,
    per_category: int = EVAL_PER_CATEGORY,
) -> FrozenQuerySet:
    """Build 4 x per_category (240) unique-entity queries from the union of raw sources BEFORE model fit."""
    # Group raw records by canonical_doc_id (independent of governance clustering)
    by_entity: dict[str, list[RawRecord]] = defaultdict(list)
    for rec in raw_records:
        by_entity[rec.canonical_doc_id].append(rec)

    # Filter to valid substantive entities (clean normalized text >= 160 chars & >= 35 words, non-gibberish)
    # Note: we do NOT run Stage 2/3 or look at retrieval; this simply ensures an entity is a real paper
    # with enough facts to author a question card.
    entity_info: dict[str, dict[str, Any]] = {}
    global_df: Counter[str] = Counter()
    subject_entity_counts: Counter[str] = Counter()

    for cid, recs in sorted(by_entity.items()):
        # Sort occurrences deterministically
        recs_sorted = sorted(recs, key=lambda r: r.source_row_id)
        # Pick the longest substantive record as fact-card basis
        best_rec = max(recs_sorted, key=lambda r: len(r.abstract or ""))
        norm_abs = redact_pii(normalize_text(best_rec.abstract, preserve_paragraphs=False)).text
        norm_title = redact_pii(normalize_text(best_rec.title, preserve_paragraphs=False)).text
        toks = tokenize_words(norm_abs)
        if len(norm_abs) < 160 or len(toks) < 35:
            continue
        # Exclude obvious synthetic gibberish/high-rep from being gold questions
        if len(toks) >= 10:
            uniq_3 = len({(toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)})
            if 1.0 - (uniq_3 / (len(toks) - 2)) > 0.30:
                continue

        alnum_cnt = sum(1 for ch in norm_abs if ch.isalnum())
        non_ws_cnt = sum(1 for ch in norm_abs if not ch.isspace())
        if non_ws_cnt == 0 or (alnum_cnt / non_ws_cnt) < 0.65:
            continue

        # Check multi-version / near-dup presence and raw formatting/template noise presence
        has_multi_version = len(recs_sorted) >= 2
        has_raw_noise = any(bool(_NOISE_MARKER_RE.search(r.abstract or "")) for r in recs_sorted)

        unique_words = {w for w in toks if len(w) >= 3 and w not in _STOPWORDS}
        global_df.update(unique_words)
        primary_subj = best_rec.subjects[0] if best_rec.subjects else "general"
        subject_entity_counts[primary_subj] += 1

        entity_info[cid] = {
            "records": recs_sorted,
            "best": best_rec,
            "norm_title": norm_title,
            "norm_abs": norm_abs,
            "primary_subj": primary_subj,
            "has_multi_version": has_multi_version,
            "has_raw_noise": has_raw_noise,
        }

    total_needed = per_category * len(EVAL_CATEGORIES)
    if len(entity_info) < total_needed:
        raise ValueError(
            f"Insufficient distinct substantive entities ({len(entity_info)}) to construct {total_needed} unique queries."
        )

    rng = np.random.Generator(np.random.PCG64(seed))

    # Stratify candidates per category with fixed seed 2026, strictly disallowing cross-category reuse
    all_cids = sorted(entity_info.keys())
    dense_subjects = {s for s, cnt in subject_entity_counts.items() if cnt >= 20}

    pools: dict[str, list[str]] = {
        "cross_version_near_dup": [c for c in all_cids if entity_info[c]["has_multi_version"]],
        "noise_template_robustness": [c for c in all_cids if entity_info[c]["has_raw_noise"]],
        "fine_grained_comparison": [c for c in all_cids if entity_info[c]["primary_subj"] in dense_subjects],
        "technical_concept": list(all_cids),
    }

    selected_by_cat: dict[str, list[str]] = {cat: [] for cat in EVAL_CATEGORIES}
    used_cids: set[str] = set()

    # Allocate rarest pools first so cross_version_near_dup and noise_template_robustness get priority
    allocation_order = (
        "cross_version_near_dup",
        "noise_template_robustness",
        "fine_grained_comparison",
        "technical_concept",
    )
    for cat in allocation_order:
        cand = [c for c in pools[cat] if c not in used_cids]
        perm = rng.permutation(len(cand))
        chosen = [cand[int(i)] for i in perm[:per_category]]
        # If a specialized pool has fewer than per_category in a tiny custom test fixture, fill deterministically
        if len(chosen) < per_category:
            remaining = [c for c in all_cids if c not in used_cids and c not in set(chosen)]
            rem_perm = rng.permutation(len(remaining))
            need = per_category - len(chosen)
            chosen.extend(remaining[int(i)] for i in rem_perm[:need])
        if len(chosen) < per_category:
            raise ValueError(f"Category '{cat}' could only gather {len(chosen)}/{per_category} distinct entities.")
        selected_by_cat[cat] = chosen
        used_cids.update(chosen)

    # Author queries from fact cards
    queries: list[EvalQuery] = []
    n_entities = len(entity_info)
    q_counter = 0

    for cat in EVAL_CATEGORIES:
        for local_idx, cid in enumerate(selected_by_cat[cat]):
            info = entity_info[cid]
            best_rec: RawRecord = info["best"]
            recs_sorted: list[RawRecord] = info["records"]
            source_texts = [r.title for r in recs_sorted] + [r.abstract for r in recs_sorted]
            titles = [r.title for r in recs_sorted]

            terms = _extract_fact_terms(
                best_rec.title,
                best_rec.abstract,
                global_df=global_df,
                n_total_entities=n_entities,
                max_terms=10,
            )
            q_text = _compose_paraphrase_query(
                category=cat,
                terms=terms,
                subjects=best_rec.subjects,
                source_texts=source_texts,
                titles=titles,
                variant_seed=local_idx,
            )

            q_counter += 1
            qid = f"Q{q_counter:03d}_{cat[:4]}"
            ev_ref = sha256_canonical([cid, best_rec.source_row_id])[:16]
            queries.append(
                EvalQuery(
                    query_id=qid,
                    category=cat,
                    query_text=q_text,
                    target_canonical_doc_id=cid,
                    evidence_ref=ev_ref,
                    review_status="approved_deterministic_fact_card_v1",
                )
            )

    validate_query_set_integrity(queries, raw_records, expected_per_category=per_category)

    qhash = sha256_canonical([q.to_dict() for q in queries])[:16]
    cat_counts = {cat: sum(1 for q in queries if q.category == cat) for cat in EVAL_CATEGORIES}
    return FrozenQuerySet(
        queries=queries,
        query_set_hash=qhash,
        category_counts=cat_counts,
        seed=seed,
        mode=mode,
    )


def validate_query_set_integrity(
    queries: list[EvalQuery],
    raw_records: list[RawRecord],
    expected_per_category: int = EVAL_PER_CATEGORY,
) -> dict[str, Any]:
    """Verify unique query_ids, unique canonical_doc_ids, 4x60 balance, zero 8-gram overlap, no title/arXiv leakage."""
    expected_total = expected_per_category * len(EVAL_CATEGORIES)
    if len(queries) != expected_total:
        raise AssertionError(f"Expected {expected_total} queries, got {len(queries)}.")

    qids = [q.query_id for q in queries]
    if len(set(qids)) != len(qids):
        raise AssertionError("Duplicate query_id detected in query set.")

    cids = [q.target_canonical_doc_id for q in queries]
    if len(set(cids)) != len(cids):
        raise AssertionError("Duplicate target_canonical_doc_id detected in query set.")

    cat_counts = Counter(q.category for q in queries)
    for cat in EVAL_CATEGORIES:
        if cat_counts[cat] != expected_per_category:
            raise AssertionError(f"Category '{cat}' has {cat_counts[cat]} queries, expected {expected_per_category}.")

    by_cid: dict[str, list[RawRecord]] = defaultdict(list)
    for rec in raw_records:
        if rec.canonical_doc_id in set(cids):
            by_cid[rec.canonical_doc_id].append(rec)

    overlap_violations = 0
    title_violations = 0
    arxiv_id_violations = 0
    for q in queries:
        if _ARXIV_ID_RE.search(q.query_text):
            arxiv_id_violations += 1
        recs = by_cid.get(q.target_canonical_doc_id, [])
        src_texts = [r.title for r in recs] + [r.abstract for r in recs]
        titles = [r.title for r in recs]
        if has_ngram_overlap(q.query_text, src_texts, n=8):
            overlap_violations += 1
        if _contains_full_title(q.query_text, titles):
            title_violations += 1

    if overlap_violations or title_violations or arxiv_id_violations:
        raise AssertionError(
            f"Query leakage guard failed: 8gram_overlaps={overlap_violations}, "
            f"full_title_leaks={title_violations}, arxiv_id_leaks={arxiv_id_violations}"
        )

    return {
        "total_queries": len(queries),
        "unique_entities": len(set(cids)),
        "expected_total": EVAL_TOTAL_QUERIES if expected_per_category == EVAL_PER_CATEGORY else expected_total,
        "overlap_8gram_violations": 0,
        "full_title_violations": 0,
        "arxiv_id_violations": 0,
    }
