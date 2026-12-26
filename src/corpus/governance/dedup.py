"""Stage 2: Exact deduplication + fast vectorized MinHash LSH near-dedup with exact integer Jaccard verification."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from corpus.config import (
    DEFAULT_SEED,
    JACCARD_DEN,
    JACCARD_NUM,
    MINHASH_BANDS,
    MINHASH_NUM_PERM,
    MINHASH_ROWS,
    MINHASH_VERSION,
    SHINGLE_SIZE,
    sha256_canonical,
    sha256_text,
    tokenize_words,
)
from corpus.governance.normalize import NormalizedDoc

_MERSENNE_P = np.uint64((1 << 31) - 1)  # 2147483647
_MULT_0 = np.uint64(0x9E3779B185EBCA87)
_MULT_1 = np.uint64(0xC2B2AE3D27D4EB4F)
_MULT_2 = np.uint64(0x165667B19E3779F9)
_MULT_3 = np.uint64(0x85EBCA77C2B2AE63)
_MULT_4 = np.uint64(0x27D4EB2F165667C5)


@dataclass(slots=True)
class ClusterMember:
    doc_id: str
    source_row_id: str
    rep_doc_id: str
    cluster_id: str
    match_type: str  # "rep", "exact_dup", "near_dup"
    inter_count: int
    union_count: int
    jaccard: float


@dataclass
class DedupResult:
    representatives: list[NormalizedDoc]
    doc_to_cluster: dict[str, str]
    doc_to_rep: dict[str, str]
    cluster_members: dict[str, list[ClusterMember]]
    rejected_candidates: list[dict[str, Any]]
    audit_samples: dict[str, list[dict[str, Any]]]
    stats: dict[str, Any] = field(default_factory=dict)


def _rep_priority_key(nd: NormalizedDoc) -> tuple[float, int, str]:
    """Fixed deterministic priority: printable_ratio desc, valid_word_count desc, source_row_id asc."""
    return (-nd.printable_ratio, -nd.word_count, nd.record.source_row_id)


def exact_jaccard_counts(s1: set[Any], s2: set[Any]) -> tuple[int, int, float]:
    """Exact intersection, union, and Jaccard similarity."""
    if not s1 and not s2:
        return 0, 0, 0.0
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    inter = sum(1 for x in s1 if x in s2)
    union = len(s1) + len(s2) - inter
    j = (inter / union) if union > 0 else 0.0
    return inter, union, j


def passes_jaccard_threshold(inter: int, union: int) -> bool:
    """Exact integer comparison: 5 * |S ∩ T| >= 4 * |S ∪ T| (J >= 0.80)."""
    return union > 0 and (JACCARD_DEN * inter >= JACCARD_NUM * union)


def build_word_shingles(tokens: list[str], k: int = SHINGLE_SIZE) -> set[tuple[str, ...]]:
    """Construct exact word-level k-gram shingle set."""
    if len(tokens) < k:
        return set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _compute_minhash_signatures(
    token_id_arrays: list[np.ndarray],
    num_perm: int = MINHASH_NUM_PERM,
    seed: int = DEFAULT_SEED,
    shingle_size: int = SHINGLE_SIZE,
    batch_docs: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy MinHash signatures over word-level 5-grams.

    Returns:
      signatures: shape (N, num_perm), dtype uint32
      eligible_mask: shape (N,), dtype bool (True iff len(tokens) >= shingle_size)
    """
    n_docs = len(token_id_arrays)
    rng = np.random.Generator(np.random.PCG64(seed))
    a = rng.integers(1, int(_MERSENNE_P), size=num_perm, dtype=np.uint64)
    b = rng.integers(0, int(_MERSENNE_P), size=num_perm, dtype=np.uint64)

    signatures = np.full((n_docs, num_perm), int(_MERSENNE_P), dtype=np.uint32)
    eligible = np.zeros(n_docs, dtype=bool)

    batch_indices: list[int] = []
    batch_hashes: list[np.ndarray] = []

    def _flush_batch() -> None:
        if not batch_indices:
            return
        lengths = [len(arr) for arr in batch_hashes]
        offsets = np.zeros(len(lengths), dtype=np.int64)
        if len(lengths) > 1:
            np.cumsum(lengths[:-1], out=offsets[1:])
        flat_h = np.concatenate(batch_hashes)  # uint64 in [0, P-1]
        # Vectorized universal hashing: ((h * a + b) mod (2^31 - 1))
        # Using fast Mersenne prime reduction without slow integer division
        x = flat_h[:, None] * a[None, :] + b[None, :]
        x = (x & _MERSENNE_P) + (x >> np.uint64(31))
        x = (x & _MERSENNE_P) + (x >> np.uint64(31))
        x = np.where(x >= _MERSENNE_P, x - _MERSENNE_P, x)
        mins = np.minimum.reduceat(x.astype(np.uint32), offsets, axis=0)
        for pos, doc_idx in enumerate(batch_indices):
            signatures[doc_idx] = mins[pos]
        batch_indices.clear()
        batch_hashes.clear()

    with np.errstate(over="ignore"):
        for idx, ids in enumerate(token_id_arrays):
            if len(ids) < shingle_size:
                continue
            eligible[idx] = True
            # Vectorized 5-gram 64-bit mixing -> 31-bit shingle hash
            h64 = (
                ids[:-4] * _MULT_0
                ^ ids[1:-3] * _MULT_1
                ^ ids[2:-2] * _MULT_2
                ^ ids[3:-1] * _MULT_3
                ^ ids[4:] * _MULT_4
            )
            h31 = (h64 ^ (h64 >> np.uint64(32))) & _MERSENNE_P
            h31 = np.where(h31 == _MERSENNE_P, np.uint64(0), h31)
            uniq_h = np.unique(h31)
            batch_indices.append(idx)
            batch_hashes.append(uniq_h)
            if len(batch_indices) >= batch_docs:
                _flush_batch()

        _flush_batch()

    return signatures, eligible


def _run_lsh_banding(
    signatures: np.ndarray,
    eligible: np.ndarray,
    num_bands: int = MINHASH_BANDS,
    rows_per_band: int = MINHASH_ROWS,
    bucket_chunk_size: int = 256,
) -> tuple[set[tuple[int, int]], dict[str, Any]]:
    """Generate unique ordered candidate pairs (i < j) across all LSH bands without silently dropping buckets."""
    assert signatures.shape[1] == num_bands * rows_per_band
    eligible_indices = np.flatnonzero(eligible)
    candidates: set[tuple[int, int]] = set()
    max_bucket_size = 0
    buckets_gt_1 = 0
    large_buckets_count = 0  # buckets with size > 32

    for band in range(num_bands):
        col_start = band * rows_per_band
        col_end = col_start + rows_per_band
        band_view = np.ascontiguousarray(signatures[eligible_indices, col_start:col_end])
        # Group by exact raw 8*4=32 bytes per band row
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for local_i, doc_idx in enumerate(eligible_indices):
            key = band_view[local_i].tobytes()
            buckets[key].append(int(doc_idx))

        for members in buckets.values():
            m = len(members)
            if m <= 1:
                continue
            buckets_gt_1 += 1
            if m > max_bucket_size:
                max_bucket_size = m
            if m > 32:
                large_buckets_count += 1
            # Chunked pairwise enumeration so memory stays bounded while never dropping pairs
            members.sort()
            for a_start in range(0, m, bucket_chunk_size):
                a_end = min(a_start + bucket_chunk_size, m)
                for i_pos in range(a_start, a_end):
                    u = members[i_pos]
                    for j_pos in range(i_pos + 1, m):
                        candidates.add((u, members[j_pos]))

    bucket_stats = {
        "eligible_docs": int(len(eligible_indices)),
        "skipped_short_docs": int(len(eligible) - len(eligible_indices)),
        "non_trivial_buckets": buckets_gt_1,
        "max_bucket_size": max_bucket_size,
        "large_buckets_gt_32": large_buckets_count,
        "unique_candidate_pairs": len(candidates),
    }
    return candidates, bucket_stats


def _exhaustive_recall_audit(
    exact_reps: list[NormalizedDoc],
    eligible: np.ndarray,
    tokens_list: list[list[str]],
    candidates: set[tuple[int, int]],
    sample_size: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Sample up to 500 eligible docs, compute exhaustive exact Jaccard, report LSH recall on J >= 0.80."""
    eligible_idx = np.flatnonzero(eligible)
    if len(eligible_idx) < 2:
        return {
            "sample_docs": int(len(eligible_idx)),
            "true_pairs_above_threshold": 0,
            "captured_by_lsh": 0,
            "recall": None,
            "estimable": False,
        }

    rng = np.random.Generator(np.random.PCG64(seed + 17))
    k = min(sample_size, len(eligible_idx))
    sampled = np.sort(rng.choice(eligible_idx, size=k, replace=False))
    shingle_sets = [build_word_shingles(tokens_list[int(i)]) for i in sampled]

    true_pairs = 0
    captured = 0
    for a in range(k):
        sa = shingle_sets[a]
        idx_a = int(sampled[a])
        for b in range(a + 1, k):
            inter, union, _ = exact_jaccard_counts(sa, shingle_sets[b])
            if passes_jaccard_threshold(inter, union):
                true_pairs += 1
                idx_b = int(sampled[b])
                pair = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                if pair in candidates:
                    captured += 1

    if true_pairs == 0:
        return {
            "sample_docs": int(k),
            "true_pairs_above_threshold": 0,
            "captured_by_lsh": 0,
            "recall": None,
            "estimable": False,
        }

    return {
        "sample_docs": int(k),
        "true_pairs_above_threshold": true_pairs,
        "captured_by_lsh": captured,
        "recall": round(captured / true_pairs, 6),
        "estimable": True,
    }


def run_deduplication(
    stage1_passed: list[NormalizedDoc],
    seed: int = DEFAULT_SEED,
    run_exhaustive_audit: bool = True,
) -> DedupResult:
    """Execute Stage 2: Exact Dedup -> Vectorized MinHash LSH -> Exact Verification -> Anti-chaining Clustering."""
    n_in = len(stage1_passed)
    if n_in == 0:
        return DedupResult(
            representatives=[],
            doc_to_cluster={},
            doc_to_rep={},
            cluster_members={},
            rejected_candidates=[],
            audit_samples={"band_075_080": [], "band_080_085": []},
            stats={
                "input_docs": 0,
                "after_exact_dedup": 0,
                "output_docs": 0,
                "exact_dedup_rate": None,
                "near_dedup_compression_ratio": None,
                "total_stage2_compression_ratio": None,
            },
        )

    # ------------------------------------------------------------------
    # Step 2A: Exact Deduplication (casefold SHA-256 + exact text verify)
    # ------------------------------------------------------------------
    hash_buckets: dict[str, list[list[NormalizedDoc]]] = defaultdict(list)
    for nd in stage1_passed:
        cf = nd.norm_abstract.casefold()
        h = sha256_text(cf)
        groups = hash_buckets[h]
        placed = False
        for g in groups:
            if g[0].norm_abstract.casefold() == cf:
                g.append(nd)
                placed = True
                break
        if not placed:
            groups.append([nd])

    exact_reps: list[NormalizedDoc] = []
    exact_groups_by_rep: dict[str, list[NormalizedDoc]] = {}
    for groups in hash_buckets.values():
        for grp in groups:
            grp.sort(key=_rep_priority_key)
            rep = grp[0]
            exact_reps.append(rep)
            exact_groups_by_rep[rep.record.doc_id] = grp

    # Sort exact representatives in fixed priority order for deterministic LSH & clustering
    exact_reps.sort(key=_rep_priority_key)
    n_exact = len(exact_reps)

    # ------------------------------------------------------------------
    # Step 2B: Tokenize & Vectorized MinHash LSH Candidate Generation
    # ------------------------------------------------------------------
    word_to_id: dict[str, int] = {}
    tokens_list: list[list[str]] = []
    token_id_arrays: list[np.ndarray] = []

    for nd in exact_reps:
        toks = tokenize_words(nd.norm_abstract)
        tokens_list.append(toks)
        ids = np.empty(len(toks), dtype=np.uint64)
        for pos, w in enumerate(toks):
            wid = word_to_id.get(w)
            if wid is None:
                wid = len(word_to_id) + 1
                word_to_id[w] = wid
            ids[pos] = wid
        token_id_arrays.append(ids)

    signatures, eligible = _compute_minhash_signatures(
        token_id_arrays,
        num_perm=MINHASH_NUM_PERM,
        seed=seed,
        shingle_size=SHINGLE_SIZE,
    )
    candidates, bucket_stats = _run_lsh_banding(
        signatures,
        eligible,
        num_bands=MINHASH_BANDS,
        rows_per_band=MINHASH_ROWS,
    )

    # ------------------------------------------------------------------
    # Step 2C: Exact Integer Jaccard Verification (5*|S∩T| >= 4*|S∪T|)
    # ------------------------------------------------------------------
    # Lazily cache exact word 5-gram sets only for docs appearing in at least one candidate pair
    shingle_cache: dict[int, set[tuple[str, ...]]] = {}

    def _get_shingles(doc_idx: int) -> set[tuple[str, ...]]:
        s = shingle_cache.get(doc_idx)
        if s is None:
            s = build_word_shingles(tokens_list[doc_idx], SHINGLE_SIZE)
            shingle_cache[doc_idx] = s
        return s

    verified_edges: dict[int, list[tuple[int, int, int, float]]] = defaultdict(list)
    rejected_candidates: list[dict[str, Any]] = []
    band_075_080: list[dict[str, Any]] = []
    band_080_085: list[dict[str, Any]] = []
    verified_accepted_pairs = 0
    verified_rejected_pairs = 0

    for u, v in sorted(candidates):
        inter, union, j = exact_jaccard_counts(_get_shingles(u), _get_shingles(v))
        accepted = passes_jaccard_threshold(inter, union)

        if 0.75 <= j < 0.80:
            band_075_080.append(
                {
                    "pair_hash": sha256_canonical([exact_reps[u].record.doc_id, exact_reps[v].record.doc_id])[:16],
                    "inter": inter,
                    "union": union,
                    "jaccard": round(j, 6),
                    "accepted": False,
                }
            )
        elif 0.80 <= j <= 0.85:
            band_080_085.append(
                {
                    "pair_hash": sha256_canonical([exact_reps[u].record.doc_id, exact_reps[v].record.doc_id])[:16],
                    "inter": inter,
                    "union": union,
                    "jaccard": round(j, 6),
                    "accepted": True,
                }
            )

        if accepted:
            verified_accepted_pairs += 1
            verified_edges[u].append((v, inter, union, j))
            verified_edges[v].append((u, inter, union, j))
        else:
            verified_rejected_pairs += 1
            rejected_candidates.append(
                {
                    "doc_a": exact_reps[u].record.doc_id,
                    "doc_b": exact_reps[v].record.doc_id,
                    "inter": inter,
                    "union": union,
                    "jaccard": round(j, 6),
                    "reason": "jaccard_below_threshold",
                }
            )

    # ------------------------------------------------------------------
    # Step 2D: Non-transitive Priority Clustering (No A≈B, B≈C => A≈C)
    # ------------------------------------------------------------------
    # exact_reps is already sorted in fixed priority order (0 .. n_exact-1).
    chosen_rep_indices: set[int] = set()
    final_reps: list[NormalizedDoc] = []
    doc_to_cluster: dict[str, str] = {}
    doc_to_rep: dict[str, str] = {}
    cluster_members: dict[str, list[ClusterMember]] = {}

    for idx, nd in enumerate(exact_reps):
        # Check ONLY already-chosen cluster representatives with a direct verified edge
        rep_options: list[tuple[float, str, int, int, int]] = []
        for nbr_idx, inter, union, j in verified_edges.get(idx, ()):
            if nbr_idx in chosen_rep_indices:
                nbr_srid = exact_reps[nbr_idx].record.source_row_id
                rep_options.append((-j, nbr_srid, nbr_idx, inter, union))

        if not rep_options:
            # Becomes its own cluster representative
            chosen_rep_indices.add(idx)
            final_reps.append(nd)
            cid = "clu:" + sha256_canonical(["cluster_v1", nd.record.doc_id])[:16]
            rep_doc_id = nd.record.doc_id
            cluster_members[cid] = []

            # Add self + all exact duplicates of this representative
            for m_nd in exact_groups_by_rep[nd.record.doc_id]:
                m_doc_id = m_nd.record.doc_id
                doc_to_cluster[m_doc_id] = cid
                doc_to_rep[m_doc_id] = rep_doc_id
                is_self = (m_doc_id == rep_doc_id)
                cluster_members[cid].append(
                    ClusterMember(
                        doc_id=m_doc_id,
                        source_row_id=m_nd.record.source_row_id,
                        rep_doc_id=rep_doc_id,
                        cluster_id=cid,
                        match_type="rep" if is_self else "exact_dup",
                        inter_count=1,
                        union_count=1,
                        jaccard=1.0,
                    )
                )
        else:
            # Attach to best already-chosen representative: highest J, tie-break rep source_row_id asc
            rep_options.sort()
            neg_j, _, best_rep_idx, inter, union = rep_options[0]
            best_rep_doc = exact_reps[best_rep_idx]
            rep_doc_id = best_rep_doc.record.doc_id
            cid = doc_to_cluster[rep_doc_id]
            j_val = -neg_j

            for m_nd in exact_groups_by_rep[nd.record.doc_id]:
                m_doc_id = m_nd.record.doc_id
                doc_to_cluster[m_doc_id] = cid
                doc_to_rep[m_doc_id] = rep_doc_id
                cluster_members[cid].append(
                    ClusterMember(
                        doc_id=m_doc_id,
                        source_row_id=m_nd.record.source_row_id,
                        rep_doc_id=rep_doc_id,
                        cluster_id=cid,
                        match_type="near_dup",
                        inter_count=inter,
                        union_count=union,
                        jaccard=round(j_val, 6),
                    )
                )

    # ------------------------------------------------------------------
    # Step 2E: Blind Audit Sampling & 500-doc Exhaustive Recall Check
    # ------------------------------------------------------------------
    rng = np.random.Generator(np.random.PCG64(seed))

    def _sample_audit(items: list[dict[str, Any]], cap: int = 100) -> list[dict[str, Any]]:
        if len(items) <= cap:
            return list(items)
        chosen = np.sort(rng.choice(len(items), size=cap, replace=False))
        return [items[int(i)] for i in chosen]

    sampled_075_080 = _sample_audit(band_075_080, 100)
    sampled_080_085 = _sample_audit(band_080_085, 100)

    exhaustive_audit = (
        _exhaustive_recall_audit(exact_reps, eligible, tokens_list, candidates, 500, seed)
        if run_exhaustive_audit
        else {"sample_docs": 0, "true_pairs_above_threshold": 0, "captured_by_lsh": 0, "recall": None, "estimable": False}
    )

    # Cluster size histogram
    size_counts = Counter(len(members) for members in cluster_members.values())
    cluster_size_histogram = {str(k): int(v) for k, v in sorted(size_counts.items())}

    n_final = len(final_reps)
    exact_dedup_rate = round(1.0 - (n_exact / n_in), 6) if n_in > 0 else None
    near_dedup_rate = round(1.0 - (n_final / n_exact), 6) if n_exact > 0 else None
    total_stage2_rate = round(1.0 - (n_final / n_in), 6) if n_in > 0 else None

    stats = {
        "input_docs": n_in,
        "after_exact_dedup": n_exact,
        "exact_duplicates_removed": n_in - n_exact,
        "output_docs": n_final,
        "near_duplicates_removed": n_exact - n_final,
        "exact_dedup_rate": exact_dedup_rate,
        "near_dedup_compression_ratio": near_dedup_rate,
        "total_stage2_compression_ratio": total_stage2_rate,
        "minhash_version": MINHASH_VERSION,
        "lsh_buckets": bucket_stats,
        "verified_accepted_pairs": verified_accepted_pairs,
        "verified_rejected_pairs": verified_rejected_pairs,
        "cluster_count": len(cluster_members),
        "max_cluster_size": max(size_counts.keys()) if size_counts else 0,
        "cluster_size_histogram": cluster_size_histogram,
        "boundary_audit_counts": {
            "band_075_080_total": len(band_075_080),
            "band_075_080_sampled": len(sampled_075_080),
            "band_080_085_total": len(band_080_085),
            "band_080_085_sampled": len(sampled_080_085),
        },
        "exhaustive_500_recall": exhaustive_audit,
    }

    return DedupResult(
        representatives=final_reps,
        doc_to_cluster=doc_to_cluster,
        doc_to_rep=doc_to_rep,
        cluster_members=cluster_members,
        rejected_candidates=rejected_candidates,
        audit_samples={
            "band_075_080": sampled_075_080,
            "band_080_085": sampled_080_085,
        },
        stats=stats,
    )
