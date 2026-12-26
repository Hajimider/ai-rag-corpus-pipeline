"""Deterministic PCG64(seed=2026) 4,000-document demo corpus generator."""

from __future__ import annotations

import numpy as np

from corpus.config import DEFAULT_SEED, sha256_canonical
from corpus.ingest.loader import IngestResult, RawRecord, SourceFileMeta

_DOMAINS: list[tuple[str, str, list[str], list[str], list[str], list[str]]] = [
    (
        "cs.LG",
        "representation learning",
        ["contrastive", "variational", "spectral", "adversarial", "hierarchical", "bayesian", "sparse", "invariant"],
        ["bottleneck", "regularization", "distillation", "pruning", "quantization", "curriculum", "routing", "alignment"],
        ["non-convex optimization", "out-of-distribution generalization", "few-shot adaptation", "long-tailed recognition", "label-noise robustness", "continual updating"],
        ["gradient variance reduction", "lipschitz margin calibration", "low-rank subspace projection", "entropy-penalized transport", "adaptive step scheduling", "implicit bias characterization"],
    ),
    (
        "cs.CL",
        "language modeling",
        ["retrieval-augmented", "instruction-tuned", "parameter-efficient", "multilingual", "chain-of-thought", "speculative", "structured", "contextual"],
        ["decoding", "reranking", "grounding", "compression", "prompting", "indexing", "verification", "calibration"],
        ["long-context reasoning", "factual faithfulness", "cross-lingual transfer", "zero-shot summarization", "tool-augmented planning", "domain-specific question answering"],
        ["key-value cache eviction", "token-level uncertainty estimation", "citation-constrained generation", "semantic chunk boundary alignment", "hierarchical passage aggregation", "contrastive preference optimization"],
    ),
    (
        "cs.CV",
        "visual perception",
        ["self-supervised", "multi-view", "event-based", "point-cloud", "deformable", "equivariant", "volumetric", "monocular"],
        ["segmentation", "reconstruction", "registration", "tracking", "estimation", "synthesis", "detection", "matching"],
        ["dense stereo correspondence", "medical organ delineation", "low-light scene recovery", "autonomous motion forecasting", "open-vocabulary localization", "occlusion-aware pose recovery"],
        ["epipolar geometry enforcement", "scale-adaptive feature pyramids", "signed distance field refinement", "temporal consistency constraints", "patch-level affinity distillation", "cross-modal depth supervision"],
    ),
    (
        "stat.ML",
        "statistical inference",
        ["nonparametric", "minimax-optimal", "conformal", "semiparametric", "high-dimensional", "sequential", "federated", "causal"],
        ["estimation", "testing", "selection", "calibration", "aggregation", "decomposition", "weighting", "bounding"],
        ["finite-sample coverage guarantees", "covariate-shift correction", "confounded treatment effects", "heavy-tailed regression", "online changepoint detection", "differential privacy trade-offs"],
        ["martingale concentration bounds", "influence-function debiasing", "jackknife residual resampling", "doubly robust score equations", "adaptive kernel bandwidth tuning", "asymptotic normality analysis"],
    ),
    (
        "cs.IR",
        "information retrieval",
        ["lexical-dense", "late-interaction", "approximate-nearest", "graph-navigated", "multi-vector", "neural-sparse", "federated", "incremental"],
        ["hashing", "clustering", "sharding", "fusion", "filtering", "deduplication", "scoring", "routing"],
        ["sub-millisecond candidate recall", "near-duplicate collapse", "streaming corpus updates", "noisy metadata filtering", "multi-field relevance matching", "tail-query precision recovery"],
        ["reciprocal rank aggregation", "product-quantized distance bounds", "inverted-list block skipping", "minhash band partitioning", "tombstone snapshot isolation", "idf-weighted term saturation"],
    ),
    (
        "cs.AI",
        "decision systems",
        ["neuro-symbolic", "multi-agent", "constraint-driven", "offline-policy", "hierarchical", "risk-sensitive", "compositional", "safe"],
        ["planning", "scheduling", "search", "verification", "coordination", "synthesis", "allocation", "control"],
        ["partially observable navigation", "combinatorial resource routing", "formal safety certification", "delayed-reward credit assignment", "human-in-the-loop oversight", "robust equilibrium computation"],
        ["monte-carlo tree pruning", "barrier-certificate projection", "counterfactual regret minimization", "temporal-logic automata compilation", "bounded-suboptimal heuristic search", "pessimistic value iteration"],
    ),
]

_BENCHMARKS = [
    "sixteen public benchmark suites",
    "twelve cross-domain evaluation tracks",
    "nine streaming industrial workloads",
    "fourteen longitudinal ablation cohorts",
    "ten multi-institution validation splits",
    "eight adversarial stress-test regimes",
]

_REGIMES = [
    "strictly bounded memory budgets",
    "severe distribution shift conditions",
    "noisy heterogeneous annotation pipelines",
    "tight sub-ten-millisecond latency envelopes",
    "limited labeled supervision regimes",
    "asynchronous multi-node synchronization",
]

_NOISE_PREFIXES = [
    "<div><p><b>Preprint Notice:</b> Camera-ready technical report.</p></div> ",
    "<script>window.track('x');</script><style>.h{color:red;}</style> ",
    "\\textbf{Extended Abstract}: \\emph{Revised manuscript with updated proofs.} ",
]

_FOOTER_TEMPLATES = [
    "\n\nCopyright 2025 All Rights Reserved. Subscribe to our weekly newsletter and click here to download the full PDF archive from our portal today.",
    "\n\nTerms of Use & Copyright Notice: Unauthorized redistribution is prohibited. Download our mobile app and subscribe for instant alerts on every release.",
]


def _make_base_doc(rng: np.random.Generator, idx: int) -> tuple[str, str, list[str], str, dict[str, str]]:
    dom = _DOMAINS[idx % len(_DOMAINS)]
    subj_primary, area, adjs, nouns, tasks, mechanisms = dom
    adj1 = adjs[int(rng.integers(0, len(adjs)))]
    adj2 = adjs[int(rng.integers(0, len(adjs)))]
    noun1 = nouns[int(rng.integers(0, len(nouns)))]
    noun2 = nouns[int(rng.integers(0, len(nouns)))]
    task = tasks[int(rng.integers(0, len(tasks)))]
    mech = mechanisms[int(rng.integers(0, len(mechanisms)))]
    bench = _BENCHMARKS[int(rng.integers(0, len(_BENCHMARKS)))]
    regime = _REGIMES[int(rng.integers(0, len(_REGIMES)))]
    # Unique readable coined method identifier & parameter tag so entities are genuinely distinguishable
    code_a = f"{chr(65 + (idx % 26))}{chr(65 + ((idx // 26) % 26))}{(idx // 676) + 1}"
    metric_gain = f"{(1.5 + (idx % 17) * 0.4):.1f}"
    layer_cnt = 4 + (idx % 9) * 2
    budget_val = 16 + (idx % 12) * 8

    subj_secondary = _DOMAINS[(idx + 1) % len(_DOMAINS)][0]
    subjects = [subj_primary, subj_secondary] if idx % 3 == 0 else [subj_primary]

    title = (
        f"{code_a}-Net: {adj1.title()} {noun1.title()} via {mech.title()} for {task.title()}"
    )

    p1 = (
        f"Modern {area} architectures struggle when addressing {task} under {regime}. "
        f"In this study we introduce {code_a}-Net, a {adj1} {noun1} formulation that pairs "
        f"{mech} with {adj2} {noun2} across {layer_cnt} coupled stages and a {budget_val}-unit capacity constraint."
    )
    p2 = (
        f"Our theoretical analysis establishes explicit stability guarantees for {code_a}-Net while "
        f"preserving computational tractability without brittle hyperparameter schedules. "
        f"Unlike conventional baselines that conflate representation drift with sampling noise, "
        f"our formulation decouples local sensitivity from global calibration using an exact dual objective."
    )
    p3 = (
        f"Empirical evaluations spanning {bench} confirm that {code_a}-Net improves primary accuracy by "
        f"{metric_gain} percentage points and reduces tail variance consistently across ablations. "
        f"Diagnostic experiments further isolate the contribution of {mech} under perturbed input distributions."
    )

    abstract = f"{p1}\n\n{p2}\n\n{p3}"
    # Add light cleanable HTML/LaTeX noise on a subset of base docs (including noise-robustness candidates)
    has_cleanable_noise = (idx % 7 == 0)
    if has_cleanable_noise:
        prefix = _NOISE_PREFIXES[idx % len(_NOISE_PREFIXES)]
        abstract = prefix + abstract.replace(mech, f"\\emph{{{mech}}}", 1)

    canonical_doc_id = f"demo_ent_{idx:05d}"
    fact_meta = {
        "subject": subj_primary,
        "area": area,
        "code": code_a,
        "adj1": adj1,
        "noun1": noun1,
        "adj2": adj2,
        "noun2": noun2,
        "task": task,
        "mechanism": mech,
        "regime": regime,
        "layer_cnt": str(layer_cnt),
        "budget_val": str(budget_val),
        "has_noise": str(has_cleanable_noise).lower(),
    }
    return title, abstract, subjects, canonical_doc_id, fact_meta


def _make_near_duplicate(abstract: str, rng: np.random.Generator, variant_idx: int) -> str:
    """Create a near-duplicate abstract with Jaccard >= 0.85 (small controlled paraphrase)."""
    words = abstract.split(" ")
    if len(words) < 25:
        return abstract + " Revised appendix notes."
    # Replace only 2 non-adjacent words in the middle/end so word 5-gram Jaccard stays ~0.85-0.92
    swaps = {
        "Modern": "Contemporary",
        "Empirical": "Experimental",
        "consistently": "reliably",
        "establish": "derive",
        "confirms": "demonstrates",
        "confirm": "demonstrate",
        "improves": "enhances",
        "reduces": "lowers",
        "explicit": "rigorous",
    }
    changed = 0
    out = list(words)
    start_pos = int(rng.integers(0, max(1, len(out) // 3)))
    for i in range(start_pos, len(out)):
        w = out[i]
        if w in swaps and changed < 2:
            out[i] = swaps[w]
            changed += 1
    if changed == 0:
        out[-1] = out[-1].rstrip(".") + f" (rev{variant_idx % 5})."
    return " ".join(out)


def generate_demo_corpus(seed: int = DEFAULT_SEED) -> IngestResult:
    """Generate exactly 4,000 deterministic records across two logical sources.

    Breakdown (fixed generation order):
    - 2,800 base documents
    -   400 exact duplicates (copied from first 400 base documents)
    -   400 near-duplicate paraphrases (derived from base documents 400..799)
    -   300 low-quality records:
          100 too-short documents (Q1/Q2 fail)
          100 gibberish / symbol-heavy / non-printable documents (Stage 1 / Q3 / Q5 fail)
          100 high-repetition 3-gram documents (Q4 fail)
    -   100 synthetic PII records (URL + email + phone embedded in base-style abstracts)
    Total = 4,000 records.
    """
    rng = np.random.Generator(np.random.PCG64(seed))

    raw_items: list[tuple[str, str, str, list[str], str, str]] = []
    # Tuple: (source_name, title, abstract, subjects, canonical_doc_id, gt_group)
    base_docs: list[tuple[str, str, list[str], str, dict[str, str]]] = []
    gt_facts: dict[str, dict[str, str]] = {}

    # 1) 2,800 base documents split across two logical sources
    for i in range(2800):
        title, abstract, subjects, cid, facts = _make_base_doc(rng, i)
        base_docs.append((title, abstract, subjects, cid, facts))
        gt_facts[cid] = facts
        src = "demo_source_a.csv" if i % 2 == 0 else "demo_source_b.csv"
        raw_items.append((src, title, abstract, subjects, cid, "base"))

    # 2) 400 exact duplicates (placed in opposite logical source)
    exact_dup_pairs: list[tuple[str, str]] = []
    for i in range(400):
        title, abstract, subjects, cid, _ = base_docs[i]
        src = "demo_source_b.csv" if i % 2 == 0 else "demo_source_a.csv"
        raw_items.append((src, title, abstract, subjects, cid, "exact_dup"))
        exact_dup_pairs.append((cid, src))

    # 3) 400 near-duplicate paraphrases (from base docs 400..799)
    near_dup_entities: list[str] = []
    for i in range(400):
        base_idx = 400 + i
        title, abstract, subjects, cid, _ = base_docs[base_idx]
        paraphrased = _make_near_duplicate(abstract, rng, i)
        src = "demo_source_b.csv" if base_idx % 2 == 0 else "demo_source_a.csv"
        raw_items.append((src, title, paraphrased, subjects, cid, "near_dup"))
        near_dup_entities.append(cid)

    # 4) 300 low-quality records (100 short + 100 gibberish + 100 high-rep n-gram)
    for i in range(100):
        src = "demo_source_a.csv" if i % 2 == 0 else "demo_source_b.csv"
        cid = f"demo_low_short_{i:04d}"
        title = f"Brief Note {i}: Preliminary Concept"
        abstract = f"Short draft summary number {i} without complete experimental details."
        raw_items.append((src, title, abstract, ["cs.AI"], cid, "low_quality_short"))

    for i in range(100):
        src = "demo_source_a.csv" if i % 2 == 0 else "demo_source_b.csv"
        cid = f"demo_low_gibberish_{i:04d}"
        title = f"Corrupted Export Record {i}"
        if i < 50:
            # Non-printable control characters -> fails Stage 1 printable ratio < 0.95
            abstract = ("corrupted\x00\x01\x02\x07\x0b\x0cstream " * 25) + f"id={i}"
        else:
            # Excessive punctuation/symbols -> fails Q3/Q5
            abstract = ("@@@###$$$%%%^^^&&&***!!!???~~~ " * 18) + f"broken token {i} end."
        raw_items.append((src, title, abstract, ["cs.LG"], cid, "low_quality_gibberish"))

    for i in range(100):
        src = "demo_source_a.csv" if i % 2 == 0 else "demo_source_b.csv"
        cid = f"demo_low_rep_{i:04d}"
        title = f"Repeated Boilerplate Record {i}"
        # High 3-gram repetition (> 0.30) while passing char/word count
        phrase = f"neural optimization layer benchmark pipeline report token{i} "
        abstract = (phrase * 16).strip() + "."
        if i >= 80:
            # Also exercise Q6 footer template on 20 records (wait: keep all 100 inside high_rep group)
            abstract = abstract + _FOOTER_TEMPLATES[i % len(_FOOTER_TEMPLATES)]
        raw_items.append((src, title, abstract, ["cs.CL"], cid, "low_quality_high_rep"))

    # 5) 100 synthetic PII records (valid technical text + synthetic URL, email, phone)
    pii_entities: list[str] = []
    for i in range(100):
        base_title, base_abs, subjects, _, _ = _make_base_doc(rng, 2800 + i)
        cid = f"demo_pii_{i:04d}"
        fake_url = f"https://example-lab{i}.invalid/papers/artifact_{i}"
        fake_email = f"researcher.synthetic{i}@example-univ.invalid"
        fake_phone = f"+1-555-{100 + (i % 899):03d}-{1000 + i:04d}"
        pii_abstract = (
            f"{base_abs}\n\n"
            f"Code and supplementary data are hosted at {fake_url}. "
            f"For correspondence please contact {fake_email} or call {fake_phone}."
        )
        src = "demo_source_a.csv" if i % 2 == 0 else "demo_source_b.csv"
        raw_items.append((src, base_title, pii_abstract, subjects, cid, "synthetic_pii"))
        pii_entities.append(cid)

    assert len(raw_items) == 4000

    # Build immutable RawRecords and source metadata
    records: list[RawRecord] = []
    occ_by_source: dict[str, dict[str, int]] = {"demo_source_a.csv": {}, "demo_source_b.csv": {}}
    idx_by_source: dict[str, int] = {"demo_source_a.csv": 0, "demo_source_b.csv": 0}
    bytes_by_source: dict[str, int] = {"demo_source_a.csv": 0, "demo_source_b.csv": 0}
    gt_doc_labels: dict[str, str] = {}

    for src, title, abstract, subjects, cid, gt_group in raw_items:
        row_idx = idx_by_source[src]
        idx_by_source[src] += 1
        raw_subjects_str = repr(subjects)
        raw_row_sha = sha256_canonical([title, abstract, raw_subjects_str])
        occ_map = occ_by_source[src]
        occ = occ_map.get(raw_row_sha, 0)
        occ_map[raw_row_sha] = occ + 1

        source_row_id = f"{src}::{raw_row_sha[:16]}::{occ}"
        doc_id = "doc:" + sha256_canonical([source_row_id])[:20]
        bytes_by_source[src] += len(title.encode("utf-8")) + len(abstract.encode("utf-8")) + len(raw_subjects_str.encode("utf-8"))
        gt_doc_labels[doc_id] = gt_group

        records.append(
            RawRecord(
                source_name=src,
                source_row_id=source_row_id,
                doc_id=doc_id,
                canonical_doc_id=cid,
                row_index=row_idx,
                title=title,
                abstract=abstract,
                subjects=list(subjects),
                raw_row_sha256=raw_row_sha,
            )
        )

    sources: list[SourceFileMeta] = []
    for src in ("demo_source_a.csv", "demo_source_b.csv"):
        src_recs = [r for r in records if r.source_name == src]
        src_sha = sha256_canonical([r.raw_row_sha256 for r in src_recs])
        sources.append(
            SourceFileMeta(
                source_name=src,
                relative_path=f"demo/{src}",
                byte_size=bytes_by_source[src],
                sha256=src_sha,
                parsed_rows=len(src_recs),
                sampled_rows=len(src_recs),
                field_mapping={"title": "title", "abstract": "abstract", "subjects": "subjects"},
            )
        )

    ground_truth = {
        "seed": seed,
        "counts": {
            "total": 4000,
            "base": 2800,
            "exact_dup": 400,
            "near_dup": 400,
            "low_quality_short": 100,
            "low_quality_gibberish": 100,
            "low_quality_high_rep": 100,
            "synthetic_pii": 100,
        },
        "doc_labels": gt_doc_labels,
        "near_dup_entities": near_dup_entities,
        "pii_entities": pii_entities,
        "base_facts": gt_facts,
    }

    return IngestResult(
        mode="demo",
        records=records,
        sources=sources,
        total_parsed_rows=4000,
        total_loaded_rows=4000,
        ground_truth=ground_truth,
    )
