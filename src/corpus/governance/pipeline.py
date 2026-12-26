"""End-to-end 4-stage governance orchestrator and immutable Parquet + manifest writer."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from corpus.config import (
    CHUNK_CHARS,
    CHUNK_OVERLAP,
    CHUNK_RULE_VERSION,
    CODE_VERSION,
    DEFAULT_SEED,
    compute_batch_id,
    estimate_tokens,
    governance_config_dict,
    sha256_canonical,
    sha256_file,
    to_relative_posix,
)
from corpus.governance.chunking import ChunkRecord, chunk_document
from corpus.governance.dedup import DedupResult, run_deduplication
from corpus.governance.normalize import NormalizedDoc, Stage1Result, run_stage1_normalization
from corpus.governance.quality import QualityResult, run_stage3_quality
from corpus.ingest.loader import IngestResult


@dataclass
class GovernanceOutput:
    snapshot_id: str
    parent_snapshot_id: str | None
    batch_id: str
    mode: str
    raw_docs: list[NormalizedDoc]
    curated_docs: list[NormalizedDoc]
    raw_chunks: list[ChunkRecord]
    curated_chunks: list[ChunkRecord]
    stage1: Stage1Result
    stage2: DedupResult
    stage3: QualityResult
    manifest_raw: dict[str, Any]
    manifest_curated: dict[str, Any]
    timings_sec: dict[str, float] = field(default_factory=dict)


def _write_parquet_table(path: Path, columns: dict[str, list[Any]]) -> dict[str, Any]:
    table = pa.table(columns)
    pq.write_table(table, path, compression="zstd")
    file_sha, file_bytes = sha256_file(path)
    return {
        "rows": table.num_rows,
        "byte_size": file_bytes,
        "sha256": file_sha,
    }


def _atomic_write_view(
    warehouse_dir: Path,
    project_root: Path,
    snapshot_id: str,
    corpus_version: str,
    docs_columns: dict[str, list[Any]],
    chunks_columns: dict[str, list[Any]],
    manifest_payload: dict[str, Any],
) -> dict[str, Any]:
    """Write immutable Parquet files + manifest.json to a temp dir, validate, then atomic-rename."""
    snap_dir = warehouse_dir / snapshot_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    final_dir = snap_dir / corpus_version
    if final_dir.exists():
        # Immutable snapshot view already persisted; load and return its manifest
        existing_manifest = json.loads((final_dir / "manifest.json").read_text(encoding="utf-8"))
        return existing_manifest

    tmp_dir = snap_dir / f".tmp_{corpus_version}_{int(time.time() * 1000)}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        docs_meta = _write_parquet_table(tmp_dir / "documents.parquet", docs_columns)
        chunks_meta = _write_parquet_table(tmp_dir / "chunks.parquet", chunks_columns)

        manifest = dict(manifest_payload)
        manifest["files"] = {
            "documents": {
                "relative_path": to_relative_posix(final_dir / "documents.parquet", project_root),
                **docs_meta,
            },
            "chunks": {
                "relative_path": to_relative_posix(final_dir / "chunks.parquet", project_root),
                **chunks_meta,
            },
        }
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        # Validate written Parquet files are readable before rename
        pq.read_metadata(tmp_dir / "documents.parquet")
        pq.read_metadata(tmp_dir / "chunks.parquet")

        tmp_dir.rename(final_dir)
        return manifest
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def run_governance_pipeline(
    ingest_result: IngestResult,
    warehouse_dir: Path,
    project_root: Path,
    parent_snapshot_id: str | None = None,
    sample_docs: int | None = None,
    seed: int = DEFAULT_SEED,
    persist_warehouse: bool = True,
    run_exhaustive_audit: bool = True,
) -> GovernanceOutput:
    """Execute all 4 stages deterministically and materialize v1_raw & v2_curated views."""
    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    input_digests = [s.to_dict() for s in ingest_result.sources]
    batch_id = compute_batch_id(ingest_result.mode, input_digests, sample_docs=sample_docs)
    snapshot_id = f"snap_{ingest_result.mode}_{batch_id}"

    # Stage 1: Normalization & PII redaction
    t0 = time.perf_counter()
    stage1 = run_stage1_normalization(ingest_result.records)
    timings["stage1_normalize_pii"] = round(time.perf_counter() - t0, 4)

    # Stage 2: Exact Dedup + MinHash LSH Near-Dedup
    t0 = time.perf_counter()
    stage2 = run_deduplication(
        stage1.passed_docs,
        seed=seed,
        run_exhaustive_audit=run_exhaustive_audit,
    )
    timings["stage2_dedup_lsh"] = round(time.perf_counter() - t0, 4)

    # Stage 3: Quality Distribution & Filtering (Q1-Q6)
    t0 = time.perf_counter()
    stage3 = run_stage3_quality(
        stage2.representatives,
        doc_to_cluster=stage2.doc_to_cluster,
        cluster_members=stage2.cluster_members,
    )
    timings["stage3_quality"] = round(time.perf_counter() - t0, 4)

    # Stage 4: Overlapping Semantic Chunking (for both v1_raw and v2_curated)
    t0 = time.perf_counter()
    raw_chunks: list[ChunkRecord] = []
    raw_non_indexable = 0
    raw_hard_cuts = 0
    raw_pre_chunk_tokens = 0
    raw_post_chunk_tokens = 0

    for nd in stage1.docs:
        raw_pre_chunk_tokens += estimate_tokens(nd.redacted_raw_abstract)
        chs = chunk_document(
            corpus_version="v1_raw",
            doc_id=nd.record.doc_id,
            canonical_doc_id=nd.record.canonical_doc_id,
            redacted_title=nd.redacted_raw_title,
            redacted_body=nd.redacted_raw_abstract,
            chunk_chars=CHUNK_CHARS,
            overlap=CHUNK_OVERLAP,
            rule_version=CHUNK_RULE_VERSION,
        )
        if not chs:
            raw_non_indexable += 1
        else:
            for c in chs:
                if c.hard_cut:
                    raw_hard_cuts += 1
                raw_post_chunk_tokens += c.token_estimate
            raw_chunks.extend(chs)

    curated_chunks: list[ChunkRecord] = []
    curated_hard_cuts = 0
    curated_pre_chunk_tokens = 0
    curated_post_chunk_tokens = 0

    for nd in stage3.passed_docs:
        curated_pre_chunk_tokens += nd.token_estimate
        chs = chunk_document(
            corpus_version="v2_curated",
            doc_id=nd.record.doc_id,
            canonical_doc_id=nd.record.canonical_doc_id,
            redacted_title=nd.norm_title,
            redacted_body=nd.norm_abstract,
            chunk_chars=CHUNK_CHARS,
            overlap=CHUNK_OVERLAP,
            rule_version=CHUNK_RULE_VERSION,
        )
        for c in chs:
            if c.hard_cut:
                curated_hard_cuts += 1
            curated_post_chunk_tokens += c.token_estimate
        curated_chunks.extend(chs)

    timings["stage4_chunking"] = round(time.perf_counter() - t0, 4)

    n_raw_docs = len(stage1.docs)
    n_curated_docs = len(stage3.passed_docs)
    overall_doc_compression = (
        round(1.0 - (n_curated_docs / n_raw_docs), 6) if n_raw_docs > 0 else None
    )
    overall_chunk_compression = (
        round(1.0 - (len(curated_chunks) / len(raw_chunks)), 6) if len(raw_chunks) > 0 else None
    )

    created_at = datetime.now(timezone.utc).isoformat()
    common_meta = {
        "snapshot_id": snapshot_id,
        "parent_snapshot_id": parent_snapshot_id,
        "batch_id": batch_id,
        "mode": ingest_result.mode,
        "code_version": CODE_VERSION,
        "created_at": created_at,
        "sources": input_digests,
        "governance_config": governance_config_dict(),
    }

    stage4_stats = {
        "chunk_chars": CHUNK_CHARS,
        "overlap": CHUNK_OVERLAP,
        "rule_version": CHUNK_RULE_VERSION,
        "raw_chunks": len(raw_chunks),
        "raw_hard_cuts": raw_hard_cuts,
        "raw_non_indexable_docs": raw_non_indexable,
        "raw_pre_chunk_tokens": raw_pre_chunk_tokens,
        "raw_post_chunk_tokens": raw_post_chunk_tokens,
        "curated_chunks": len(curated_chunks),
        "curated_hard_cuts": curated_hard_cuts,
        "curated_pre_chunk_tokens": curated_pre_chunk_tokens,
        "curated_post_chunk_tokens": curated_post_chunk_tokens,
        "chunk_compression_ratio": overall_chunk_compression,
    }

    manifest_raw = {
        **common_meta,
        "corpus_version": "v1_raw",
        "doc_count": n_raw_docs,
        "indexable_doc_count": n_raw_docs - raw_non_indexable,
        "non_indexable_doc_count": raw_non_indexable,
        "chunk_count": len(raw_chunks),
        "pre_chunk_tokens": raw_pre_chunk_tokens,
        "post_chunk_tokens": raw_post_chunk_tokens,
        "document_compression_ratio": 0.0 if n_raw_docs > 0 else None,
        "stages": {
            "stage1_normalize_pii": stage1.stats,
            "stage4_chunking": stage4_stats,
        },
    }

    manifest_curated = {
        **common_meta,
        "corpus_version": "v2_curated",
        "input_doc_count": n_raw_docs,
        "doc_count": n_curated_docs,
        "chunk_count": len(curated_chunks),
        "pre_chunk_tokens": curated_pre_chunk_tokens,
        "post_chunk_tokens": curated_post_chunk_tokens,
        "document_compression_ratio": overall_doc_compression,
        "chunk_compression_ratio": overall_chunk_compression,
        "stages": {
            "stage1_normalize_pii": stage1.stats,
            "stage2_dedup_lsh": stage2.stats,
            "stage3_quality": stage3.stats,
            "stage4_chunking": stage4_stats,
        },
    }

    if persist_warehouse:
        t0 = time.perf_counter()
        raw_doc_cols = {
            "doc_id": [nd.record.doc_id for nd in stage1.docs],
            "source_name": [nd.record.source_name for nd in stage1.docs],
            "source_row_id": [nd.record.source_row_id for nd in stage1.docs],
            "canonical_doc_id": [nd.record.canonical_doc_id for nd in stage1.docs],
            "raw_title": [nd.record.title for nd in stage1.docs],
            "raw_abstract": [nd.record.abstract for nd in stage1.docs],
            "redacted_title": [nd.redacted_raw_title for nd in stage1.docs],
            "redacted_abstract": [nd.redacted_raw_abstract for nd in stage1.docs],
            "norm_title": [nd.norm_title for nd in stage1.docs],
            "norm_abstract": [nd.norm_abstract for nd in stage1.docs],
            "subjects_json": [json.dumps(nd.record.subjects) for nd in stage1.docs],
            "raw_row_sha256": [nd.record.raw_row_sha256 for nd in stage1.docs],
            "is_indexable": [bool(nd.redacted_raw_abstract.strip()) for nd in stage1.docs],
        }
        raw_chunk_cols = _chunks_to_columns(raw_chunks)
        manifest_raw = _atomic_write_view(
            warehouse_dir, project_root, snapshot_id, "v1_raw", raw_doc_cols, raw_chunk_cols, manifest_raw
        )

        curated_doc_cols = {
            "doc_id": [nd.record.doc_id for nd in stage3.passed_docs],
            "source_name": [nd.record.source_name for nd in stage3.passed_docs],
            "source_row_id": [nd.record.source_row_id for nd in stage3.passed_docs],
            "canonical_doc_id": [nd.record.canonical_doc_id for nd in stage3.passed_docs],
            "cluster_id": [stage2.doc_to_cluster[nd.record.doc_id] for nd in stage3.passed_docs],
            "rep_doc_id": [stage2.doc_to_rep[nd.record.doc_id] for nd in stage3.passed_docs],
            "redacted_title": [nd.norm_title for nd in stage3.passed_docs],
            "redacted_abstract": [nd.norm_abstract for nd in stage3.passed_docs],
            "subjects_json": [json.dumps(nd.record.subjects) for nd in stage3.passed_docs],
            "content_sha256": [sha256_canonical([nd.norm_title, nd.norm_abstract]) for nd in stage3.passed_docs],
            "is_indexable": [True for _ in stage3.passed_docs],
        }
        curated_chunk_cols = _chunks_to_columns(curated_chunks)
        manifest_curated = _atomic_write_view(
            warehouse_dir, project_root, snapshot_id, "v2_curated", curated_doc_cols, curated_chunk_cols, manifest_curated
        )
        # Persist cluster membership mapping separately (versioned, editable for manual split)
        membership_path = warehouse_dir / snapshot_id / "cluster_membership.json"
        if not membership_path.exists():
            membership_records = {
                cid: [
                    {
                        "doc_id": m.doc_id,
                        "source_row_id": m.source_row_id,
                        "rep_doc_id": m.rep_doc_id,
                        "match_type": m.match_type,
                        "inter_count": m.inter_count,
                        "union_count": m.union_count,
                        "jaccard": m.jaccard,
                    }
                    for m in members
                ]
                for cid, members in stage2.cluster_members.items()
            }
            membership_path.write_text(
                json.dumps(membership_records, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        # Save demo ground truth separately (never flows into retrieval)
        if ingest_result.ground_truth:
            gt_path = warehouse_dir / snapshot_id / "demo_ground_truth.json"
            if not gt_path.exists():
                gt_path.write_text(
                    json.dumps(ingest_result.ground_truth, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        timings["warehouse_persist"] = round(time.perf_counter() - t0, 4)

    timings["governance_total"] = round(time.perf_counter() - t_total, 4)

    return GovernanceOutput(
        snapshot_id=snapshot_id,
        parent_snapshot_id=parent_snapshot_id,
        batch_id=batch_id,
        mode=ingest_result.mode,
        raw_docs=stage1.docs,
        curated_docs=stage3.passed_docs,
        raw_chunks=raw_chunks,
        curated_chunks=curated_chunks,
        stage1=stage1,
        stage2=stage2,
        stage3=stage3,
        manifest_raw=manifest_raw,
        manifest_curated=manifest_curated,
        timings_sec=timings,
    )


def _chunks_to_columns(chunks: list[ChunkRecord]) -> dict[str, list[Any]]:
    return {
        "chunk_id": [c.chunk_id for c in chunks],
        "corpus_version": [c.corpus_version for c in chunks],
        "doc_id": [c.doc_id for c in chunks],
        "canonical_doc_id": [c.canonical_doc_id for c in chunks],
        "ordinal": [c.ordinal for c in chunks],
        "char_start": [c.char_start for c in chunks],
        "char_end": [c.char_end for c in chunks],
        "hard_cut": [c.hard_cut for c in chunks],
        "redacted_title": [c.redacted_title for c in chunks],
        "redacted_text": [c.redacted_text for c in chunks],
        "content_sha256": [c.content_sha256 for c in chunks],
        "token_estimate": [c.token_estimate for c in chunks],
    }
