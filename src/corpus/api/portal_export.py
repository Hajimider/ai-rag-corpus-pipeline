"""Strict whitelisted & privacy-audited builder and atomic exporter for artifacts/portal_snapshot.json."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PORTAL_SCHEMA_VERSION = "1.0.0"

PORTAL_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "generated_at",
        "mode",
        "release_id",
        "stages",
        "index",
        "evaluation",
        "benchmark",
    }
)

# Forbidden field names anywhere inside portal_snapshot.json
_FORBIDDEN_KEYS = frozenset(
    {
        "title",
        "raw_title",
        "redacted_title",
        "abstract",
        "raw_abstract",
        "redacted_abstract",
        "redacted_text",
        "chunk_text",
        "snippet",
        "body",
        "text",
        "query_text",
        "queries",
        "canonical_doc_id",
        "target_canonical_doc_id",
        "doc_id",
        "rep_doc_id",
        "source_row_id",
        "chunk_id",
        "email",
        "phone",
        "url",
        "password",
        "secret",
        "api_key",
        "token",
        "dsn",
        "database_url",
        "connection_string",
        "file_path",
        "absolute_path",
        "ground_truth",
        "doc_labels",
        "base_facts",
    }
)

# Forbidden value patterns (absolute paths, DSNs, raw PII, raw entity/chunk IDs)
_FORBIDDEN_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_abs_path", re.compile(r"[A-Za-z]:\\")),
    ("unix_home_path", re.compile(r"(?:/Users/|/home/|/root/)")),
    ("db_connection_string", re.compile(r"(?i)(?:postgres|postgresql|mysql|mongodb|redis)://")),
    ("raw_url", re.compile(r"(?i)\b(?:https?://|www\.)\S+")),
    ("raw_email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("raw_phone", re.compile(r"\+\d{1,3}[-.\s]\d{2,4}[-.\s]\d{3,4}[-.\s]\d{3,4}")),
    ("entity_or_chunk_id", re.compile(r"\b(?:demo_ent_\d+|arxiv:\d{4}\.\d{4,5}|chk:[0-9a-f]{12,}|doc:[0-9a-f]{12,})\b")),
)


def validate_portal_snapshot(payload: dict[str, Any]) -> None:
    """Enforce exact top-level whitelist and recursive privacy / no-secret / no-text checks."""
    if not isinstance(payload, dict):
        raise ValueError("portal_snapshot payload must be a JSON object.")

    keys = set(payload.keys())
    extra = keys - PORTAL_TOP_LEVEL_KEYS
    missing = PORTAL_TOP_LEVEL_KEYS - keys
    if extra or missing:
        raise ValueError(f"portal_snapshot top-level key mismatch: extra={sorted(extra)}, missing={sorted(missing)}")

    def _scan(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                k_str = str(k)
                k_low = k_str.lower()
                child_path = f"{path}.{k_str}" if path else k_str
                if k_low in _FORBIDDEN_KEYS:
                    raise ValueError(f"Forbidden key '{k_str}' detected in portal_snapshot at '{child_path}'.")
                _scan(v, child_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _scan(item, f"{path}[{idx}]")
        elif isinstance(node, str):
            for label, pat in _FORBIDDEN_VALUE_PATTERNS:
                if pat.search(node):
                    raise ValueError(
                        f"Forbidden content ({label}) detected in portal_snapshot string at '{path}'."
                    )

    _scan(payload, "")


def _sanitize_stages(manifest_curated: dict[str, Any]) -> dict[str, Any]:
    st = manifest_curated.get("stages", {})
    s1 = st.get("stage1_normalize_pii", {})
    s2 = st.get("stage2_dedup_lsh", {})
    s3 = st.get("stage3_quality", {})
    s4 = st.get("stage4_chunking", {})

    return {
        "sources_summary": [
            {
                "source_name": src.get("source_name"),
                "byte_size": src.get("byte_size"),
                "parsed_rows": src.get("parsed_rows"),
                "sampled_rows": src.get("sampled_rows"),
                "column_mapping": {
                    "title_col": src.get("field_mapping", {}).get("title"),
                    "abstract_col": src.get("field_mapping", {}).get("abstract"),
                    "subjects_col": src.get("field_mapping", {}).get("subjects"),
                },
            }
            for src in manifest_curated.get("sources", [])
        ],
        "overall": {
            "input_docs": manifest_curated.get("input_doc_count"),
            "curated_docs": manifest_curated.get("doc_count"),
            "document_compression_ratio": manifest_curated.get("document_compression_ratio"),
            "chunk_compression_ratio": manifest_curated.get("chunk_compression_ratio"),
            "curated_pre_chunk_tokens": manifest_curated.get("pre_chunk_tokens"),
            "curated_post_chunk_tokens": manifest_curated.get("post_chunk_tokens"),
        },
        "stage1_normalize_pii": {
            "input_docs": s1.get("input_docs"),
            "output_docs": s1.get("output_docs"),
            "dropped_docs": s1.get("dropped_docs"),
            "compression_ratio": s1.get("compression_ratio"),
            "reject_reasons": s1.get("reject_reasons"),
            "pii_hits": {
                "url_count": s1.get("pii_hits", {}).get("url", 0),
                "email_count": s1.get("pii_hits", {}).get("email", 0),
                "phone_count": s1.get("pii_hits", {}).get("phone", 0),
            },
            "pii_docs_affected": {
                "url_docs": s1.get("pii_docs_affected", {}).get("url", 0),
                "email_docs": s1.get("pii_docs_affected", {}).get("email", 0),
                "phone_docs": s1.get("pii_docs_affected", {}).get("phone", 0),
                "any_docs": s1.get("pii_docs_affected", {}).get("any", 0),
            },
        },
        "stage2_dedup_lsh": {
            "input_docs": s2.get("input_docs"),
            "after_exact_dedup": s2.get("after_exact_dedup"),
            "exact_duplicates_removed": s2.get("exact_duplicates_removed"),
            "output_docs": s2.get("output_docs"),
            "near_duplicates_removed": s2.get("near_duplicates_removed"),
            "exact_dedup_rate": s2.get("exact_dedup_rate"),
            "near_dedup_compression_ratio": s2.get("near_dedup_compression_ratio"),
            "total_stage2_compression_ratio": s2.get("total_stage2_compression_ratio"),
            "lsh_buckets": s2.get("lsh_buckets"),
            "verified_accepted_pairs": s2.get("verified_accepted_pairs"),
            "verified_rejected_pairs": s2.get("verified_rejected_pairs"),
            "cluster_count": s2.get("cluster_count"),
            "max_cluster_size": s2.get("max_cluster_size"),
            "cluster_size_histogram": s2.get("cluster_size_histogram"),
            "boundary_audit_counts": s2.get("boundary_audit_counts"),
            "exhaustive_500_recall": s2.get("exhaustive_500_recall"),
        },
        "stage3_quality": {
            "input_docs": s3.get("input_docs"),
            "output_docs": s3.get("output_docs"),
            "dropped_docs": s3.get("dropped_docs"),
            "compression_ratio": s3.get("compression_ratio"),
            "independent_rule_hits": s3.get("independent_rule_hits"),
            "exclusive_primary_drops": s3.get("exclusive_primary_drops"),
            "affected_cluster_members_count": s3.get("affected_cluster_members_count"),
            "quantiles_before": s3.get("quantiles_before"),
            "quantiles_after": s3.get("quantiles_after"),
        },
        "stage4_chunking": s4,
    }


def _sanitize_evaluation(eval_report: dict[str, Any] | None) -> dict[str, Any] | None:
    if eval_report is None:
        return None
    return {
        "eval_run_id": eval_report.get("eval_run_id"),
        "mode": eval_report.get("mode"),
        "query_set_summary": eval_report.get("query_set_summary"),
        "index_cost": eval_report.get("index_cost"),
        "primary_experiment": eval_report.get("primary_experiment"),
        "diagnostics": eval_report.get("diagnostics"),
        "limitations": eval_report.get("limitations"),
        "timings_sec": eval_report.get("timings_sec"),
    }


def build_portal_snapshot(
    mode: str,
    release_id: str,
    manifest_curated: dict[str, Any],
    index_summary: dict[str, Any],
    eval_report: dict[str, Any] | None = None,
    benchmark_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and strictly validate a sanitized portal_snapshot.json payload."""
    payload: dict[str, Any] = {
        "schema_version": PORTAL_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "release_id": release_id,
        "stages": _sanitize_stages(manifest_curated),
        "index": {
            "model": index_summary.get("model"),
            "adapter": index_summary.get("adapter"),
            "v1_raw": index_summary.get("v1_raw"),
            "v2_curated": index_summary.get("v2_curated"),
            "index_volume_compression_ratio": index_summary.get("index_volume_compression_ratio"),
            "incremental": index_summary.get("incremental"),
        },
        "evaluation": _sanitize_evaluation(eval_report),
        "benchmark": benchmark_report,
    }
    validate_portal_snapshot(payload)
    return payload


def export_portal_snapshot(payload: dict[str, Any], output_path: Path) -> Path:
    """Validate and atomically write portal_snapshot.json."""
    validate_portal_snapshot(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.json")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(tmp_path, output_path)
    return output_path
