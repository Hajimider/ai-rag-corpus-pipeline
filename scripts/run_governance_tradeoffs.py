"""CLI entrypoint to generate governance trade-off analytics and non-JSON business deliverables.

Usage:
    python scripts/run_governance_tradeoffs.py
    python scripts/run_governance_tradeoffs.py --synthetic --out-dir tmp_out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow direct execution without editable install
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from corpus.config import DEFAULT_SEED  # noqa: E402
from corpus.ops.governance_tradeoffs import (  # noqa: E402
    run_real_governance_tradeoffs,
    run_synthetic_governance_tradeoffs,
    write_governance_deliverables,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run corpus governance trade-off sensitivity sweep, query provenance audit, and ops review queue export."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=_ROOT,
        help="Repository root containing artifacts/ and warehouse/ (default: repo root).",
    )
    parser.add_argument(
        "--snapshot-id",
        type=str,
        default=None,
        help="Optional warehouse snapshot ID override (default: snapshot_id from artifacts/governance_summary.json).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run fast deterministic synthetic fixture mode (CI-safe, no warehouse/CSV needed).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic RNG seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--sensitivity-csv",
        type=Path,
        default=None,
        help="Output CSV path for sensitivity sweep & per-stratum audit (default: artifacts/governance_sensitivity_tradeoffs.csv).",
    )
    parser.add_argument(
        "--ops-queue-csv",
        type=Path,
        default=None,
        help="Output CSV path for content-ops review queue sample (default: artifacts/content_ops_review_queue_sample.csv).",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=None,
        help="Output Markdown path for business trade-off report (default: reports/corpus_governance_tradeoff_report.md).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.project_root.resolve()

    sensitivity_csv = args.sensitivity_csv or (root / "artifacts" / "governance_sensitivity_tradeoffs.csv")
    ops_queue_csv = args.ops_queue_csv or (root / "artifacts" / "content_ops_review_queue_sample.csv")
    report_md = args.report_md or (root / "reports" / "corpus_governance_tradeoff_report.md")

    if args.synthetic:
        result = run_synthetic_governance_tradeoffs(seed=args.seed)
    else:
        result = run_real_governance_tradeoffs(
            project_root=root,
            snapshot_id=args.snapshot_id,
            seed=args.seed,
        )

    write_governance_deliverables(
        result=result,
        sensitivity_csv_path=sensitivity_csv,
        ops_queue_csv_path=ops_queue_csv,
        report_md_path=report_md,
    )

    print(f"Scope: {result.scope} | Snapshot: {result.snapshot_id} | Model: {result.model_id}")
    print(f"Sensitivity rows: {len(result.sensitivity_rows)} | Stratum audit rows: {len(result.stratum_audit_rows)}")
    print(f"Ops review queue rows: {len(result.ops_review_queue)}")
    print(f"Leakage checks passed: {result.provenance_audit['leakage_checks']['all_passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
