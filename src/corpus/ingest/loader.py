"""Read-only multi-source ArXiv CSV ingestion with schema-drift mapping and validation."""

from __future__ import annotations

import ast
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from corpus.config import DEFAULT_SEED, sha256_canonical, sha256_file, to_relative_posix

EXPECTED_RAW_FILES = (
    "arxiv_data.csv",
    "arxiv_data_210930-054931.csv",
)

TITLE_CANDIDATES = ("title", "titles")
ABSTRACT_CANDIDATES = ("abstract", "abstracts", "summary", "summaries")
SUBJECT_CANDIDATES = ("subjects", "subject", "terms", "categories")

_ARXIV_ID_RE = re.compile(r"(?:arXiv:)?(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_TITLE_NORM_RE = re.compile(r"[^a-z0-9]+")


@dataclass(slots=True)
class SourceFileMeta:
    """Metadata for a single read-only source file (relative path only)."""

    source_name: str
    relative_path: str
    byte_size: int
    sha256: str
    parsed_rows: int
    sampled_rows: int
    field_mapping: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "relative_path": self.relative_path,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "parsed_rows": self.parsed_rows,
            "sampled_rows": self.sampled_rows,
            "field_mapping": dict(self.field_mapping),
        }


@dataclass(slots=True)
class RawRecord:
    """Single immutable raw source record."""

    source_name: str
    source_row_id: str
    doc_id: str
    canonical_doc_id: str
    row_index: int
    title: str
    abstract: str
    subjects: list[str]
    raw_row_sha256: str


@dataclass
class IngestResult:
    """Combined output of real or demo ingestion."""

    mode: str
    records: list[RawRecord]
    sources: list[SourceFileMeta]
    total_parsed_rows: int
    total_loaded_rows: int
    ground_truth: dict[str, Any] = field(default_factory=dict)


def parse_subjects_safely(raw_value: str) -> list[str]:
    """Safely parse subject/term lists without eval; only accepts list/tuple/str literals."""
    if raw_value is None:
        return []
    text = raw_value.strip()
    if not text:
        return []
    if text.startswith("[") or text.startswith("("):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(item).strip() for item in parsed if str(item).strip()]
            if isinstance(parsed, str) and parsed.strip():
                return [parsed.strip()]
        except (SyntaxError, ValueError):
            pass
    # Fallback: comma or whitespace separated tags
    parts = [p.strip().strip("'\"") for p in re.split(r"[,;]+", text)]
    return [p for p in parts if p]


def resolve_column_mapping(fieldnames: list[str]) -> dict[str, str]:
    """Detect unambiguous column mapping for title, abstract, subjects."""
    if not fieldnames:
        raise ValueError("CSV header is empty; blocking ingestion.")
    lowered = {name.strip().lower(): name for name in fieldnames if name is not None}

    def _find_unique(candidates: tuple[str, ...], target: str) -> str:
        matches = [lowered[c] for c in candidates if c in lowered]
        if len(matches) == 0:
            raise ValueError(f"Missing required column for '{target}'. Available columns: {fieldnames}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous columns for '{target}': {matches}")
        return matches[0]

    return {
        "title": _find_unique(TITLE_CANDIDATES, "title"),
        "abstract": _find_unique(ABSTRACT_CANDIDATES, "abstract"),
        "subjects": _find_unique(SUBJECT_CANDIDATES, "subjects"),
    }


def derive_canonical_doc_id(title: str, abstract: str, source_row_id: str) -> str:
    """Derive frozen paper entity ID independent of governance clustering.

    Priority:
    1) Versionless arXiv identifier if reliably present in title/abstract.
    2) Frozen normalized title fingerprint (if title has >= 12 alphanumeric chars),
       so multi-source / revised versions of the same paper map to one canonical entity.
    3) Fallback to source_row_id so unconfirmed records remain distinct.
    """
    m = _ARXIV_ID_RE.search(title or "") or _ARXIV_ID_RE.search(abstract or "")
    if m:
        return f"arxiv:{m.group(1)}"

    norm_title = _TITLE_NORM_RE.sub(" ", (title or "").lower()).strip()
    compact_alnum = norm_title.replace(" ", "")
    if len(compact_alnum) >= 12:
        return "ent:" + sha256_canonical(["title_v1", norm_title])[:20]

    return "ent:" + sha256_canonical(["solo_v1", source_row_id])[:20]


def _read_single_csv(
    csv_path: Path,
    project_root: Path,
) -> tuple[list[RawRecord], SourceFileMeta]:
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"Required raw CSV missing: {csv_path.name}")

    file_sha, byte_size = sha256_file(csv_path)
    source_name = csv_path.name
    rel_path = to_relative_posix(csv_path, project_root)

    records: list[RawRecord] = []
    occ_counter: dict[str, int] = {}

    # Increase CSV field size limit safely for long abstracts
    csv.field_size_limit(min(2**31 - 1, 100 * 1024 * 1024))

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{source_name}' has no header row.")
        mapping = resolve_column_mapping(list(reader.fieldnames))
        title_col = mapping["title"]
        abstract_col = mapping["abstract"]
        subjects_col = mapping["subjects"]

        for row_idx, row in enumerate(reader):
            if None in row and row[None]:
                raise ValueError(f"Malformed CSV row {row_idx} in '{source_name}': extra columns detected.")
            title = row.get(title_col)
            abstract = row.get(abstract_col)
            raw_subjects = row.get(subjects_col)
            if title is None or abstract is None or raw_subjects is None:
                raise ValueError(f"Malformed CSV row {row_idx} in '{source_name}': missing columns.")

            subjects = parse_subjects_safely(raw_subjects)
            raw_row_sha = sha256_canonical([title, abstract, raw_subjects])
            occ = occ_counter.get(raw_row_sha, 0)
            occ_counter[raw_row_sha] = occ + 1

            source_row_id = f"{source_name}::{raw_row_sha[:16]}::{occ}"
            doc_id = "doc:" + sha256_canonical([source_row_id])[:20]
            canonical_doc_id = derive_canonical_doc_id(title, abstract, source_row_id)

            records.append(
                RawRecord(
                    source_name=source_name,
                    source_row_id=source_row_id,
                    doc_id=doc_id,
                    canonical_doc_id=canonical_doc_id,
                    row_index=row_idx,
                    title=title,
                    abstract=abstract,
                    subjects=subjects,
                    raw_row_sha256=raw_row_sha,
                )
            )

    if not records:
        raise ValueError(f"CSV file '{source_name}' yielded zero rows; blocking release.")

    meta = SourceFileMeta(
        source_name=source_name,
        relative_path=rel_path,
        byte_size=byte_size,
        sha256=file_sha,
        parsed_rows=len(records),
        sampled_rows=len(records),
        field_mapping=mapping,
    )
    return records, meta


def load_arxiv_raw_csvs(
    data_raw_dir: Path,
    project_root: Path,
    sample_docs: int | None = None,
    seed: int = DEFAULT_SEED,
    filenames: tuple[str, ...] = EXPECTED_RAW_FILES,
) -> IngestResult:
    """Load real ArXiv CSVs read-only with proportional deterministic sampling if requested."""
    per_source_records: list[list[RawRecord]] = []
    sources: list[SourceFileMeta] = []
    total_parsed = 0

    for fname in sorted(filenames):
        csv_path = data_raw_dir / fname
        recs, meta = _read_single_csv(csv_path, project_root)
        per_source_records.append(recs)
        sources.append(meta)
        total_parsed += len(recs)

    if sample_docs is not None and sample_docs < total_parsed:
        if sample_docs <= 0:
            raise ValueError("sample_docs must be positive.")
        rng = np.random.Generator(np.random.PCG64(seed))
        # Proportional allocation across sources (largest remainder method)
        exact_alloc = [sample_docs * len(recs) / total_parsed for recs in per_source_records]
        counts = [int(x) for x in exact_alloc]
        rem = sample_docs - sum(counts)
        order = sorted(range(len(counts)), key=lambda i: -(exact_alloc[i] - counts[i]))
        for idx in order[:rem]:
            counts[idx] += 1

        combined: list[RawRecord] = []
        for recs, meta, k in zip(per_source_records, sources, counts, strict=True):
            chosen_idx = np.sort(rng.choice(len(recs), size=k, replace=False))
            sampled = [recs[int(i)] for i in chosen_idx]
            meta.sampled_rows = len(sampled)
            combined.extend(sampled)
    else:
        combined = [r for recs in per_source_records for r in recs]

    return IngestResult(
        mode="full",
        records=combined,
        sources=sources,
        total_parsed_rows=total_parsed,
        total_loaded_rows=len(combined),
    )
