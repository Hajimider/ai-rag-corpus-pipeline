"""Ingestion package for real ArXiv CSVs and deterministic demo corpus generation."""

from corpus.ingest.demo_generator import generate_demo_corpus
from corpus.ingest.loader import IngestResult, RawRecord, SourceFileMeta, load_arxiv_raw_csvs

__all__ = [
    "IngestResult",
    "RawRecord",
    "SourceFileMeta",
    "generate_demo_corpus",
    "load_arxiv_raw_csvs",
]
