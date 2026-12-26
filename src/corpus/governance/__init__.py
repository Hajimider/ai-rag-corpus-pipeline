"""Four-stage deterministic corpus governance pipeline."""

from corpus.governance.chunking import ChunkRecord, chunk_document, reconstruct_from_chunks
from corpus.governance.dedup import DedupResult, run_deduplication
from corpus.governance.normalize import (
    NormalizedDoc,
    PIIRedactionResult,
    redact_pii,
    run_stage1_normalization,
)
from corpus.governance.pipeline import GovernanceOutput, run_governance_pipeline
from corpus.governance.quality import QualityResult, run_stage3_quality

__all__ = [
    "ChunkRecord",
    "DedupResult",
    "GovernanceOutput",
    "NormalizedDoc",
    "PIIRedactionResult",
    "QualityResult",
    "chunk_document",
    "reconstruct_from_chunks",
    "redact_pii",
    "run_deduplication",
    "run_governance_pipeline",
    "run_stage1_normalization",
    "run_stage3_quality",
]
