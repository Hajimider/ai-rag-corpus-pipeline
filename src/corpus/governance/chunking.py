"""Stage 4: Deterministic Unicode codepoint overlapping semantic chunking with lossless reconstruction."""

from __future__ import annotations

import re
from dataclasses import dataclass

from corpus.config import (
    CHUNK_CHARS,
    CHUNK_OVERLAP,
    CHUNK_RULE_VERSION,
    estimate_tokens,
    sha256_canonical,
)

# Sentence boundary regex: sentence-ending punctuation followed by whitespace (or CJK sentence punctuation)
_SENTENCE_END_RE = re.compile(r"(?:[.!?][\s]+|[。！？])")


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    corpus_version: str
    doc_id: str
    canonical_doc_id: str
    ordinal: int
    char_start: int
    char_end: int
    hard_cut: bool
    redacted_title: str
    redacted_text: str
    content_sha256: str
    token_estimate: int


def compute_content_sha256(title: str, chunk_text: str) -> str:
    """Deterministic content hash over the exact title + chunk_text fed to the embedding model."""
    return sha256_canonical(["chunk_content_v1", title, chunk_text])


def compute_chunk_id(
    corpus_version: str,
    doc_id: str,
    char_start: int,
    char_end: int,
    content_sha256: str,
    rule_version: str = CHUNK_RULE_VERSION,
) -> str:
    """Deterministic chunk identifier."""
    return "chk:" + sha256_canonical(
        [corpus_version, doc_id, char_start, char_end, content_sha256, rule_version]
    )[:24]


def split_spans(
    text: str,
    chunk_chars: int = CHUNK_CHARS,
    overlap: int = CHUNK_OVERLAP,
) -> list[tuple[int, int, bool]]:
    """Compute left-closed, right-open (start, end, hard_cut) spans over Unicode codepoints.

    Rules:
    - If remaining text fits in [start, start + chunk_chars], finish at len(text) (hard_cut=False).
    - Otherwise search the second half [start + chunk_chars // 2, start + chunk_chars]:
      1) Rightmost paragraph boundary ('\\n\\n') ending inside the second half.
      2) Rightmost sentence boundary ending inside the second half.
      3) Otherwise hard cut at start + chunk_chars (hard_cut=True).
    - Next window starts at max(end - overlap, start + 1) so start is strictly increasing.
    """
    n = len(text)
    if n == 0:
        return []
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive.")
    if overlap < 0 or overlap >= chunk_chars:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_chars.")

    spans: list[tuple[int, int, bool]] = []
    start = 0

    while start < n:
        if start + chunk_chars >= n:
            spans.append((start, n, False))
            break

        window_end = start + chunk_chars
        half_point = start + (chunk_chars // 2)
        end = window_end
        hard_cut = True

        # 1) Rightmost paragraph boundary '\n\n' whose end falls in (half_point, window_end]
        para_idx = text.rfind("\n\n", half_point - 1, window_end)
        if para_idx != -1 and (para_idx + 2) > half_point and (para_idx + 2) <= window_end:
            end = para_idx + 2
            hard_cut = False
        else:
            # 2) Rightmost sentence boundary ending in (half_point, window_end]
            search_slice = text[half_point:window_end]
            last_end = -1
            for m in _SENTENCE_END_RE.finditer(search_slice):
                last_end = half_point + m.end()
            if last_end > half_point and last_end <= window_end:
                end = last_end
                hard_cut = False

        spans.append((start, end, hard_cut))
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return spans


def chunk_document(
    corpus_version: str,
    doc_id: str,
    canonical_doc_id: str,
    redacted_title: str,
    redacted_body: str,
    chunk_chars: int = CHUNK_CHARS,
    overlap: int = CHUNK_OVERLAP,
    rule_version: str = CHUNK_RULE_VERSION,
) -> list[ChunkRecord]:
    """Chunk a single document into deterministic overlapping ChunkRecords. Empty body returns []."""
    if not redacted_body or not redacted_body.strip():
        return []

    spans = split_spans(redacted_body, chunk_chars=chunk_chars, overlap=overlap)
    chunks: list[ChunkRecord] = []
    for ordinal, (start, end, hard_cut) in enumerate(spans):
        chunk_text = redacted_body[start:end]
        if not chunk_text:
            continue
        c_sha = compute_content_sha256(redacted_title, chunk_text)
        cid = compute_chunk_id(corpus_version, doc_id, start, end, c_sha, rule_version)
        chunks.append(
            ChunkRecord(
                chunk_id=cid,
                corpus_version=corpus_version,
                doc_id=doc_id,
                canonical_doc_id=canonical_doc_id,
                ordinal=ordinal,
                char_start=start,
                char_end=end,
                hard_cut=hard_cut,
                redacted_title=redacted_title,
                redacted_text=chunk_text,
                content_sha256=c_sha,
                token_estimate=estimate_tokens(chunk_text),
            )
        )
    return chunks


def reconstruct_from_chunks(chunks: list[ChunkRecord]) -> str:
    """Losslessly reconstruct the exact retrieval body by removing overlaps across ordered chunks."""
    if not chunks:
        return ""
    ordered = sorted(chunks, key=lambda c: c.ordinal)
    parts: list[str] = [ordered[0].redacted_text]
    prev_end = ordered[0].char_end
    for ch in ordered[1:]:
        overlap_len = prev_end - ch.char_start
        if overlap_len < 0:
            raise ValueError(f"Gap detected between chunks: prev_end={prev_end}, char_start={ch.char_start}")
        parts.append(ch.redacted_text[overlap_len:])
        prev_end = ch.char_end
    return "".join(parts)
