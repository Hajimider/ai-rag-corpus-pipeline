"""Stage 1: Deterministic Unicode/HTML/LaTeX normalization, ordered PII redaction, and language/printable screening."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from corpus.config import (
    LATEX_MAPPING_VERSION,
    LATIN_MIN_RATIO,
    PRINTABLE_MIN_RATIO,
    estimate_tokens,
    is_latin_letter,
    tokenize_words,
)
from corpus.ingest.loader import RawRecord

# HTML cleaning patterns (no external loading)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_BLOCK_TAG_RE = re.compile(r"</?(?:p|div|section|article|br|li|h[1-6]|tr)\b[^>]*>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"<[^>]+>")

# Versioned LaTeX formatting expansion (keeps formula contents, variables, operators)
_LATEX_WRAPPER_COMMANDS = (
    "textbf",
    "textit",
    "emph",
    "textrm",
    "textsf",
    "texttt",
    "text",
    "mathrm",
    "mathbf",
    "mathit",
    "mathcal",
    "mathbb",
    "mathsf",
    "mathfrak",
    "operatorname",
    "underline",
    "overline",
    "hat",
    "tilde",
    "bar",
    "vec",
)
_LATEX_WRAPPER_RE = re.compile(
    r"\\(?:" + "|".join(_LATEX_WRAPPER_COMMANDS) + r")\{([^{}]*)\}"
)
_LATEX_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\\&"), "&"),
    (re.compile(r"\\%"), "%"),
    (re.compile(r"\\_"), "_"),
    (re.compile(r"\\#"), "#"),
    (re.compile(r"\\\$"), "$"),
    (re.compile(r"\\(?:ldots|dots|cdots)"), "..."),
    (re.compile(r"\\(?:times)"), "×"),
    (re.compile(r"\\(?:pm)"), "±"),
    (re.compile(r"\\(?:leq|le)\b"), "<="),
    (re.compile(r"\\(?:geq|ge)\b"), ">="),
    (re.compile(r"\\(?:neq|ne)\b"), "!="),
    (re.compile(r"\\(?:approx)\b"), "~="),
    (re.compile(r"\\(?:infty)\b"), "infinity"),
    (re.compile(r"\\(?:rightarrow|to)\b"), "->"),
    (re.compile(r"\\(?:leftarrow)\b"), "<-"),
    (re.compile(r"\\(?:cite|citep|citet|ref|eqref)\{([^{}]*)\}"), r"[\1]"),
    (re.compile(r"\\(?:noindent|smallskip|medskip|bigskip|quad|qquad|hfill|newline)\b"), " "),
    (re.compile(r"\\\\"), " "),
)

# Ordered PII patterns: Priority 1 = URL, Priority 2 = EMAIL, Priority 3 = PHONE
_URL_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)[^\s<>\"'\]\)]+",
    re.UNICODE,
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-\\])([A-Za-z0-9][A-Za-z0-9._%+\-]{0,63}@[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?)+)(?![A-Za-z0-9._%+\-])"
)
_PHONE_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9._:/])(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?|\d{2,4}[\s.\-])\d{2,4}(?:[\s.\-]\d{2,5}){1,3}(?![A-Za-z0-9_:/]|\.\d)"
)
_PHONE_CONTEXT_RE = re.compile(r"(?i)\b(?:tel|telephone|phone|call|fax|mobile|cell)\s*[:#]?\s*$")
_ARXIV_STYLE_RE = re.compile(r"^\d{4}\.\d{4,5}$")
_YEAR_RANGE_RE = re.compile(r"^(?:19|20)\d{2}\s*[-–]\s*(?:19|20)\d{2}$")
_SINGLE_DECIMAL_RE = re.compile(r"^\d+\.\d+$")

REDACTION_TOKENS = {
    "url": "[REDACTED_URL]",
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
}


@dataclass(slots=True)
class PIIRedactionResult:
    text: str
    url_hits: int = 0
    email_hits: int = 0
    phone_hits: int = 0


@dataclass(slots=True)
class NormalizedDoc:
    record: RawRecord
    redacted_raw_title: str
    redacted_raw_abstract: str
    norm_title: str
    norm_abstract: str
    printable_ratio: float
    latin_ratio: float
    word_count: int
    token_estimate: int
    pii_url_hits: int
    pii_email_hits: int
    pii_phone_hits: int
    passed_stage1: bool
    stage1_reject_reason: str | None


@dataclass
class Stage1Result:
    docs: list[NormalizedDoc]
    passed_docs: list[NormalizedDoc]
    rejected_docs: list[NormalizedDoc]
    stats: dict[str, Any] = field(default_factory=dict)


def _trim_url_end(text: str, start: int, end: int) -> int:
    while end > start and text[end - 1] in ".,;:!?)}\"'":
        # Preserve balanced closing paren if opening paren exists inside URL
        if text[end - 1] == ")" and text[start:end].count("(") >= text[start:end].count(")"):
            break
        end -= 1
    return end


def _is_valid_phone(text: str, start: int, end: int) -> bool:
    span = text[start:end].strip()
    digits = "".join(ch for ch in span if ch.isdigit())
    if not (7 <= len(digits) <= 15):
        return False

    # Guard against arXiv IDs (e.g., 2109.05493), single decimals (3.1415926), year ranges (2019-2023)
    if _ARXIV_STYLE_RE.match(span) or _SINGLE_DECIMAL_RE.match(span) or _YEAR_RANGE_RE.match(span):
        return False

    prefix_window = text[max(0, start - 20):start]
    prefix_lower = prefix_window.lower()
    if any(marker in prefix_lower[-10:] for marker in ("arxiv:", "doi:", "isbn", "issn", "id=", "v=")):
        return False

    # Reject spaced math expressions like "1000 - 2000 - 3000" unless phone context precedes it
    has_phone_ctx = bool(_PHONE_CONTEXT_RE.search(prefix_window))
    if " - " in span and not span.startswith("+") and not has_phone_ctx:
        return False

    # Reject dot-separated version numbers like 1.2.3.4 unless >= 10 digits or phone context
    if "." in span and "-" not in span and "(" not in span and not span.startswith("+"):
        if len(digits) < 10 and not has_phone_ctx:
            return False

    # Reject pure space-separated two-group numbers like "2020 2021" (8 digits with space only)
    if (
        "-" not in span
        and "(" not in span
        and "+" not in span
        and "." not in span
        and not has_phone_ctx
    ):
        parts = span.split()
        if len(parts) == 2 and all(len(p) == 4 and p.startswith(("19", "20")) for p in parts):
            return False

    # Must contain at least one formatting separator or leading + or phone context
    if not any(c in span for c in ("+", "-", "(", ")", " ", ".")) and not has_phone_ctx:
        return False

    return True


def redact_pii(text: str) -> PIIRedactionResult:
    """Redact URL, EMAIL, PHONE in priority order; overlaps resolve by priority then longest span."""
    if not text:
        return PIIRedactionResult(text="")

    # Each candidate: (priority, -length, start, end, pii_type)
    # Priority: 0=url, 1=email, 2=phone
    candidates: list[tuple[int, int, int, int, str]] = []

    for m in _URL_RE.finditer(text):
        s, e = m.start(), _trim_url_end(text, m.start(), m.end())
        if e > s:
            candidates.append((0, -(e - s), s, e, "url"))

    for m in _EMAIL_RE.finditer(text):
        s, e = m.start(1), m.end(1)
        candidates.append((1, -(e - s), s, e, "email"))

    for m in _PHONE_CANDIDATE_RE.finditer(text):
        s, e = m.start(), m.end()
        if _is_valid_phone(text, s, e):
            candidates.append((2, -(e - s), s, e, "phone"))

    if not candidates:
        return PIIRedactionResult(text=text)

    # Greedy selection by (priority asc, length desc, start asc)
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    accepted: list[tuple[int, int, str]] = []
    for _, _, s, e, kind in candidates:
        overlaps = any(not (e <= as_ or s >= ae) for as_, ae, _ in accepted)
        if not overlaps:
            accepted.append((s, e, kind))

    accepted.sort(key=lambda item: item[0])

    out_parts: list[str] = []
    cursor = 0
    url_hits = 0
    email_hits = 0
    phone_hits = 0
    for s, e, kind in accepted:
        out_parts.append(text[cursor:s])
        out_parts.append(REDACTION_TOKENS[kind])
        cursor = e
        if kind == "url":
            url_hits += 1
        elif kind == "email":
            email_hits += 1
        else:
            phone_hits += 1
    out_parts.append(text[cursor:])

    return PIIRedactionResult(
        text="".join(out_parts),
        url_hits=url_hits,
        email_hits=email_hits,
        phone_hits=phone_hits,
    )


def _expand_latex(text: str) -> str:
    if "\\" not in text:
        return text
    out = text
    # Iteratively unwrap nested formatting wrappers up to 3 levels
    for _ in range(3):
        new_out = _LATEX_WRAPPER_RE.sub(r"\1", out)
        if new_out == out:
            break
        out = new_out
    for pat, repl in _LATEX_REPLACEMENTS:
        out = pat.sub(repl, out)
    return out


def normalize_text(text: str, preserve_paragraphs: bool = True) -> str:
    """Apply Unicode NFKC, HTML strip (removing script/style), LaTeX expansion, and paragraph normalization."""
    if not text:
        return ""

    # 1. Remove script/style blocks completely before unescaping
    cleaned = _SCRIPT_STYLE_RE.sub(" ", text)

    # 2. Convert block HTML tags to paragraph breaks before stripping inline tags
    if "<" in cleaned:
        cleaned = _BLOCK_TAG_RE.sub("\n\n", cleaned)
        cleaned = _ANY_TAG_RE.sub(" ", cleaned)

    # 3. HTML entity decode (safe, offline)
    if "&" in cleaned:
        cleaned = html.unescape(cleaned)

    # 4. Unicode NFKC
    cleaned = unicodedata.normalize("NFKC", cleaned)

    # 5. Expand common LaTeX formatting commands
    cleaned = _expand_latex(cleaned)

    # 6. Normalize line endings and collapse intra-paragraph whitespace
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_paragraphs:
        raw_paras = re.split(r"\n[ \t]*\n+", cleaned)
        paras = []
        for p in raw_paras:
            collapsed = re.sub(r"[ \t\n\f\v]+", " ", p).strip()
            if collapsed:
                paras.append(collapsed)
        return "\n\n".join(paras)

    return re.sub(r"[ \t\n\f\v]+", " ", cleaned).strip()


def compute_printable_and_latin_ratios(text: str) -> tuple[float, float, int, int]:
    """Return (printable_ratio, latin_ratio, non_ws_count, letter_count)."""
    non_ws = 0
    printable = 0
    letters = 0
    latin_letters = 0

    for ch in text:
        if ch.isspace():
            continue
        non_ws += 1
        if ch.isprintable():
            printable += 1
        cat = unicodedata.category(ch)
        if cat.startswith("L"):
            letters += 1
            if is_latin_letter(ch):
                latin_letters += 1

    printable_ratio = (printable / non_ws) if non_ws > 0 else 0.0
    latin_ratio = (latin_letters / letters) if letters > 0 else 0.0
    return printable_ratio, latin_ratio, non_ws, letters


def run_stage1_normalization(records: list[RawRecord]) -> Stage1Result:
    """Run Stage 1 normalization, PII redaction, printable/language screening over all RawRecords."""
    docs: list[NormalizedDoc] = []
    passed: list[NormalizedDoc] = []
    rejected: list[NormalizedDoc] = []

    reject_counts: dict[str, int] = {
        "empty_body": 0,
        "low_printable_ratio": 0,
        "no_letters": 0,
        "non_latin_language": 0,
    }
    pii_hits_total = {"url": 0, "email": 0, "phone": 0}
    pii_docs_affected = {"url": 0, "email": 0, "phone": 0, "any": 0}

    for rec in records:
        # Raw retrieval view gets identical PII redaction only (no normalization/dedup/filtering)
        raw_t_pii = redact_pii(rec.title)
        raw_a_pii = redact_pii(rec.abstract)

        # Curated path: normalize then redact PII
        norm_t_pre = normalize_text(rec.title, preserve_paragraphs=False)
        norm_a_pre = normalize_text(rec.abstract, preserve_paragraphs=True)

        norm_t_pii = redact_pii(norm_t_pre)
        norm_a_pii = redact_pii(norm_a_pre)

        url_h = norm_t_pii.url_hits + norm_a_pii.url_hits
        email_h = norm_t_pii.email_hits + norm_a_pii.email_hits
        phone_h = norm_t_pii.phone_hits + norm_a_pii.phone_hits

        pii_hits_total["url"] += url_h
        pii_hits_total["email"] += email_h
        pii_hits_total["phone"] += phone_h
        if url_h > 0:
            pii_docs_affected["url"] += 1
        if email_h > 0:
            pii_docs_affected["email"] += 1
        if phone_h > 0:
            pii_docs_affected["phone"] += 1
        if (url_h + email_h + phone_h) > 0:
            pii_docs_affected["any"] += 1

        printable_ratio, latin_ratio, non_ws, letters = compute_printable_and_latin_ratios(
            norm_a_pii.text
        )

        reject_reason: str | None = None
        if non_ws == 0:
            reject_reason = "empty_body"
        elif printable_ratio < PRINTABLE_MIN_RATIO:
            reject_reason = "low_printable_ratio"
        elif letters == 0:
            reject_reason = "no_letters"
        elif latin_ratio < LATIN_MIN_RATIO:
            reject_reason = "non_latin_language"

        if reject_reason is not None:
            reject_counts[reject_reason] += 1

        words = tokenize_words(norm_a_pii.text)
        tok_est = estimate_tokens(norm_a_pii.text)

        nd = NormalizedDoc(
            record=rec,
            redacted_raw_title=raw_t_pii.text,
            redacted_raw_abstract=raw_a_pii.text,
            norm_title=norm_t_pii.text,
            norm_abstract=norm_a_pii.text,
            printable_ratio=printable_ratio,
            latin_ratio=latin_ratio,
            word_count=len(words),
            token_estimate=tok_est,
            pii_url_hits=url_h,
            pii_email_hits=email_h,
            pii_phone_hits=phone_h,
            passed_stage1=(reject_reason is None),
            stage1_reject_reason=reject_reason,
        )
        docs.append(nd)
        if nd.passed_stage1:
            passed.append(nd)
        else:
            rejected.append(nd)

    total_in = len(records)
    total_out = len(passed)
    stats = {
        "input_docs": total_in,
        "output_docs": total_out,
        "dropped_docs": total_in - total_out,
        "compression_ratio": round(1.0 - (total_out / total_in), 6) if total_in > 0 else None,
        "latex_mapping_version": LATEX_MAPPING_VERSION,
        "reject_reasons": reject_counts,
        "pii_hits": pii_hits_total,
        "pii_docs_affected": pii_docs_affected,
    }
    return Stage1Result(docs=docs, passed_docs=passed, rejected_docs=rejected, stats=stats)
