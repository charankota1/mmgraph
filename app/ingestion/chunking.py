"""Overlapping, paragraph- and sentence-boundary-aware text chunker."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.ingestion.loaders import LoadedPage

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass
class TextChunk:
    """A single indexed text chunk linked to its source file and page."""

    chunk_id: str
    filename: str
    page: int
    page_label: str
    text: str
    token_count: int
    source_kind: str = "text"


def estimate_tokens(text: str) -> int:
    """Lightweight offline token estimator (approx. word/punctuation tokens)."""
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


def _make_chunk_id(filename: str, page: int, index: int, source_kind: str = "text") -> str:
    digest = hashlib.sha1(f"{filename}:{page}:{index}:{source_kind}".encode()).hexdigest()[:12]
    return f"chk_{digest}"


def _split_into_units(text: str, max_tokens: int) -> list[str]:
    """Split text into paragraph or sentence units each fitting comfortably under max_tokens."""
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text.strip()) if p.strip()]
    units: list[str] = []

    for para in paragraphs:
        if estimate_tokens(para) <= max_tokens:
            units.append(para)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for sent in sentences:
            if estimate_tokens(sent) <= max_tokens:
                units.append(sent)
                continue
            # Hard-split oversized single sentence by words.
            words = sent.split()
            step = max(20, int(max_tokens * 0.75))
            for start in range(0, len(words), step):
                piece = " ".join(words[start : start + step]).strip()
                if piece:
                    units.append(piece)

    return units


def chunk_text(
    text: str,
    chunk_size_tokens: int = 500,
    chunk_overlap_tokens: int = 80,
) -> list[str]:
    """Split text into overlapping chunks respecting paragraph and sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []

    target_size = max(40, chunk_size_tokens)
    overlap = max(0, min(chunk_overlap_tokens, target_size // 2))

    if estimate_tokens(cleaned) <= target_size:
        return [cleaned]

    units = _split_into_units(cleaned, max_tokens=target_size)
    chunks: list[str] = []
    current_units: list[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = estimate_tokens(unit)
        if current_units and current_tokens + unit_tokens > target_size:
            chunks.append("\n\n".join(current_units).strip())
            # Build overlap tail from the end of current_units.
            tail: list[str] = []
            tail_tokens = 0
            for prev in reversed(current_units):
                prev_toks = estimate_tokens(prev)
                if tail and tail_tokens + prev_toks > overlap:
                    break
                tail.insert(0, prev)
                tail_tokens += prev_toks
                if tail_tokens >= overlap:
                    break
            current_units = tail
            current_tokens = tail_tokens

        current_units.append(unit)
        current_tokens += unit_tokens

    if current_units:
        final_chunk = "\n\n".join(current_units).strip()
        if final_chunk and (not chunks or final_chunk != chunks[-1]):
            chunks.append(final_chunk)

    return chunks


def chunk_pages(
    pages: Sequence[LoadedPage],
    chunk_size_tokens: int = 500,
    chunk_overlap_tokens: int = 80,
) -> list[TextChunk]:
    """Chunk a sequence of LoadedPage objects while preserving provenance metadata."""
    result: list[TextChunk] = []
    for page in pages:
        source_kind = str(page.metadata.get("source_kind", "text"))
        pieces = chunk_text(
            page.text,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
        for idx, piece in enumerate(pieces):
            result.append(
                TextChunk(
                    chunk_id=_make_chunk_id(page.filename, page.page, len(result) + idx, source_kind),
                    filename=page.filename,
                    page=page.page,
                    page_label=page.page_label or f"p.{page.page}",
                    text=piece,
                    token_count=estimate_tokens(piece),
                    source_kind=source_kind,
                )
            )
    return result
