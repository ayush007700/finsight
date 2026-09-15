"""Section-aware chunking.

Chunks never cross an Item boundary, so every chunk inherits a real citation
("AAPL 10-K FY2024, Item 7") rather than an offset into a 300-page document.
Within a section, splitting prefers paragraph breaks, then sentence breaks,
and only falls back to a hard character cut when a single paragraph is
genuinely longer than the window -- which happens in the risk-factor tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from finsight.config import get_settings

PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    text: str
    index: int
    section_id: int | None
    n_chars: int


def _split_oversized(piece: str, max_chars: int) -> list[str]:
    """Break a too-long paragraph on sentences, then on hard character cuts."""
    if len(piece) <= max_chars:
        return [piece]

    out: list[str] = []
    buffer = ""
    for sentence in SENTENCE_BREAK.split(piece):
        if len(sentence) > max_chars:
            if buffer:
                out.append(buffer)
                buffer = ""
            for i in range(0, len(sentence), max_chars):
                out.append(sentence[i : i + max_chars])
            continue
        if len(buffer) + len(sentence) + 1 > max_chars:
            out.append(buffer)
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}".strip()
    if buffer:
        out.append(buffer)
    return out


def chunk_text(
    text: str,
    max_chars: int | None = None,
    overlap_chars: int | None = None,
) -> list[str]:
    settings = get_settings()
    max_chars = max_chars or settings.chunk_chars
    overlap_chars = overlap_chars if overlap_chars is not None else settings.chunk_overlap_chars

    paragraphs = [p.strip() for p in PARAGRAPH_BREAK.split(text) if p.strip()]

    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        for piece in _split_oversized(paragraph, max_chars):
            if not buffer:
                buffer = piece
            elif len(buffer) + len(piece) + 2 <= max_chars:
                buffer = f"{buffer}\n\n{piece}"
            else:
                chunks.append(buffer)
                # Carry the tail of the previous chunk forward so a fact split
                # across a boundary is still retrievable from one side of it.
                tail = buffer[-overlap_chars:] if overlap_chars else ""
                buffer = f"{tail}\n\n{piece}".strip() if tail else piece
    if buffer:
        chunks.append(buffer)

    return [c for c in chunks if c.strip()]


def chunk_sections(sections: list[dict]) -> list[Chunk]:
    """Chunk a filing's sections, numbering chunks across the whole filing."""
    chunks: list[Chunk] = []
    index = 0
    for section in sections:
        header = f"{section['item']}. {section['title']}\n\n"
        for body in chunk_text(section["text"]):
            # Prefixing the Item heading gives the embedding model the context
            # that this text is, say, a risk factor rather than an MD&A note.
            text = f"{header}{body}"
            chunks.append(
                Chunk(
                    text=text,
                    index=index,
                    section_id=section["id"],
                    n_chars=len(text),
                )
            )
            index += 1
    return chunks
