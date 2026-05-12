"""Chunk parsed paper sections for vector storage."""

from __future__ import annotations

from paper_ingestion.models import PaperChunk, ParsedPaper


def chunk_paper(
    paper: ParsedPaper, *, chunk_size: int = 1600, chunk_overlap: int = 200
) -> list[PaperChunk]:
    """Chunk paper sections while preserving section-level metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    chunks: list[PaperChunk] = []
    for section in paper.sections:
        for text in _split_text(section.text, chunk_size, chunk_overlap):
            chunk_id = f"{paper.metadata.paper_id}:{section.name}:{len(chunks)}"
            chunks.append(
                PaperChunk(
                    text=text,
                    metadata={
                        "paper_id": paper.metadata.paper_id,
                        "title": paper.metadata.title,
                        "section": section.name,
                        "chunk_id": chunk_id,
                        "source_url": paper.metadata.source_url,
                    },
                )
            )
    return chunks


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n")]
    paragraphs = [paragraph for paragraph in paragraphs if paragraph]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if not current:
            current = paragraph
        elif len(current) + len(paragraph) + 2 <= chunk_size:
            current = f"{current}\n\n{paragraph}"
        else:
            chunks.extend(_split_oversized(current, chunk_size, chunk_overlap))
            current = paragraph

    if current:
        chunks.extend(_split_oversized(current, chunk_size, chunk_overlap))
    return chunks


def _split_oversized(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - chunk_overlap
    return [chunk for chunk in chunks if chunk]
