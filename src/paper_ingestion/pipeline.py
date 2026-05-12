"""End-to-end paper ingestion pipeline."""

from __future__ import annotations

from collections.abc import Sequence

from paper_ingestion.arxiv import fetch_arxiv_metadata
from paper_ingestion.chunker import chunk_paper
from paper_ingestion.models import IngestionResult
from paper_ingestion.parser import parse_pdf, parse_text
from paper_ingestion.sources import load_pdf_bytes, resolve_source
from paper_ingestion.store import (
    ChromaPaperStore,
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDING_MODEL,
)


def ingest_papers(
    sources: Sequence[str],
    *,
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 1600,
    chunk_overlap: int = 200,
) -> list[IngestionResult]:
    """Ingest arXiv IDs, PDF URLs, or local PDFs into ChromaDB."""
    store = ChromaPaperStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_model=embedding_model,
    )
    results: list[IngestionResult] = []

    for value in sources:
        source = resolve_source(value)
        metadata = None
        if source.source_url.startswith("https://arxiv.org/"):
            metadata = fetch_arxiv_metadata(source.paper_id, source.source_url)
        if source.source_url.endswith((".txt", ".md")):
            paper = parse_text(
                load_pdf_bytes(source).decode("utf-8"),
                paper_id=source.paper_id,
                source_url=source.source_url,
                metadata=metadata,
            )
        else:
            pdf_bytes = load_pdf_bytes(source)
            paper = parse_pdf(
                pdf_bytes,
                paper_id=source.paper_id,
                source_url=source.source_url,
                metadata=metadata,
            )
        chunks = chunk_paper(
            paper,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        store.add_chunks(chunks)
        results.append(
            IngestionResult(
                paper_id=paper.metadata.paper_id,
                title=paper.metadata.title,
                authors=paper.metadata.authors,
                abstract=paper.metadata.abstract,
                references=paper.metadata.references,
                chunks=len(chunks),
                source_url=paper.metadata.source_url,
            )
        )

    return results
