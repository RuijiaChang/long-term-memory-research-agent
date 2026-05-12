"""Command-line interface for paper ingestion."""

from __future__ import annotations

import argparse
import json

from paper_ingestion.pipeline import ingest_papers
from paper_ingestion.store import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDING_MODEL,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the ingestion CLI parser."""
    parser = argparse.ArgumentParser(description="Ingest arXiv papers into ChromaDB.")
    parser.add_argument("sources", nargs="+", help="arXiv IDs, PDF URLs, or local PDFs")
    parser.add_argument("--persist-directory", default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--chunk-size", type=int, default=1600)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    return parser


def main() -> None:
    """Run the ingestion CLI."""
    args = build_parser().parse_args()
    results = ingest_papers(
        args.sources,
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(json.dumps([result.__dict__ for result in results], indent=2))


if __name__ == "__main__":
    main()
