"""Build a corpus-aligned benchmark from the ingested Chroma collection."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from paper_ingestion.store import ChromaPaperStore

DEFAULT_OUTPUT = Path("evaluation/benchmark_tasks_corpus.jsonl")
DEFAULT_MANIFEST = Path("data/corpus/public_ai_llm_agent_rag_100.json")
DEFAULT_PERSIST_DIRECTORY = ".chroma/papers"
DEFAULT_COLLECTION_NAME = "arxiv_papers"
DEFAULT_EMBEDDING_MODEL = "test/deterministic"
STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "based",
    "been",
    "between",
    "both",
    "can",
    "data",
    "different",
    "during",
    "each",
    "from",
    "have",
    "into",
    "large",
    "language",
    "learning",
    "model",
    "models",
    "more",
    "paper",
    "preprint",
    "results",
    "retrieval",
    "show",
    "such",
    "that",
    "the",
    "their",
    "these",
    "this",
    "through",
    "using",
    "with",
}


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(
        description="Build benchmark tasks from an ingested Chroma corpus."
    )
    parser.add_argument("--persist-directory", default=DEFAULT_PERSIST_DIRECTORY)
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--paper-count", type=int, default=20)
    parser.add_argument("--chunks-per-paper", type=int, default=2)
    parser.add_argument("--min-chunk-tokens", type=int, default=80)
    return parser


def main() -> None:
    """Build and write benchmark tasks."""
    args = build_parser().parse_args()
    store = ChromaPaperStore(
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
    )
    tasks = build_tasks(
        store=store,
        manifest_path=args.manifest,
        paper_count=args.paper_count,
        chunks_per_paper=args.chunks_per_paper,
        min_chunk_tokens=args.min_chunk_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(task, sort_keys=True) for task in tasks) + "\n")
    print(json.dumps({"output": str(args.output), "task_count": len(tasks)}, indent=2))


def build_tasks(
    *,
    store: ChromaPaperStore,
    manifest_path: Path,
    paper_count: int,
    chunks_per_paper: int,
    min_chunk_tokens: int,
) -> list[dict[str, Any]]:
    """Build deterministic tasks from actual Chroma chunks."""
    docs = load_documents(store)
    manifest = load_manifest_by_id(manifest_path)
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        metadata = doc["metadata"]
        paper_id = str(metadata.get("paper_id", ""))
        if not paper_id:
            continue
        if len(tokenize(doc["text"])) < min_chunk_tokens:
            continue
        by_paper[paper_id].append(doc)

    selected_papers = sorted(by_paper)[:paper_count]
    tasks: list[dict[str, Any]] = []
    for paper_id in selected_papers:
        paper_docs = sorted(
            by_paper[paper_id],
            key=lambda item: str(item["metadata"].get("chunk_id", "")),
        )[:chunks_per_paper]
        for doc in paper_docs:
            metadata = doc["metadata"]
            title = str(metadata.get("title") or manifest.get(paper_id, {}).get("title", paper_id))
            category = str(manifest.get(paper_id, {}).get("category", ""))
            section = str(metadata.get("section", "paper"))
            terms = expected_terms_from_text(doc["text"])
            if not terms:
                continue
            task_id = f"corpus-{len(tasks) + 1:03d}"
            tasks.append(
                {
                    "id": task_id,
                    "query": make_question(
                        title=title,
                        section=section,
                        category=category,
                        terms=terms,
                    ),
                    "expected_paper_id": paper_id,
                    "expected_chunk_id": str(metadata.get("chunk_id", "")),
                    "expected_terms": terms,
                    "kind": "corpus_retrieval",
                    "category": category,
                }
            )
    if not tasks:
        raise ValueError("No benchmark tasks could be built from the Chroma corpus")
    return tasks


def load_documents(store: ChromaPaperStore) -> list[dict[str, Any]]:
    """Load documents and metadata from Chroma."""
    payload = store.vectorstore._collection.get(include=["documents", "metadatas"])
    return [
        {"text": str(text), "metadata": dict(metadata or {})}
        for text, metadata in zip(
            list(payload.get("documents") or []),
            list(payload.get("metadatas") or []),
        )
    ]


def load_manifest_by_id(path: Path) -> dict[str, dict[str, Any]]:
    """Load optional manifest metadata keyed by paper_id."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    return {
        str(item.get("paper_id")): dict(item)
        for item in payload
        if isinstance(item, dict) and item.get("paper_id")
    }


def expected_terms_from_text(text: str) -> list[str]:
    """Extract expected retrieval terms from actual sampled chunk text."""
    tokens = [
        token
        for token in tokenize(text)
        if len(token) >= 7 and token not in STOPWORDS and not token.isdigit()
    ]
    unique: list[str] = []
    for token in tokens:
        if token not in unique:
            unique.append(token)
        if len(unique) == 4:
            break
    return unique[:3]


def make_question(
    *, title: str, section: str, category: str, terms: list[str]
) -> str:
    """Create a deterministic question from metadata and actual chunk terms."""
    category_text = f" {category}" if category else ""
    term_text = ", ".join(terms[:2])
    return (
        f"In the {section.replace('_', ' ')} section of {title}, "
        f"what does the{category_text} paper say about {term_text}?"
    )


def tokenize(text: str) -> list[str]:
    """Tokenize text for benchmark construction."""
    return re.findall(r"[a-z0-9]+", text.lower())


if __name__ == "__main__":
    main()
