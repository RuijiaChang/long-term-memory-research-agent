"""Ingest local demo papers or an explicit public arXiv evaluation corpus."""

from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode

import httpx

from paper_ingestion.pipeline import ingest_papers

DEFAULT_DEMO_DIR = Path("data/demo_papers")
DEFAULT_PERSIST_DIRECTORY = ".chroma/papers"
DEFAULT_COLLECTION_NAME = "arxiv_papers"
DEFAULT_EMBEDDING_MODEL = "test/deterministic"
DEFAULT_PUBLIC_MANIFEST = Path("data/corpus/public_ai_llm_agent_rag_100.json")
ARXIV_API = "https://export.arxiv.org/api/query"
PUBLIC_CORPUS_QUERY = (
    'all:"retrieval augmented generation" OR all:"large language model" '
    'OR all:"language agents" OR all:"AI agents"'
)
ARXIV_USER_AGENT = (
    "long-term-memory-research-agent/0.1 "
    "(offline evaluation corpus tooling; contact: example@example.com)"
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI arguments."""
    parser = argparse.ArgumentParser(description="Ingest the research-agent corpus.")
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO_DIR)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--persist-directory", default=DEFAULT_PERSIST_DIRECTORY)
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--chunk-size", type=int, default=1600)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--max-public-papers", type=int, default=100)
    parser.add_argument("--write-manifest-live", action="store_true")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Deprecated alias for --write-manifest-live.",
    )
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_PUBLIC_MANIFEST)
    parser.add_argument("--require-count", type=int)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--backoff-seconds", type=float, default=2.0)
    return parser


def main() -> None:
    """Run corpus ingestion."""
    args = build_parser().parse_args()
    allow_network = args.allow_network or os.environ.get("ALLOW_NETWORK") == "1"
    sources = resolve_sources(args, allow_network=allow_network)
    if args.require_count and len(sources) != args.require_count:
        raise ValueError(
            f"Expected {args.require_count} sources, found {len(sources)}"
        )
    if args.write_manifest_live or args.write_manifest:
        args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_output.write_text(json.dumps(sources, indent=2, sort_keys=True))
        print(json.dumps(sources, indent=2, sort_keys=True))
        return
    ingest_sources = [source_from_manifest_item(source) for source in sources]
    results = ingest_papers(
        ingest_sources,
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(json.dumps([result.__dict__ for result in results], indent=2))


def resolve_sources(args: argparse.Namespace, *, allow_network: bool) -> list[object]:
    """Resolve local, manifest, or public arXiv sources."""
    if args.write_manifest_live or args.write_manifest:
        if not allow_network:
            raise ValueError("--write-manifest-live requires --allow-network or ALLOW_NETWORK=1")
        return discover_public_arxiv_papers(
            max_results=args.max_public_papers,
            max_retries=args.max_retries,
            backoff_seconds=args.backoff_seconds,
        )
    if args.manifest:
        sources = read_manifest(args.manifest)
        if not allow_network:
            ensure_offline_sources(sources)
        return sources
    if allow_network:
        if DEFAULT_PUBLIC_MANIFEST.exists():
            return read_manifest(DEFAULT_PUBLIC_MANIFEST)
        raise ValueError(
            f"Static manifest not found at {DEFAULT_PUBLIC_MANIFEST}. "
            "Provide --manifest or explicitly run --write-manifest-live."
        )
    sources = sorted(str(path) for path in args.demo_dir.glob("*.txt"))
    if not sources:
        raise ValueError(f"No local demo papers found in {args.demo_dir}")
    return sources


def read_manifest(path: Path) -> list[str]:
    """Read a JSON, JSONL, or plain-text source manifest."""
    text = path.read_text().strip()
    if not text:
        return []
    if path.suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, list):
            return [source_from_manifest_item(item) for item in payload]
        raise ValueError("JSON manifest must contain a list")
    sources: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{"):
            item = json.loads(line)
            sources.append(source_from_manifest_item(item))
        else:
            sources.append(line)
    return sources


def source_from_manifest_item(item: object) -> str:
    """Return an ingestible source from a manifest item."""
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        raise ValueError(f"Unsupported manifest item: {item!r}")
    value = item.get("source") or item.get("source_url") or item.get("arxiv_id")
    if not value:
        raise ValueError(f"Manifest item is missing source_url/arxiv_id: {item!r}")
    return str(value)


def ensure_offline_sources(sources: list[str]) -> None:
    """Reject remote or arXiv-ID sources unless network access is explicit."""
    remote = [
        source
        for source in sources
        if source.startswith(("http://", "https://")) or not Path(source).exists()
    ]
    if remote:
        raise ValueError(
            "Manifest contains remote URLs or arXiv IDs. Re-run with "
            "--allow-network or ALLOW_NETWORK=1 to download public papers."
        )


def discover_public_arxiv_papers(
    *, max_results: int, max_retries: int, backoff_seconds: float
) -> list[dict[str, str]]:
    """Discover public AI/LLM/agent/RAG papers via the arXiv API."""
    params = urlencode(
        {
            "search_query": PUBLIC_CORPUS_QUERY,
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    url = f"{ARXIV_API}?{params}"
    response = get_arxiv_with_retries(
        url,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
    )
    root = ET.fromstring(response.text)
    namespace = {"atom": "http://www.w3.org/2005/Atom"}
    papers: list[dict[str, str]] = []
    for entry in root.findall("atom:entry", namespace):
        value = entry.findtext("atom:id", default="", namespaces=namespace)
        if "/abs/" in value:
            paper_id = value.rsplit("/abs/", maxsplit=1)[-1]
            title = " ".join(
                entry.findtext("atom:title", default="", namespaces=namespace).split()
            )
            category_node = entry.find("atom:category", namespace)
            category = ""
            if category_node is not None:
                category = str(category_node.attrib.get("term", ""))
            papers.append(
                {
                    "paper_id": paper_id,
                    "title": title,
                    "source_url": f"https://arxiv.org/pdf/{paper_id}.pdf",
                    "category": category,
                }
            )
    if len(papers) < max_results:
        raise RuntimeError(
            f"arXiv returned {len(papers)} papers; expected {max_results}. "
            f"Use the checked-in static manifest at {DEFAULT_PUBLIC_MANIFEST} "
            "or try live discovery again later."
        )
    return papers[:max_results]


def get_arxiv_with_retries(
    url: str, *, max_retries: int, backoff_seconds: float
) -> httpx.Response:
    """GET arXiv API with User-Agent and exponential backoff."""
    last_error: Exception | None = None
    headers = {"User-Agent": ARXIV_USER_AGENT}
    for attempt in range(max_retries + 1):
        try:
            response = httpx.get(url, timeout=30.0, follow_redirects=True, headers=headers)
            if response.status_code == 429:
                raise httpx.HTTPStatusError(
                    "arXiv API rate limit hit (HTTP 429)",
                    request=response.request,
                    response=response,
                )
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            sleep_for = backoff_seconds * (2**attempt)
            time.sleep(sleep_for)
    raise RuntimeError(
        "Live arXiv discovery failed after retries. "
        f"Use the checked-in static manifest at {DEFAULT_PUBLIC_MANIFEST}; "
        "live discovery can be rate limited by export.arxiv.org."
    ) from last_error


if __name__ == "__main__":
    main()
