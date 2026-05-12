"""Resolve and load paper PDFs from arXiv IDs or PDF URLs."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

from paper_ingestion.models import PaperSource

ARXIV_PDF_BASE_URL = "https://arxiv.org/pdf"
ARXIV_ID_RE = re.compile(
    r"(?P<id>(?:[a-z-]+(?:\.[A-Z]{2})?/\d{7})|(?:\d{4}\.\d{4,5})(?:v\d+)?)",
    re.IGNORECASE,
)


def resolve_source(value: str) -> PaperSource:
    """Resolve an arXiv ID, arXiv URL, PDF URL, or local PDF path."""
    value = value.strip()
    parsed = urlparse(value)

    if parsed.scheme in {"http", "https"}:
        paper_id = _paper_id_from_url(value)
        source_url = value
        if parsed.netloc.endswith("arxiv.org") and (
            parsed.path.startswith("/abs/") or parsed.path.startswith("/pdf/")
        ):
            source_url = f"{ARXIV_PDF_BASE_URL}/{paper_id}.pdf"
        return PaperSource(paper_id=paper_id, source_url=source_url, original=value)

    path = Path(value)
    if path.exists():
        return PaperSource(
            paper_id=path.stem,
            source_url=path.resolve().as_uri(),
            original=value,
        )

    match = ARXIV_ID_RE.search(value)
    if not match:
        raise ValueError(f"Could not resolve paper source: {value}")

    paper_id = normalize_arxiv_id(match.group("id"))
    return PaperSource(
        paper_id=paper_id,
        source_url=f"{ARXIV_PDF_BASE_URL}/{paper_id}.pdf",
        original=value,
    )


def normalize_arxiv_id(value: str) -> str:
    """Normalize an arXiv ID for storage."""
    return value.strip().removeprefix("arXiv:").removesuffix(".pdf")


def load_pdf_bytes(source: PaperSource, timeout: float = 30.0) -> bytes:
    """Load PDF bytes from a URL or local path."""
    parsed = urlparse(source.source_url)
    if parsed.scheme == "file":
        return Path(parsed.path).read_bytes()

    response = httpx.get(source.source_url, timeout=timeout, follow_redirects=True)
    response.raise_for_status()
    content_type = response.headers.get("content-type", "")
    if "pdf" not in content_type.lower() and not source.source_url.endswith(".pdf"):
        raise ValueError(f"Source did not look like a PDF: {source.source_url}")
    return response.content


def _paper_id_from_url(url: str) -> str:
    parsed = urlparse(url)
    match = ARXIV_ID_RE.search(parsed.path)
    if match:
        return normalize_arxiv_id(match.group("id"))
    name = Path(parsed.path).stem
    if not name:
        raise ValueError(f"Could not infer paper_id from URL: {url}")
    return normalize_arxiv_id(name)
