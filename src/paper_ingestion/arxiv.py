"""Best-effort arXiv metadata lookup."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx

from paper_ingestion.models import PaperMetadata

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def fetch_arxiv_metadata(paper_id: str, source_url: str) -> PaperMetadata | None:
    """Fetch title, authors, and abstract from the public arXiv API."""
    try:
        response = httpx.get(
            ARXIV_API_URL,
            params={"id_list": paper_id},
            timeout=15.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        root = ET.fromstring(response.text)
    except Exception:
        return None

    entry = root.find("atom:entry", ATOM_NS)
    if entry is None:
        return None

    title = _text(entry, "atom:title")
    abstract = _text(entry, "atom:summary")
    authors = [
        _text(author, "atom:name")
        for author in entry.findall("atom:author", ATOM_NS)
        if _text(author, "atom:name")
    ]
    return PaperMetadata(
        paper_id=paper_id,
        source_url=source_url,
        title=_clean(title),
        authors=authors,
        abstract=_clean(abstract),
    )


def _text(element: ET.Element, path: str) -> str:
    found = element.find(path, ATOM_NS)
    return found.text or "" if found is not None else ""


def _clean(value: str) -> str:
    return " ".join(value.split())
