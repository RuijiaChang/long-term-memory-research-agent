"""Extract structured text from research paper PDFs."""

from __future__ import annotations

import re
from io import BytesIO

from paper_ingestion.models import PaperMetadata, PaperSection, ParsedPaper

SECTION_RE = re.compile(
    r"^\s*(?:(?:\d+|[IVX]+)\.?\s+)?"
    r"(Abstract|Introduction|Background|Related Work|Methodology|Methods|Method|"
    r"Approach|Experiments|Experimental Setup|Results|Evaluation|Discussion|"
    r"Conclusion|Conclusions|Limitations|Acknowledgements?|References)\s*$",
    re.IGNORECASE,
)


def parse_pdf(
    pdf_bytes: bytes,
    *,
    paper_id: str,
    source_url: str,
    metadata: PaperMetadata | None = None,
) -> ParsedPaper:
    """Parse a PDF into metadata and section text."""
    text = extract_pdf_text(pdf_bytes)
    fallback = infer_metadata(text, paper_id=paper_id, source_url=source_url)
    merged = _merge_metadata(metadata, fallback)
    sections = split_sections(text)
    merged.references = extract_references(sections)
    return ParsedPaper(metadata=merged, sections=sections)


def parse_text(
    text: str,
    *,
    paper_id: str,
    source_url: str,
    metadata: PaperMetadata | None = None,
) -> ParsedPaper:
    """Parse plain-text fixture papers into metadata and section text."""
    fallback = infer_metadata(text, paper_id=paper_id, source_url=source_url)
    merged = _merge_metadata(metadata, fallback)
    sections = split_sections(text)
    merged.references = extract_references(sections)
    return ParsedPaper(metadata=merged, sections=sections)


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes."""
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(page for page in pages if page).strip()


def infer_metadata(text: str, *, paper_id: str, source_url: str) -> PaperMetadata:
    """Infer title, authors, and abstract from extracted text."""
    lines = [_clean_line(line) for line in text.splitlines()]
    lines = [line for line in lines if line]
    title = lines[0] if lines else paper_id
    abstract = _extract_abstract(text)
    authors = _infer_authors(lines)
    return PaperMetadata(
        paper_id=paper_id,
        source_url=source_url,
        title=title,
        authors=authors,
        abstract=abstract,
    )


def split_sections(text: str) -> list[PaperSection]:
    """Split paper text into coarse sections using common academic headings."""
    lines = text.splitlines()
    sections: list[PaperSection] = []
    current_name = "front_matter"
    current_lines: list[str] = []

    for line in lines:
        cleaned = _clean_line(line)
        heading = _heading_name(cleaned)
        if heading:
            _append_section(sections, current_name, current_lines)
            current_name = heading
            current_lines = []
            continue
        current_lines.append(line)

    _append_section(sections, current_name, current_lines)
    return sections or [PaperSection(name="full_text", text=text)]


def extract_references(sections: list[PaperSection]) -> list[str]:
    """Extract individual reference strings when a references section exists."""
    references_text = ""
    for section in sections:
        if section.name.lower() == "references":
            references_text = section.text
            break
    if not references_text:
        return []

    refs = re.split(r"\n\s*(?:\[\d+\]|\d+\.)\s+", "\n" + references_text)
    return [" ".join(ref.split()) for ref in refs if len(ref.split()) > 3]


def _extract_abstract(text: str) -> str:
    match = re.search(
        r"\bAbstract\b\s*(.*?)(?=\n\s*(?:1\.?\s+)?Introduction\b)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return ""
    return " ".join(match.group(1).split())


def _infer_authors(lines: list[str]) -> list[str]:
    if len(lines) < 2:
        return []
    candidate = lines[1]
    if "@" in candidate or len(candidate.split()) > 40:
        return []
    parts = re.split(r"\s*,\s*|\s+ and \s+", candidate)
    return [part.strip() for part in parts if part.strip()]


def _merge_metadata(
    preferred: PaperMetadata | None, fallback: PaperMetadata
) -> PaperMetadata:
    if preferred is None:
        return fallback
    return PaperMetadata(
        paper_id=preferred.paper_id or fallback.paper_id,
        source_url=preferred.source_url or fallback.source_url,
        title=preferred.title or fallback.title,
        authors=preferred.authors or fallback.authors,
        abstract=preferred.abstract or fallback.abstract,
    )


def _heading_name(line: str) -> str | None:
    match = SECTION_RE.match(line)
    if not match:
        return None
    return match.group(1).lower().replace(" ", "_")


def _append_section(
    sections: list[PaperSection], name: str, lines: list[str]
) -> None:
    text = "\n".join(lines).strip()
    if text:
        sections.append(PaperSection(name=name, text=text))


def _clean_line(line: str) -> str:
    return " ".join(line.strip().split())
