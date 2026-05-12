from paper_ingestion.chunker import chunk_paper
from paper_ingestion.models import PaperMetadata, PaperSection, ParsedPaper
from paper_ingestion.parser import extract_references, infer_metadata, split_sections
from paper_ingestion.sources import resolve_source


def test_resolve_arxiv_id_to_pdf_url() -> None:
    source = resolve_source("1706.03762")

    assert source.paper_id == "1706.03762"
    assert source.source_url == "https://arxiv.org/pdf/1706.03762.pdf"


def test_resolve_arxiv_abs_url_to_pdf_url() -> None:
    source = resolve_source("https://arxiv.org/abs/1706.03762")

    assert source.paper_id == "1706.03762"
    assert source.source_url == "https://arxiv.org/pdf/1706.03762.pdf"


def test_split_sections_and_references() -> None:
    text = """A Useful Paper
Jane Doe, John Smith

Abstract
This paper studies useful things.

1 Introduction
The first section.

Methods
The method section.

References
[1] A. Author. A cited paper.
[2] B. Author. Another cited paper.
"""

    sections = split_sections(text)
    section_names = [section.name for section in sections]

    assert "abstract" in section_names
    assert "introduction" in section_names
    assert "methods" in section_names
    assert "references" in section_names
    assert len(extract_references(sections)) == 2


def test_infer_metadata_from_text() -> None:
    metadata = infer_metadata(
        """A Useful Paper
Jane Doe, John Smith

Abstract
This paper studies useful things.

Introduction
The first section.
""",
        paper_id="1234.56789",
        source_url="https://arxiv.org/pdf/1234.56789.pdf",
    )

    assert metadata.title == "A Useful Paper"
    assert metadata.authors == ["Jane Doe", "John Smith"]
    assert metadata.abstract == "This paper studies useful things."


def test_chunk_paper_metadata_fields() -> None:
    paper = ParsedPaper(
        metadata=PaperMetadata(
            paper_id="1234.56789",
            source_url="https://arxiv.org/pdf/1234.56789.pdf",
            title="A Useful Paper",
        ),
        sections=[PaperSection(name="introduction", text="x" * 1800)],
    )

    chunks = chunk_paper(paper, chunk_size=1000, chunk_overlap=100)

    assert len(chunks) == 2
    assert chunks[0].metadata == {
        "paper_id": "1234.56789",
        "title": "A Useful Paper",
        "section": "introduction",
        "chunk_id": "1234.56789:introduction:0",
        "source_url": "https://arxiv.org/pdf/1234.56789.pdf",
    }
