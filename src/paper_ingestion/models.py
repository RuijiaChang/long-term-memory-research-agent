"""Data models for paper ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PaperSource:
    """A resolved paper source."""

    paper_id: str
    source_url: str
    original: str


@dataclass
class PaperMetadata:
    """Metadata extracted from an arXiv paper."""

    paper_id: str
    source_url: str
    title: str = ""
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    references: list[str] = field(default_factory=list)


@dataclass
class PaperSection:
    """A logical section extracted from a paper."""

    name: str
    text: str


@dataclass
class PaperChunk:
    """A chunk ready to store in the vector database."""

    text: str
    metadata: dict[str, str]


@dataclass
class ParsedPaper:
    """Parsed paper content and metadata."""

    metadata: PaperMetadata
    sections: list[PaperSection]


@dataclass
class IngestionResult:
    """Summary of an ingested paper."""

    paper_id: str
    title: str
    authors: list[str]
    abstract: str
    references: list[str]
    chunks: int
    source_url: str
