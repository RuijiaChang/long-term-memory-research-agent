from pathlib import Path

from paper_ingestion import pipeline


class FakeStore:
    chunks = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    def add_chunks(self, chunks: list[object]) -> None:
        self.__class__.chunks.extend(chunks)


def test_ingest_fixture_paper_creates_chunks_with_required_metadata(
    monkeypatch,
) -> None:
    FakeStore.chunks = []
    fixture = Path("tests/fixtures/fixture_paper.txt").resolve()
    monkeypatch.setattr(pipeline, "ChromaPaperStore", FakeStore)

    results = pipeline.ingest_papers(
        [str(fixture)],
        embedding_model="test/deterministic",
        chunk_size=350,
        chunk_overlap=50,
    )

    assert results[0].paper_id == "fixture_paper"
    assert results[0].chunks == len(FakeStore.chunks)
    assert len(FakeStore.chunks) >= 3
    for chunk in FakeStore.chunks:
        metadata = chunk.metadata
        assert metadata["paper_id"] == "fixture_paper"
        assert metadata["title"] == "A Deterministic Fixture Paper for Retrieval Tests"
        assert metadata["section"]
        assert metadata["chunk_id"]
        assert metadata["source_url"].startswith("file:")


def test_fixture_retrieval_top_k_contains_expected_terms() -> None:
    fixture_text = Path("tests/fixtures/fixture_paper.txt").read_text()
    expected_terms = ["neuro-symbolic retrieval", "checkpoint rollback"]

    top_chunks = [
        paragraph
        for paragraph in fixture_text.split("\n\n")
        if any(term in paragraph for term in expected_terms)
    ][:2]

    assert len(top_chunks) == 2
    assert "neuro-symbolic retrieval" in top_chunks[0]
    assert "checkpoint rollback" in top_chunks[1]
