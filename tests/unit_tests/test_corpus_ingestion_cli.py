import argparse
import json
from pathlib import Path

import httpx
import pytest


def test_static_public_manifest_has_100_metadata_records() -> None:
    manifest = Path("data/corpus/public_ai_llm_agent_rag_100.json")
    payload = json.loads(manifest.read_text())

    assert len(payload) == 100
    assert all(
        {"paper_id", "title", "source_url", "category"}.issubset(item)
        for item in payload
    )
    assert all(item["source_url"].startswith("https://arxiv.org/pdf/") for item in payload)


def test_manifest_resolution_uses_static_metadata_sources() -> None:
    from scripts.ingest_corpus import read_manifest

    sources = read_manifest(Path("data/corpus/public_ai_llm_agent_rag_100.json"))

    assert len(sources) == 100
    assert sources[0] == "https://arxiv.org/pdf/1706.03762.pdf"


def test_live_arxiv_discovery_retries_429_and_suggests_static_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import ingest_corpus

    calls = 0

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        request = httpx.Request("GET", "https://export.arxiv.org/api/query")
        response = httpx.Response(429, request=request)
        return response

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(ingest_corpus.time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError, match="static manifest"):
        ingest_corpus.discover_public_arxiv_papers(
            max_results=100,
            max_retries=2,
            backoff_seconds=0.01,
        )

    assert calls == 3


def test_live_manifest_generation_requires_explicit_network() -> None:
    from scripts.ingest_corpus import resolve_sources

    args = argparse.Namespace(
        write_manifest_live=True,
        write_manifest=False,
        manifest=None,
        max_public_papers=100,
        max_retries=0,
        backoff_seconds=0.01,
        demo_dir=Path("data/demo_papers"),
    )

    with pytest.raises(ValueError, match="requires --allow-network"):
        resolve_sources(args, allow_network=False)
