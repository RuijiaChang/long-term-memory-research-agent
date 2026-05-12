import os
import asyncio
import importlib
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.integration


def _require_docker_services() -> None:
    if not os.environ.get("POSTGRES_DSN") and not os.environ.get("DATABASE_URL"):
        pytest.skip("POSTGRES_DSN or DATABASE_URL is required for Docker integration tests")
    if not os.environ.get("REDIS_URL"):
        pytest.skip("REDIS_URL is required for Docker integration tests")


def test_health_checks_postgres_redis_and_chroma() -> None:
    _require_docker_services()
    pytest.importorskip("chromadb")
    pytest.importorskip("psycopg")
    pytest.importorskip("redis")

    from shared.health import health_report

    report = health_report()

    assert report["status"] == "ok"
    assert report["services"]["postgres"]["status"] == "ok"
    assert report["services"]["redis"]["status"] == "ok"
    assert report["services"]["chroma"]["status"] == "ok"


def test_ingest_fixture_into_chroma_and_retrieve_expected_terms(tmp_path: Path) -> None:
    pytest.importorskip("langchain_chroma")
    pytest.importorskip("langchain_core")

    from paper_ingestion.pipeline import ingest_papers
    from paper_ingestion.store import ChromaPaperStore

    fixture = Path("tests/fixtures/fixture_paper.txt").resolve()
    results = ingest_papers(
        [str(fixture)],
        persist_directory=str(tmp_path / "chroma"),
        collection_name="fixture_papers",
        embedding_model="test/deterministic",
        chunk_size=350,
        chunk_overlap=50,
    )
    store = ChromaPaperStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="fixture_papers",
        embedding_model="test/deterministic",
    )

    docs = store.similarity_search("neuro-symbolic retrieval checkpoint rollback", k=3)
    joined = "\n".join(doc.page_content for doc in docs)

    assert results[0].chunks > 0
    assert "neuro-symbolic retrieval" in joined
    assert "checkpoint rollback" in joined
    assert all(doc.metadata["paper_id"] == "fixture_paper" for doc in docs)
    assert all(doc.metadata["chunk_id"] for doc in docs)


def test_redis_midterm_and_postgres_longterm_memory_persist() -> None:
    _require_docker_services()
    pytest.importorskip("psycopg")
    pytest.importorskip("redis")

    from shared.memory import (
        MemoryContext,
        ShortTermMemory,
        update_memory_after_answer,
    )

    context = MemoryContext(
        short_term=ShortTermMemory(
            thread_id="integration-thread",
            active_paper="fixture_paper",
            current_question="What is the fixture paper about?",
            recently_retrieved_chunk_ids=["fixture_paper:introduction:0"],
        )
    )
    updated = update_memory_after_answer(
        messages=[("user", "What is the fixture paper about?")],
        documents=[],
        answer="It is about deterministic retrieval.",
        memory_context=context,
        config={
            "configurable": {
                "user_id": "integration-user",
                "memory_redis_url": os.environ["REDIS_URL"],
                "memory_postgres_dsn": os.environ.get("POSTGRES_DSN")
                or os.environ["DATABASE_URL"],
            }
        },
        extracted_cards=[
            {
                "paper_id": "fixture_paper",
                "title": "A Deterministic Fixture Paper for Retrieval Tests",
            }
        ],
    )

    assert updated.mid_term.recent_reading_sessions
    assert "fixture_paper" in updated.long_term.paper_memory_cards


def test_trace_logs_and_replay_are_written() -> None:
    _require_docker_services()
    pytest.importorskip("psycopg")

    from shared.tracing import PostgresTraceLogger, TraceRecord, replay_timeline

    dsn = os.environ.get("POSTGRES_DSN") or os.environ["DATABASE_URL"]
    logger = PostgresTraceLogger(dsn)
    logger.log(
        TraceRecord(
            run_id="integration-run",
            thread_id="integration-thread",
            node_name="conduct_research",
            input_summary="input",
            output_summary="output",
            retrieved_chunk_ids=["fixture_paper:introduction:0"],
            latency_ms=5,
            status="ok",
        )
    )

    records = logger.replay(run_id="integration-run")
    timeline = replay_timeline(records)

    assert any(record.node_name == "conduct_research" for record in records)
    assert "fixture_paper:introduction:0" in timeline


def test_task_scheduling_lifecycle() -> None:
    _require_docker_services()
    pytest.importorskip("psycopg")

    from shared.tasks import PostgresTaskScheduler

    dsn = os.environ.get("POSTGRES_DSN") or os.environ["DATABASE_URL"]
    scheduler = PostgresTaskScheduler(dsn)
    task = scheduler.create_reading_task(
        user_id="integration-user",
        paper_id="fixture_paper",
        title="Fixture Paper",
        next_action="read methods",
        due_at="2026-05-18T09:00:00Z",
        recurrence="weekly",
    )
    updated = scheduler.update_task_status(
        task_id=task.task_id,
        status="in_progress",
        next_action="write critique",
    )
    advanced = scheduler.advance_recurring_task(task_id=task.task_id)

    assert updated.status == "in_progress"
    assert updated.next_action == "write critique"
    assert advanced.recurrence == "weekly"
    assert advanced.due_at


def test_graph_checkpoint_and_rollback_with_mock_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("langchain_core")
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_chroma")

    from langchain_core.messages import AIMessage

    from paper_ingestion.pipeline import ingest_papers
    from shared.checkpointing import list_checkpoints, restore_checkpoint

    class FakeModel:
        def __init__(self) -> None:
            self.schema = None

        def with_structured_output(self, schema):
            clone = FakeModel()
            clone.schema = schema
            return clone

        async def ainvoke(self, messages):
            if self.schema is None:
                return AIMessage(
                    content=(
                        "The fixture paper studies deterministic retrieval and "
                        "checkpoint rollback for memory research agents."
                    )
                )
            annotations = getattr(self.schema, "__annotations__", {})
            if "type" in annotations:
                return {"type": "paper", "logic": "fixture paper QA"}
            if "steps" in annotations:
                return {"steps": ["Find deterministic retrieval and checkpoint rollback evidence"]}
            if "queries" in annotations:
                return {"queries": ["neuro-symbolic retrieval checkpoint rollback fixture"]}
            if "cards" in annotations:
                return {
                    "cards": [
                        {
                            "paper_id": "fixture_paper",
                            "title": "A Deterministic Fixture Paper for Retrieval Tests",
                            "authors": [],
                            "abstract": "",
                            "main_claims": ["deterministic retrieval supports tests"],
                            "methods": [],
                            "key_results": [],
                            "limitations": [],
                            "open_questions": [],
                            "references": [],
                            "source_url": "",
                        }
                    ]
                }
            return {}

    fixture = Path("tests/fixtures/fixture_paper.txt").resolve()
    chroma_dir = tmp_path / "chroma"
    ingest_papers(
        [str(fixture)],
        persist_directory=str(chroma_dir),
        collection_name="fixture_graph",
        embedding_model="test/deterministic",
        chunk_size=350,
        chunk_overlap=50,
    )

    monkeypatch.delenv("LANGGRAPH_CHECKPOINT_POSTGRES_DSN", raising=False)
    sys.modules.pop("retrieval_graph.graph", None)
    graph_module = importlib.import_module("retrieval_graph.graph")
    researcher_module = importlib.import_module("retrieval_graph.researcher_graph.graph")

    monkeypatch.setattr(graph_module, "load_chat_model", lambda model: FakeModel())
    monkeypatch.setattr(researcher_module, "load_chat_model", lambda model: FakeModel())

    config = {
        "configurable": {
            "thread_id": "checkpoint-thread",
            "user_id": "checkpoint-user",
            "retriever_provider": "chroma",
            "embedding_model": "test/deterministic",
            "chroma_persist_directory": str(chroma_dir),
            "chroma_collection_name": "fixture_graph",
        }
    }
    result = asyncio.run(
        graph_module.graph.ainvoke(
            {"messages": [("user", "What does the fixture paper study?")]},
            config,
        )
    )
    checkpoints = list_checkpoints(graph_module.graph, "checkpoint-thread")

    assert result["messages"][-1].content
    assert checkpoints

    checkpoint_id = checkpoints[0].checkpoint_id
    graph_module.graph.update_state(
        config,
        {
            "memory_context": {
                "long_term": {
                    "paper_memory_cards": {
                        "fixture_paper": {"title": "CORRUPTED"}
                    }
                }
            }
        },
    )
    restored = restore_checkpoint(
        graph_module.graph,
        thread_id="checkpoint-thread",
        checkpoint_id=checkpoint_id,
    )

    assert "CORRUPTED" not in str(restored)
