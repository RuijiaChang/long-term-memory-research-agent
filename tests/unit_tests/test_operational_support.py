from datetime import datetime, timezone
from types import SimpleNamespace

from shared.checkpointing import list_checkpoints
from shared.tasks import next_due_at
from shared.tracing import TraceRecord, replay_timeline


def test_replay_timeline_shows_chunks_and_memory_cards() -> None:
    timeline = replay_timeline(
        [
            TraceRecord(
                run_id="run-1",
                thread_id="thread-1",
                node_name="conduct_research",
                input_summary='{"steps": ["find limitations"]}',
                output_summary='{"documents": 2}',
                retrieved_chunk_ids=["p1:introduction:0", "p1:limitations:1"],
                tool_name="retriever",
                latency_ms=25,
                status="ok",
                timestamp="2026-05-11T00:00:00Z",
            ),
            TraceRecord(
                run_id="run-1",
                thread_id="thread-1",
                node_name="update_memory",
                memory_update_ids=["p1"],
                tool_name="memory",
                latency_ms=10,
                status="ok",
                timestamp="2026-05-11T00:00:01Z",
            ),
        ]
    )

    assert "conduct_research" in timeline
    assert "chunks: p1:introduction:0, p1:limitations:1" in timeline
    assert "memory cards: p1" in timeline


def test_next_due_at_supports_recurring_reviews() -> None:
    assert (
        next_due_at("2026-05-11T00:00:00+00:00", "weekly")
        == "2026-05-18T00:00:00+00:00"
    )
    assert (
        next_due_at("2026-05-11T00:00:00+00:00", "daily")
        == "2026-05-12T00:00:00+00:00"
    )


def test_list_checkpoints_reads_langgraph_snapshot_metadata() -> None:
    snapshot = SimpleNamespace(
        config={"configurable": {"checkpoint_id": "checkpoint-1"}},
        next=("respond",),
        metadata={"created_at": datetime(2026, 5, 11, tzinfo=timezone.utc)},
    )
    graph = SimpleNamespace(get_state_history=lambda config: [snapshot])

    checkpoints = list_checkpoints(graph, "thread-1")

    assert checkpoints[0].thread_id == "thread-1"
    assert checkpoints[0].checkpoint_id == "checkpoint-1"
    assert checkpoints[0].next_nodes == ["respond"]
