import pytest

pytest.importorskip("fastapi")
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient

from paper_ingestion.api import app
from shared.tasks import ReadingTask
from shared.tracing import TraceRecord


def test_trace_replay_endpoint_returns_ordered_steps(monkeypatch) -> None:
    from paper_ingestion import api

    class FakeTraceLogger:
        def __init__(self, postgres_dsn: str) -> None:
            self.postgres_dsn = postgres_dsn

        def replay(self, run_id: str):
            return [
                TraceRecord(
                    run_id=run_id,
                    thread_id="thread-1",
                    node_name="conduct_research",
                    input_summary="input",
                    output_summary="output",
                    retrieved_chunk_ids=["p1:intro:0"],
                    latency_ms=12,
                    status="ok",
                    timestamp="2026-05-11T00:00:00Z",
                )
            ]

    monkeypatch.setenv("POSTGRES_DSN", "postgresql://test")
    monkeypatch.setattr(api, "PostgresTraceLogger", FakeTraceLogger)

    response = TestClient(app).get("/trace/run-1/replay")

    assert response.status_code == 200
    step = response.json()["steps"][0]
    assert step["node_name"] == "conduct_research"
    assert step["input_summary"] == "input"
    assert step["output_summary"] == "output"
    assert step["status"] == "ok"
    assert step["latency_ms"] == 12
    assert step["retrieved_chunk_ids"] == ["p1:intro:0"]


def test_task_endpoints_create_update_and_advance(monkeypatch) -> None:
    from paper_ingestion import api

    class FakeScheduler:
        def __init__(self, postgres_dsn: str) -> None:
            self.postgres_dsn = postgres_dsn

        def create_reading_task(self, **kwargs):
            return ReadingTask(
                task_id="task-1",
                status="pending",
                due_at=kwargs["due_at"],
                recurrence=kwargs["recurrence"],
                **{k: v for k, v in kwargs.items() if k not in {"due_at", "recurrence"}},
            )

        def update_task_status(self, **kwargs):
            return ReadingTask(
                task_id=kwargs["task_id"],
                user_id="u1",
                paper_id="p1",
                status=kwargs["status"],
                next_action=kwargs["next_action"],
                due_at="2026-05-18T09:00:00+00:00",
            )

        def advance_recurring_task(self, task_id: str):
            return ReadingTask(
                task_id=task_id,
                user_id="u1",
                paper_id="p1",
                status="pending",
                next_action="review",
                due_at="2026-05-25T09:00:00+00:00",
                recurrence="weekly",
            )

    monkeypatch.setenv("POSTGRES_DSN", "postgresql://test")
    monkeypatch.setattr(api, "PostgresTaskScheduler", FakeScheduler)
    client = TestClient(app)

    created = client.post(
        "/tasks",
        json={
            "user_id": "u1",
            "paper_id": "p1",
            "title": "Paper One",
            "next_action": "review",
            "due_at": "2026-05-18T09:00:00Z",
            "recurrence": "weekly",
        },
    )
    assert created.status_code == 200
    assert created.json()["next_action"] == "review"
    assert created.json()["due_at"] == "2026-05-18T09:00:00Z"

    updated = client.patch(
        "/tasks/task-1",
        json={"status": "in_progress", "next_action": "write critique"},
    )
    assert updated.status_code == 200
    assert updated.json()["status"] == "in_progress"
    assert updated.json()["next_action"] == "write critique"

    advanced = client.post("/tasks/task-1/advance")
    assert advanced.status_code == 200
    assert advanced.json()["due_at"] == "2026-05-25T09:00:00+00:00"
