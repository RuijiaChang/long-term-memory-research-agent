"""FastAPI endpoint for paper ingestion."""

from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel, Field

from paper_ingestion.pipeline import ingest_papers
from paper_ingestion.store import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDING_MODEL,
)
from shared.health import health_report
from shared.tasks import PostgresTaskScheduler
from shared.tracing import PostgresTraceLogger, replay_timeline

app = FastAPI(title="arXiv Paper Ingestion API")


class IngestRequest(BaseModel):
    """Request body for paper ingestion."""

    sources: list[str] = Field(..., min_length=1)
    persist_directory: str = DEFAULT_CHROMA_DIR
    collection_name: str = DEFAULT_COLLECTION
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = 1600
    chunk_overlap: int = 200


class TaskRequest(BaseModel):
    """Request body for creating a reading task."""

    user_id: str
    paper_id: str
    title: str = ""
    next_action: str = "read"
    due_at: str = ""
    recurrence: str = ""


class TaskStatusRequest(BaseModel):
    """Request body for updating a reading task."""

    status: str
    next_action: str = ""


@app.get("/health")
def health() -> dict[str, object]:
    """Return backend health."""
    return health_report()


@app.post("/ingest")
def ingest(request: IngestRequest) -> dict[str, object]:
    """Ingest arXiv IDs or PDF URLs into ChromaDB."""
    results = ingest_papers(
        request.sources,
        persist_directory=request.persist_directory,
        collection_name=request.collection_name,
        embedding_model=request.embedding_model,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )
    return {"results": [result.__dict__ for result in results]}


@app.get("/trace/{run_id}/replay")
def replay_trace(run_id: str) -> dict[str, object]:
    """Replay a structured trace timeline for a run."""
    logger = PostgresTraceLogger(_postgres_dsn())
    records = logger.replay(run_id=run_id)
    return {
        "run_id": run_id,
        "timeline": replay_timeline(records),
        "steps": [record.__dict__ for record in records],
    }


@app.post("/tasks")
def create_task(request: TaskRequest) -> dict[str, object]:
    """Create a reading task."""
    task = PostgresTaskScheduler(_postgres_dsn()).create_reading_task(
        user_id=request.user_id,
        paper_id=request.paper_id,
        title=request.title,
        next_action=request.next_action,
        due_at=request.due_at,
        recurrence=request.recurrence,
    )
    return task.__dict__


@app.patch("/tasks/{task_id}")
def update_task(task_id: str, request: TaskStatusRequest) -> dict[str, object]:
    """Update a reading task status."""
    task = PostgresTaskScheduler(_postgres_dsn()).update_task_status(
        task_id=task_id,
        status=request.status,
        next_action=request.next_action,
    )
    return task.__dict__


@app.post("/tasks/{task_id}/advance")
def advance_task(task_id: str) -> dict[str, object]:
    """Advance a recurring reading task."""
    task = PostgresTaskScheduler(_postgres_dsn()).advance_recurring_task(task_id=task_id)
    return task.__dict__


def _postgres_dsn() -> str:
    dsn = os.environ.get("POSTGRES_DSN") or os.environ.get("DATABASE_URL")
    if not dsn:
        raise RuntimeError("POSTGRES_DSN or DATABASE_URL is required")
    return dsn
