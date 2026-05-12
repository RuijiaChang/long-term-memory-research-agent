"""PostgreSQL-backed reading task scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional


@dataclass
class ReadingTask:
    """A scheduled paper reading or review task."""

    task_id: str
    user_id: str
    paper_id: str
    title: str = ""
    status: str = "pending"
    next_action: str = "read"
    due_at: str = ""
    recurrence: str = ""
    created_at: str = ""
    updated_at: str = ""


class PostgresTaskScheduler:
    """Simple PostgreSQL task scheduler for paper review workflows."""

    def __init__(self, postgres_dsn: str) -> None:
        self.postgres_dsn = postgres_dsn

    def create_reading_task(
        self,
        *,
        user_id: str,
        paper_id: str,
        title: str = "",
        next_action: str = "read",
        due_at: str = "",
        recurrence: str = "",
    ) -> ReadingTask:
        """Create a reading/review task."""
        import psycopg

        with psycopg.connect(self.postgres_dsn) as conn:
            ensure_task_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO research_reading_tasks
                        (user_id, paper_id, title, status, next_action, due_at, recurrence)
                    VALUES (%s, %s, %s, 'pending', %s, NULLIF(%s, '')::timestamptz, %s)
                    RETURNING task_id, user_id, paper_id, title, status,
                              next_action, due_at, recurrence, created_at, updated_at
                    """,
                    (user_id, paper_id, title, next_action, due_at, recurrence),
                )
                row = cur.fetchone()
        return _task_from_row(row)

    def update_task_status(
        self,
        *,
        task_id: str,
        status: str,
        next_action: str = "",
    ) -> ReadingTask:
        """Update task status and next action."""
        import psycopg

        with psycopg.connect(self.postgres_dsn) as conn:
            ensure_task_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE research_reading_tasks
                    SET status = %s,
                        next_action = COALESCE(NULLIF(%s, ''), next_action),
                        updated_at = NOW()
                    WHERE task_id = %s
                    RETURNING task_id, user_id, paper_id, title, status,
                              next_action, due_at, recurrence, created_at, updated_at
                    """,
                    (status, next_action, task_id),
                )
                row = cur.fetchone()
        if row is None:
            raise ValueError(f"Unknown reading task: {task_id}")
        return _task_from_row(row)

    def due_tasks(self, *, user_id: str, now: Optional[str] = None) -> list[ReadingTask]:
        """List due pending/active tasks."""
        import psycopg

        with psycopg.connect(self.postgres_dsn) as conn:
            ensure_task_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT task_id, user_id, paper_id, title, status,
                           next_action, due_at, recurrence, created_at, updated_at
                    FROM research_reading_tasks
                    WHERE user_id = %s
                      AND status IN ('pending', 'in_progress')
                      AND (due_at IS NULL OR due_at <= COALESCE(NULLIF(%s, '')::timestamptz, NOW()))
                    ORDER BY due_at NULLS FIRST, created_at ASC
                    """,
                    (user_id, now or ""),
                )
                rows = cur.fetchall()
        return [_task_from_row(row) for row in rows]

    def advance_recurring_task(self, *, task_id: str) -> ReadingTask:
        """Advance a recurring review task to its next due date."""
        task = self.update_task_status(task_id=task_id, status="pending")
        if not task.recurrence:
            return task
        next_due = next_due_at(task.due_at, task.recurrence)
        import psycopg

        with psycopg.connect(self.postgres_dsn) as conn:
            ensure_task_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE research_reading_tasks
                    SET due_at = %s::timestamptz,
                        updated_at = NOW()
                    WHERE task_id = %s
                    RETURNING task_id, user_id, paper_id, title, status,
                              next_action, due_at, recurrence, created_at, updated_at
                    """,
                    (next_due, task_id),
                )
                row = cur.fetchone()
        return _task_from_row(row)


def ensure_task_schema(conn: Any) -> None:
    """Create task scheduler table if needed."""
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS research_reading_tasks (
                task_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                user_id TEXT NOT NULL,
                paper_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                next_action TEXT NOT NULL DEFAULT 'read',
                due_at TIMESTAMPTZ,
                recurrence TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS research_reading_tasks_due_idx
            ON research_reading_tasks (user_id, status, due_at)
            """
        )


def next_due_at(current_due_at: str, recurrence: str) -> str:
    """Calculate next due date for simple recurring tasks."""
    base = _parse_datetime(current_due_at) if current_due_at else datetime.now(timezone.utc)
    match recurrence:
        case "daily":
            next_due = base + timedelta(days=1)
        case "weekly":
            next_due = base + timedelta(weeks=1)
        case "monthly":
            next_due = base + timedelta(days=30)
        case _:
            next_due = base
    return next_due.isoformat()


def _parse_datetime(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _task_from_row(row: Any) -> ReadingTask:
    return ReadingTask(
        task_id=str(row[0]),
        user_id=row[1],
        paper_id=row[2],
        title=row[3] or "",
        status=row[4] or "",
        next_action=row[5] or "",
        due_at=row[6].isoformat() if row[6] else "",
        recurrence=row[7] or "",
        created_at=row[8].isoformat() if row[8] else "",
        updated_at=row[9].isoformat() if row[9] else "",
    )
