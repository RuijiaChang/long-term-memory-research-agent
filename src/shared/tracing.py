"""PostgreSQL trace logging and replay for graph runs."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Awaitable, Callable, Optional


@dataclass
class TraceRecord:
    """Single node/tool trace record."""

    run_id: str
    thread_id: str
    node_name: str
    input_summary: str = ""
    output_summary: str = ""
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    tool_name: str = ""
    latency_ms: int = 0
    status: str = "ok"
    error_type: str = ""
    memory_update_ids: list[str] = field(default_factory=list)
    timestamp: str = ""


class NullTraceLogger:
    """No-op trace logger used when PostgreSQL tracing is not configured."""

    def log(self, record: TraceRecord) -> None:
        return None


class PostgresTraceLogger:
    """PostgreSQL-backed structured trace logger."""

    def __init__(self, postgres_dsn: str) -> None:
        self.postgres_dsn = postgres_dsn

    def log(self, record: TraceRecord) -> None:
        import psycopg
        from psycopg.types.json import Jsonb

        with psycopg.connect(self.postgres_dsn) as conn:
            ensure_trace_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO research_trace_events (
                        run_id, thread_id, node_name, input_summary,
                        output_summary, retrieved_chunk_ids, tool_name,
                        latency_ms, status, error_type, memory_update_ids,
                        timestamp
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        COALESCE(%s::timestamptz, NOW())
                    )
                    """,
                    (
                        record.run_id,
                        record.thread_id,
                        record.node_name,
                        record.input_summary,
                        record.output_summary,
                        Jsonb(record.retrieved_chunk_ids),
                        record.tool_name,
                        record.latency_ms,
                        record.status,
                        record.error_type,
                        Jsonb(record.memory_update_ids),
                        record.timestamp or None,
                    ),
                )

    def replay(
        self, *, run_id: Optional[str] = None, thread_id: Optional[str] = None
    ) -> list[TraceRecord]:
        """Load trace records for replay."""
        import psycopg

        if not run_id and not thread_id:
            raise ValueError("run_id or thread_id is required")

        where = "run_id = %s" if run_id else "thread_id = %s"
        value = run_id or thread_id
        with psycopg.connect(self.postgres_dsn) as conn:
            ensure_trace_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT run_id, thread_id, node_name, input_summary,
                           output_summary, retrieved_chunk_ids, tool_name,
                           latency_ms, status, error_type, memory_update_ids,
                           timestamp
                    FROM research_trace_events
                    WHERE {where}
                    ORDER BY timestamp ASC, id ASC
                    """,
                    (value,),
                )
                rows = cur.fetchall()

        return [
            TraceRecord(
                run_id=row[0],
                thread_id=row[1],
                node_name=row[2],
                input_summary=row[3] or "",
                output_summary=row[4] or "",
                retrieved_chunk_ids=list(row[5] or []),
                tool_name=row[6] or "",
                latency_ms=int(row[7] or 0),
                status=row[8] or "",
                error_type=row[9] or "",
                memory_update_ids=list(row[10] or []),
                timestamp=str(row[11]),
            )
            for row in rows
        ]


def ensure_trace_schema(conn: Any) -> None:
    """Create trace table if needed."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS research_trace_events (
                id BIGSERIAL PRIMARY KEY,
                run_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                node_name TEXT NOT NULL,
                input_summary TEXT NOT NULL DEFAULT '',
                output_summary TEXT NOT NULL DEFAULT '',
                retrieved_chunk_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                tool_name TEXT NOT NULL DEFAULT '',
                latency_ms INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'ok',
                error_type TEXT NOT NULL DEFAULT '',
                memory_update_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS research_trace_events_run_idx
            ON research_trace_events (run_id, timestamp)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS research_trace_events_thread_idx
            ON research_trace_events (thread_id, timestamp)
            """
        )


def make_trace_logger(config: dict[str, Any]) -> NullTraceLogger | PostgresTraceLogger:
    """Create a trace logger from runnable config."""
    configurable = dict((config or {}).get("configurable") or {})
    dsn = configurable.get("trace_postgres_dsn") or configurable.get("memory_postgres_dsn")
    if not dsn:
        return NullTraceLogger()
    return PostgresTraceLogger(str(dsn))


def trace_node(
    node_name: str, *, tool_name: str = ""
) -> Callable[[Callable[..., Awaitable[dict[str, Any]]]], Callable[..., Awaitable[dict[str, Any]]]]:
    """Trace an async LangGraph node."""

    def decorator(
        func: Callable[..., Awaitable[dict[str, Any]]]
    ) -> Callable[..., Awaitable[dict[str, Any]]]:
        @wraps(func)
        async def wrapper(state: Any, *, config: dict[str, Any]) -> dict[str, Any]:
            started = time.perf_counter()
            logger = make_trace_logger(config)
            configurable = dict((config or {}).get("configurable") or {})
            run_id = str(configurable.get("run_id") or uuid.uuid4())
            thread_id = str(configurable.get("thread_id") or "")
            try:
                output = await func(state, config=config)
                logger.log(
                    TraceRecord(
                        run_id=run_id,
                        thread_id=thread_id,
                        node_name=node_name,
                        input_summary=summarize_state(state),
                        output_summary=summarize_value(output),
                        retrieved_chunk_ids=extract_chunk_ids(state, output),
                        tool_name=tool_name,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        status="ok",
                        memory_update_ids=extract_memory_update_ids(output),
                        timestamp=now_iso(),
                    )
                )
                return output
            except Exception as exc:
                logger.log(
                    TraceRecord(
                        run_id=run_id,
                        thread_id=thread_id,
                        node_name=node_name,
                        input_summary=summarize_state(state),
                        tool_name=tool_name,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        status="error",
                        error_type=type(exc).__name__,
                        timestamp=now_iso(),
                    )
                )
                raise

        return wrapper

    return decorator


def replay_timeline(records: list[TraceRecord]) -> str:
    """Render a past run as a readable timeline."""
    lines: list[str] = []
    for record in records:
        line = (
            f"{record.timestamp} [{record.status}] {record.node_name}"
            f" ({record.latency_ms} ms)"
        )
        if record.tool_name:
            line += f" tool={record.tool_name}"
        lines.append(line)
        if record.input_summary:
            lines.append(f"  input: {record.input_summary}")
        if record.output_summary:
            lines.append(f"  output: {record.output_summary}")
        if record.retrieved_chunk_ids:
            lines.append(f"  chunks: {', '.join(record.retrieved_chunk_ids)}")
        if record.memory_update_ids:
            lines.append(f"  memory cards: {', '.join(record.memory_update_ids)}")
        if record.error_type:
            lines.append(f"  error: {record.error_type}")
    return "\n".join(lines)


def summarize_state(state: Any) -> str:
    """Summarize node input state without storing full prompts/documents."""
    messages = getattr(state, "messages", [])
    steps = getattr(state, "steps", [])
    active_paper = getattr(state, "active_paper", "")
    return json.dumps(
        {
            "messages": len(messages or []),
            "steps": list(steps or [])[:3],
            "active_paper": active_paper,
        },
        sort_keys=True,
    )


def summarize_value(value: Any) -> str:
    """Summarize node output."""
    if not isinstance(value, dict):
        return str(value)[:500]
    summary: dict[str, Any] = {}
    for key, item in value.items():
        if key == "documents":
            summary[key] = len(item or [])
        elif key == "messages":
            summary[key] = len(item or [])
        elif key == "memory_context":
            summary[key] = "updated"
        else:
            summary[key] = item
    return json.dumps(summary, default=str, sort_keys=True)[:1000]


def extract_chunk_ids(state: Any, output: dict[str, Any]) -> list[str]:
    """Extract retrieved chunk IDs from output docs or state docs."""
    docs = output.get("documents") or getattr(state, "documents", [])
    ids = []
    for doc in docs or []:
        metadata = getattr(doc, "metadata", {}) or {}
        chunk_id = metadata.get("chunk_id")
        if chunk_id:
            ids.append(str(chunk_id))
    return ids


def extract_memory_update_ids(output: dict[str, Any]) -> list[str]:
    """Extract updated paper-memory-card IDs from node output."""
    context = output.get("memory_context") or {}
    long_term = context.get("long_term", {}) if isinstance(context, dict) else {}
    cards = long_term.get("paper_memory_cards", {}) if isinstance(long_term, dict) else {}
    return sorted(str(card_id) for card_id in cards)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
