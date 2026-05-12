"""LangGraph checkpointing and rollback helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable, Optional


@dataclass
class CheckpointInfo:
    """Readable checkpoint metadata for a thread."""

    thread_id: str
    checkpoint_id: str
    next_nodes: list[str]
    created_at: str = ""


def make_checkpointer() -> Any:
    """Create the graph checkpointer.

    Uses LangGraph checkpointing. PostgreSQL is selected when
    `LANGGRAPH_CHECKPOINT_POSTGRES_DSN` is set and the optional checkpoint package
    is installed; otherwise the graph uses LangGraph's in-memory checkpointer.
    """
    postgres_dsn = os.environ.get("LANGGRAPH_CHECKPOINT_POSTGRES_DSN", "")
    if postgres_dsn:
        try:
            import psycopg
            from langgraph.checkpoint.postgres import PostgresSaver

            conn = psycopg.connect(postgres_dsn, autocommit=True)
            saver = PostgresSaver(conn)
            setup = getattr(saver, "setup", None)
            if setup:
                setup()
            return saver
        except Exception:
            pass

    from langgraph.checkpoint.memory import MemorySaver

    return MemorySaver()


def list_checkpoints(graph: Any, thread_id: str) -> list[CheckpointInfo]:
    """List checkpoints for a thread using the compiled LangGraph graph."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshots = list(_iter_state_history(graph, config))
    results: list[CheckpointInfo] = []
    for snapshot in snapshots:
        checkpoint_id = _checkpoint_id(snapshot)
        if not checkpoint_id:
            continue
        metadata = getattr(snapshot, "metadata", {}) or {}
        results.append(
            CheckpointInfo(
                thread_id=thread_id,
                checkpoint_id=checkpoint_id,
                next_nodes=list(getattr(snapshot, "next", ()) or ()),
                created_at=str(metadata.get("created_at", "")),
            )
        )
    return results


def restore_checkpoint(graph: Any, thread_id: str, checkpoint_id: str) -> dict[str, Any]:
    """Restore a selected checkpoint into the latest state for the thread."""
    source_config = {
        "configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id}
    }
    snapshot = graph.get_state(source_config)
    values = dict(getattr(snapshot, "values", {}) or {})
    if not values:
        raise ValueError(
            f"No checkpoint state found for thread={thread_id} checkpoint={checkpoint_id}"
        )
    target_config = {"configurable": {"thread_id": thread_id}}
    graph.update_state(target_config, values)
    return values


def _iter_state_history(graph: Any, config: dict[str, Any]) -> Iterable[Any]:
    return graph.get_state_history(config)


def _checkpoint_id(snapshot: Any) -> str:
    config = getattr(snapshot, "config", {}) or {}
    configurable = config.get("configurable", {})
    return str(configurable.get("checkpoint_id", ""))
