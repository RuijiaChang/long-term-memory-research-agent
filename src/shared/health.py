"""Health checks for backend dependencies."""

from __future__ import annotations

import os
from typing import Any


def check_postgres(dsn: str | None = None) -> dict[str, Any]:
    """Check PostgreSQL availability."""
    dsn = dsn or os.environ.get("POSTGRES_DSN") or os.environ.get("DATABASE_URL")
    if not dsn:
        return {"status": "skipped", "reason": "POSTGRES_DSN not configured"}
    try:
        import psycopg
    except ModuleNotFoundError:
        return {"status": "skipped", "reason": "psycopg not installed"}

    try:
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "error_type": type(exc).__name__}


def check_redis(url: str | None = None) -> dict[str, Any]:
    """Check Redis availability."""
    url = url or os.environ.get("REDIS_URL")
    if not url:
        return {"status": "skipped", "reason": "REDIS_URL not configured"}
    try:
        import redis
    except ModuleNotFoundError:
        return {"status": "skipped", "reason": "redis not installed"}

    try:
        client = redis.Redis.from_url(url, socket_connect_timeout=3)
        client.ping()
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "error_type": type(exc).__name__}


def check_chroma(path: str | None = None) -> dict[str, Any]:
    """Check ChromaDB availability."""
    path = path or os.environ.get("CHROMA_PERSIST_DIRECTORY", ".chroma/papers")
    try:
        import chromadb
    except ModuleNotFoundError:
        return {"status": "skipped", "reason": "chromadb not installed"}

    try:
        client = chromadb.PersistentClient(path=path)
        client.heartbeat()
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "error_type": type(exc).__name__}


def health_report() -> dict[str, Any]:
    """Return aggregate backend health."""
    services = {
        "postgres": check_postgres(),
        "redis": check_redis(),
        "chroma": check_chroma(),
    }
    unhealthy = [
        name for name, result in services.items() if result.get("status") == "error"
    ]
    return {"status": "ok" if not unhealthy else "error", "services": services}
