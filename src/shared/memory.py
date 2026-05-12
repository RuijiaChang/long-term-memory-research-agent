"""Three-layer memory support for the research-paper review agent."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Protocol


@dataclass
class ShortTermMemory:
    """Thread-scoped memory kept in LangGraph state."""

    thread_id: str
    active_paper: str = ""
    current_question: str = ""
    recently_retrieved_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class MidTermMemory:
    """Recent session memory stored in Redis."""

    recent_reading_sessions: list[dict[str, Any]] = field(default_factory=list)
    recently_discussed_papers: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)


@dataclass
class LongTermMemory:
    """Persistent user memory stored in Redis and PostgreSQL."""

    user_research_profile: dict[str, Any] = field(default_factory=dict)
    known_papers: dict[str, dict[str, Any]] = field(default_factory=dict)
    paper_memory_cards: dict[str, dict[str, Any]] = field(default_factory=dict)
    summary_style_preferences: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryContext:
    """All memory layers read before answer generation."""

    short_term: ShortTermMemory
    mid_term: MidTermMemory = field(default_factory=MidTermMemory)
    long_term: LongTermMemory = field(default_factory=LongTermMemory)
    conflicts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PaperMemoryCard:
    """Structured JSON card for a paper."""

    paper_id: str
    title: str = ""
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    main_claims: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    key_results: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    source_url: str = ""
    last_updated: str = ""


class LongTermStore(Protocol):
    """Storage interface for persistent long-term memory."""

    def read(self, user_id: str) -> LongTermMemory:
        """Read long-term memory for a user."""

    def write(
        self, user_id: str, memory: LongTermMemory, conflicts: list[dict[str, Any]]
    ) -> None:
        """Write long-term memory for a user."""


def read_memory_context(
    *,
    messages: list[Any],
    documents: list[Any],
    config: dict[str, Any],
    existing_short_term: Optional[dict[str, Any]] = None,
) -> MemoryContext:
    """Read short, mid, and long-term memory before answer generation."""
    configurable = _configurable(config)
    short_term = build_short_term_memory(
        messages=messages,
        documents=documents,
        config=config,
        existing=existing_short_term,
    )
    user_id = _user_id(configurable)
    return MemoryContext(
        short_term=short_term,
        mid_term=_make_mid_term_store(configurable).read(user_id),
        long_term=_make_long_term_store(configurable).read(user_id),
    )


def update_memory_after_answer(
    *,
    messages: list[Any],
    documents: list[Any],
    answer: str,
    memory_context: dict[str, Any] | MemoryContext,
    config: dict[str, Any],
    extracted_cards: Optional[list[dict[str, Any]]] = None,
) -> MemoryContext:
    """Update Redis/PostgreSQL memory after a successful answer generation."""
    configurable = _configurable(config)
    user_id = _user_id(configurable)
    context = coerce_memory_context(memory_context)
    now = _now()

    next_mid_term = update_mid_term_memory(
        context.mid_term,
        short_term=context.short_term,
        answer=answer,
        now=now,
        max_items=int(configurable.get("memory_recent_items", 20)),
    )
    proposed = build_long_term_update(
        documents=documents,
        paper_cards=extracted_cards or [],
        now=now,
    )
    merged, conflicts = merge_long_term_memory(context.long_term, proposed)

    # Commit long-term memory before mid-term recency updates. If PostgreSQL/Redis
    # long-term writes fail, callers see the exception and existing durable memory
    # remains the source of truth.
    _make_long_term_store(configurable).write(user_id, merged, conflicts)
    _make_mid_term_store(configurable).write(user_id, next_mid_term)
    context.mid_term = next_mid_term
    context.long_term = merged
    context.conflicts = conflicts
    return context


def build_short_term_memory(
    *,
    messages: list[Any],
    documents: list[Any],
    config: dict[str, Any],
    existing: Optional[dict[str, Any]] = None,
) -> ShortTermMemory:
    """Build thread-scoped memory from graph state and retrieved documents."""
    configurable = _configurable(config)
    existing = existing or {}
    chunk_ids = recently_retrieved_chunk_ids(documents)
    active_paper = active_paper_id(documents) or str(existing.get("active_paper", ""))
    return ShortTermMemory(
        thread_id=str(configurable.get("thread_id") or configurable.get("checkpoint_id") or ""),
        active_paper=active_paper,
        current_question=current_question(messages),
        recently_retrieved_chunk_ids=chunk_ids,
    )


def format_memory_context(memory_context: dict[str, Any] | MemoryContext) -> str:
    """Format memory context as compact JSON for prompting."""
    context = coerce_memory_context(memory_context)
    payload = {
        "short_term": asdict(context.short_term),
        "mid_term": asdict(context.mid_term),
        "long_term": asdict(context.long_term),
        "conflicts": context.conflicts,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def coerce_memory_context(value: dict[str, Any] | MemoryContext) -> MemoryContext:
    """Convert serialized graph state back into memory dataclasses."""
    if isinstance(value, MemoryContext):
        return value
    short_term = {
        "thread_id": "",
        **value.get("short_term", {}),
    }
    return MemoryContext(
        short_term=ShortTermMemory(**short_term),
        mid_term=MidTermMemory(**value.get("mid_term", {})),
        long_term=LongTermMemory(**value.get("long_term", {})),
        conflicts=list(value.get("conflicts", [])),
    )


def serialize_memory_context(context: MemoryContext) -> dict[str, Any]:
    """Serialize memory context for LangGraph state."""
    return {
        "short_term": asdict(context.short_term),
        "mid_term": asdict(context.mid_term),
        "long_term": asdict(context.long_term),
        "conflicts": context.conflicts,
    }


def update_mid_term_memory(
    memory: MidTermMemory,
    *,
    short_term: ShortTermMemory,
    answer: str,
    now: str,
    max_items: int,
) -> MidTermMemory:
    """Append a reading session and prune recent Redis-backed memory."""
    session = {
        "thread_id": short_term.thread_id,
        "paper_id": short_term.active_paper,
        "question": short_term.current_question,
        "chunk_ids": short_term.recently_retrieved_chunk_ids,
        "answered_at": now,
    }
    sessions = _prepend_unique_dict(memory.recent_reading_sessions, session, max_items)
    papers = _prepend_unique(
        memory.recently_discussed_papers,
        short_term.active_paper,
        max_items,
    )
    unresolved = [
        question
        for question in memory.unresolved_questions
        if question != short_term.current_question
    ][:max_items]
    if _looks_unresolved(answer) and short_term.current_question:
        unresolved = _prepend_unique(unresolved, short_term.current_question, max_items)
    return MidTermMemory(
        recent_reading_sessions=sessions,
        recently_discussed_papers=papers,
        unresolved_questions=unresolved,
    )


def build_long_term_update(
    *,
    documents: list[Any],
    paper_cards: list[dict[str, Any]],
    now: str,
) -> LongTermMemory:
    """Build a proposed long-term memory update from retrieved docs and cards."""
    known_papers = known_papers_from_documents(documents, now=now)
    cards = {
        str(card["paper_id"]): {**card, "last_updated": card.get("last_updated") or now}
        for card in paper_cards
        if card.get("paper_id")
    }
    return LongTermMemory(known_papers=known_papers, paper_memory_cards=cards)


def merge_long_term_memory(
    existing: LongTermMemory, proposed: LongTermMemory
) -> tuple[LongTermMemory, list[dict[str, Any]]]:
    """Merge proposed long-term memory while detecting conflicting overwrites."""
    merged = LongTermMemory(
        user_research_profile=dict(existing.user_research_profile),
        known_papers={k: dict(v) for k, v in existing.known_papers.items()},
        paper_memory_cards={k: dict(v) for k, v in existing.paper_memory_cards.items()},
        summary_style_preferences=dict(existing.summary_style_preferences),
    )
    conflicts: list[dict[str, Any]] = []

    for field_name in (
        "user_research_profile",
        "known_papers",
        "paper_memory_cards",
        "summary_style_preferences",
    ):
        current = getattr(merged, field_name)
        incoming = getattr(proposed, field_name)
        merged_value, field_conflicts = merge_mapping_without_conflicts(
            current, incoming, path=field_name
        )
        setattr(merged, field_name, merged_value)
        conflicts.extend(field_conflicts)

    return merged, conflicts


def merge_mapping_without_conflicts(
    existing: dict[str, Any], proposed: dict[str, Any], *, path: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deep-merge dictionaries and report conflicting non-empty values."""
    merged = dict(existing)
    conflicts: list[dict[str, Any]] = []
    for key, proposed_value in proposed.items():
        current_path = f"{path}.{key}"
        if key not in merged or _is_empty(merged[key]):
            merged[key] = proposed_value
        elif isinstance(merged[key], dict) and isinstance(proposed_value, dict):
            merged[key], nested = merge_mapping_without_conflicts(
                merged[key], proposed_value, path=current_path
            )
            conflicts.extend(nested)
        elif merged[key] == proposed_value or _is_empty(proposed_value):
            continue
        else:
            conflicts.append(
                {
                    "path": current_path,
                    "existing": merged[key],
                    "proposed": proposed_value,
                    "resolution": "kept_existing",
                }
            )
    return merged, conflicts


def known_papers_from_documents(
    documents: list[Any], *, now: str
) -> dict[str, dict[str, Any]]:
    """Extract known paper records from retrieved chunk metadata."""
    papers: dict[str, dict[str, Any]] = {}
    for doc in documents:
        metadata = doc.metadata or {}
        paper_id = metadata.get("paper_id")
        if not paper_id:
            continue
        paper = papers.setdefault(
            str(paper_id),
            {
                "paper_id": str(paper_id),
                "title": metadata.get("title", ""),
                "source_url": metadata.get("source_url", ""),
                "sections_seen": [],
                "last_seen": now,
            },
        )
        section = metadata.get("section")
        if section and section not in paper["sections_seen"]:
            paper["sections_seen"].append(section)
    return papers


def recently_retrieved_chunk_ids(documents: list[Any]) -> list[str]:
    """Return recently retrieved chunk IDs from document metadata."""
    ids = [str(doc.metadata.get("chunk_id", "")) for doc in documents if doc.metadata]
    return [chunk_id for chunk_id in ids if chunk_id]


def active_paper_id(documents: list[Any]) -> str:
    """Infer the active paper from retrieved chunks."""
    paper_ids = [str(doc.metadata.get("paper_id", "")) for doc in documents if doc.metadata]
    counts = Counter(paper_id for paper_id in paper_ids if paper_id)
    return counts.most_common(1)[0][0] if counts else ""


def current_question(messages: list[Any]) -> str:
    """Read the latest user question from message history."""
    for message in reversed(messages):
        role = getattr(message, "type", "")
        content = getattr(message, "content", "")
        if role in {"human", "user"} and content:
            return str(content)
        if isinstance(message, tuple) and len(message) == 2 and message[0] == "user":
            return str(message[1])
    return ""


class NullMidTermStore:
    """No-op mid-term memory store."""

    def read(self, user_id: str) -> MidTermMemory:
        return MidTermMemory()

    def write(self, user_id: str, memory: MidTermMemory) -> None:
        return None


class RedisMidTermStore:
    """Redis-backed mid-term memory with TTL."""

    def __init__(self, url: str, ttl_seconds: int) -> None:
        import redis

        self.client = redis.Redis.from_url(url, decode_responses=True)
        self.ttl_seconds = ttl_seconds

    def read(self, user_id: str) -> MidTermMemory:
        raw = self.client.get(_mid_key(user_id))
        if not raw:
            return MidTermMemory()
        return MidTermMemory(**json.loads(raw))

    def write(self, user_id: str, memory: MidTermMemory) -> None:
        self.client.setex(_mid_key(user_id), self.ttl_seconds, json.dumps(asdict(memory)))


class NullLongTermStore:
    """No-op long-term memory store."""

    def read(self, user_id: str) -> LongTermMemory:
        return LongTermMemory()

    def write(
        self, user_id: str, memory: LongTermMemory, conflicts: list[dict[str, Any]]
    ) -> None:
        return None


class RedisPostgresLongTermStore:
    """Long-term memory store backed by PostgreSQL with a Redis cache."""

    def __init__(self, *, redis_url: str, postgres_dsn: str) -> None:
        import redis

        self.redis = redis.Redis.from_url(redis_url, decode_responses=True)
        self.postgres_dsn = postgres_dsn

    def read(self, user_id: str) -> LongTermMemory:
        cached = self.redis.get(_long_key(user_id))
        if cached:
            return LongTermMemory(**json.loads(cached))

        row = self._read_postgres(user_id)
        if row is None:
            return LongTermMemory()
        self.redis.set(_long_key(user_id), json.dumps(row))
        return LongTermMemory(**row)

    def write(
        self, user_id: str, memory: LongTermMemory, conflicts: list[dict[str, Any]]
    ) -> None:
        payload = asdict(memory)
        self._write_postgres(user_id, payload, conflicts)
        self.redis.set(_long_key(user_id), json.dumps(payload))

    def _read_postgres(self, user_id: str) -> Optional[dict[str, Any]]:
        import psycopg

        with psycopg.connect(self.postgres_dsn) as conn:
            _ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT memory FROM research_long_term_memory WHERE user_id = %s",
                    (user_id,),
                )
                row = cur.fetchone()
        return row[0] if row else None

    def _write_postgres(
        self,
        user_id: str,
        payload: dict[str, Any],
        conflicts: list[dict[str, Any]],
    ) -> None:
        import psycopg
        from psycopg.types.json import Jsonb

        with psycopg.connect(self.postgres_dsn) as conn:
            _ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO research_long_term_memory
                        (user_id, memory, conflicts, updated_at)
                    VALUES (%s, %s, %s, NOW())
                    ON CONFLICT (user_id)
                    DO UPDATE SET
                        memory = EXCLUDED.memory,
                        conflicts = EXCLUDED.conflicts,
                        updated_at = NOW()
                    """,
                    (user_id, Jsonb(payload), Jsonb(conflicts)),
                )


def _ensure_schema(conn: Any) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS research_long_term_memory (
                user_id TEXT PRIMARY KEY,
                memory JSONB NOT NULL,
                conflicts JSONB NOT NULL DEFAULT '[]'::jsonb,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )


def _make_mid_term_store(configurable: dict[str, Any]) -> NullMidTermStore | RedisMidTermStore:
    redis_url = configurable.get("memory_redis_url")
    if not redis_url:
        return NullMidTermStore()
    return RedisMidTermStore(
        str(redis_url), ttl_seconds=int(configurable.get("memory_ttl_seconds", 604800))
    )


def _make_long_term_store(
    configurable: dict[str, Any],
) -> NullLongTermStore | RedisPostgresLongTermStore:
    redis_url = configurable.get("memory_redis_url")
    postgres_dsn = configurable.get("memory_postgres_dsn")
    if not redis_url or not postgres_dsn:
        return NullLongTermStore()
    return RedisPostgresLongTermStore(
        redis_url=str(redis_url), postgres_dsn=str(postgres_dsn)
    )


def _configurable(config: dict[str, Any]) -> dict[str, Any]:
    return dict((config or {}).get("configurable") or {})


def _user_id(configurable: dict[str, Any]) -> str:
    return str(configurable.get("user_id") or "default")


def _mid_key(user_id: str) -> str:
    return f"research:memory:mid:{user_id}"


def _long_key(user_id: str) -> str:
    return f"research:memory:long:{user_id}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_empty(value: Any) -> bool:
    return value in ("", None, [], {})


def _prepend_unique(values: list[str], value: str, max_items: int) -> list[str]:
    if not value:
        return values[:max_items]
    return [value] + [item for item in values if item != value][: max_items - 1]


def _prepend_unique_dict(
    values: list[dict[str, Any]], value: dict[str, Any], max_items: int
) -> list[dict[str, Any]]:
    fingerprint = json.dumps(value, sort_keys=True)
    existing = [
        item
        for item in values
        if json.dumps(item, sort_keys=True) != fingerprint
    ]
    return [value] + existing[: max_items - 1]


def _looks_unresolved(answer: str) -> bool:
    lowered = answer.lower()
    return "not enough" in lowered or "insufficient" in lowered or "unclear" in lowered
