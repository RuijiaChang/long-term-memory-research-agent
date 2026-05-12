from types import SimpleNamespace

from shared.memory import (
    LongTermMemory,
    MidTermMemory,
    MemoryContext,
    ShortTermMemory,
    active_paper_id,
    build_short_term_memory,
    current_question,
    known_papers_from_documents,
    merge_long_term_memory,
    recently_retrieved_chunk_ids,
    update_mid_term_memory,
    update_memory_after_answer,
)


def test_short_term_memory_from_thread_and_documents() -> None:
    docs = [
        SimpleNamespace(
            metadata={
                "paper_id": "1706.03762",
                "chunk_id": "1706.03762:introduction:0",
            }
        )
    ]

    memory = build_short_term_memory(
        messages=[("user", "What are the limitations?")],
        documents=docs,
        config={"configurable": {"thread_id": "thread-1"}},
    )

    assert memory.thread_id == "thread-1"
    assert memory.active_paper == "1706.03762"
    assert memory.current_question == "What are the limitations?"
    assert memory.recently_retrieved_chunk_ids == ["1706.03762:introduction:0"]


def test_recent_chunk_ids_and_active_paper() -> None:
    docs = [
        SimpleNamespace(metadata={"paper_id": "a", "chunk_id": "a:0"}),
        SimpleNamespace(metadata={"paper_id": "b", "chunk_id": "b:0"}),
        SimpleNamespace(metadata={"paper_id": "a", "chunk_id": "a:1"}),
    ]

    assert recently_retrieved_chunk_ids(docs) == ["a:0", "b:0", "a:1"]
    assert active_paper_id(docs) == "a"


def test_current_question_reads_latest_user_message() -> None:
    assert (
        current_question(
            [
                ("user", "First question"),
                SimpleNamespace(type="ai", content="Answer"),
                SimpleNamespace(type="human", content="Second question"),
            ]
        )
        == "Second question"
    )


def test_mid_term_update_prunes_and_marks_unresolved() -> None:
    updated = update_mid_term_memory(
        memory=MidTermMemory(),
        short_term=SimpleNamespace(
            thread_id="t1",
            active_paper="p1",
            current_question="What is missing?",
            recently_retrieved_chunk_ids=["c1"],
        ),
        answer="There is insufficient evidence in the retrieved chunks.",
        now="2026-05-11T00:00:00Z",
        max_items=1,
    )

    assert updated.recently_discussed_papers == ["p1"]
    assert updated.unresolved_questions == ["What is missing?"]
    assert len(updated.recent_reading_sessions) == 1


def test_long_term_merge_detects_conflict_without_overwrite() -> None:
    existing = LongTermMemory(
        paper_memory_cards={
            "p1": {
                "paper_id": "p1",
                "title": "Existing Title",
                "limitations": ["small eval"],
            }
        }
    )
    proposed = LongTermMemory(
        paper_memory_cards={
            "p1": {
                "paper_id": "p1",
                "title": "Different Title",
                "methods": ["transformer"],
            }
        }
    )

    merged, conflicts = merge_long_term_memory(existing, proposed)

    assert merged.paper_memory_cards["p1"]["title"] == "Existing Title"
    assert merged.paper_memory_cards["p1"]["methods"] == ["transformer"]
    assert conflicts == [
        {
            "path": "paper_memory_cards.p1.title",
            "existing": "Existing Title",
            "proposed": "Different Title",
            "resolution": "kept_existing",
        }
    ]


def test_known_papers_from_documents() -> None:
    docs = [
        SimpleNamespace(
            metadata={
                "paper_id": "p1",
                "title": "Paper One",
                "section": "introduction",
                "source_url": "https://arxiv.org/pdf/p1.pdf",
            }
        ),
        SimpleNamespace(
            metadata={
                "paper_id": "p1",
                "title": "Paper One",
                "section": "methods",
                "source_url": "https://arxiv.org/pdf/p1.pdf",
            }
        ),
    ]

    known = known_papers_from_documents(docs, now="now")

    assert known["p1"]["sections_seen"] == ["introduction", "methods"]


def test_long_term_duplicate_cards_merge_instead_of_duplicate() -> None:
    existing = LongTermMemory(
        paper_memory_cards={
            "p1": {
                "paper_id": "p1",
                "title": "Paper One",
                "limitations": ["small benchmark"],
            }
        }
    )
    proposed = LongTermMemory(
        paper_memory_cards={
            "p1": {
                "paper_id": "p1",
                "title": "Paper One",
                "methods": ["deterministic retrieval"],
            }
        }
    )

    merged, conflicts = merge_long_term_memory(existing, proposed)

    assert list(merged.paper_memory_cards) == ["p1"]
    assert merged.paper_memory_cards["p1"]["limitations"] == ["small benchmark"]
    assert merged.paper_memory_cards["p1"]["methods"] == ["deterministic retrieval"]
    assert conflicts == []


def test_mid_and_long_memory_persist_with_fake_stores(monkeypatch) -> None:
    stored_mid = {}
    stored_long = {}

    class FakeMidStore:
        def read(self, user_id: str) -> MidTermMemory:
            return stored_mid.get(user_id, MidTermMemory())

        def write(self, user_id: str, memory: MidTermMemory) -> None:
            stored_mid[user_id] = memory

    class FakeLongStore:
        def read(self, user_id: str) -> LongTermMemory:
            return stored_long.get(user_id, LongTermMemory())

        def write(self, user_id: str, memory: LongTermMemory, conflicts) -> None:
            stored_long[user_id] = memory

    import shared.memory as memory_module

    monkeypatch.setattr(memory_module, "_make_mid_term_store", lambda config: FakeMidStore())
    monkeypatch.setattr(memory_module, "_make_long_term_store", lambda config: FakeLongStore())

    context = MemoryContext(
        short_term=ShortTermMemory(
            thread_id="thread-a",
            active_paper="p1",
            current_question="Summarize p1",
            recently_retrieved_chunk_ids=["p1:intro:0"],
        )
    )
    updated = update_memory_after_answer(
        messages=[("user", "Summarize p1")],
        documents=[
            SimpleNamespace(
                metadata={
                    "paper_id": "p1",
                    "title": "Paper One",
                    "section": "introduction",
                    "source_url": "file:///p1.txt",
                }
            )
        ],
        answer="Paper One introduces deterministic retrieval.",
        memory_context=context,
        config={"configurable": {"user_id": "u1"}},
        extracted_cards=[{"paper_id": "p1", "title": "Paper One"}],
    )

    assert stored_mid["u1"].recent_reading_sessions[0]["thread_id"] == "thread-a"
    assert "p1" in stored_long["u1"].paper_memory_cards
    assert "p1" in updated.long_term.paper_memory_cards
