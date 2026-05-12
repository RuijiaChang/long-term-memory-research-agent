from types import SimpleNamespace

from shared.checkpointing import restore_checkpoint


class FakeGraph:
    def __init__(self) -> None:
        self.current_state = {
            "memory_context": {
                "long_term": {
                    "paper_memory_cards": {"p1": {"title": "CORRUPTED"}}
                }
            }
        }
        self.checkpoint_state = {
            "memory_context": {
                "long_term": {
                    "paper_memory_cards": {"p1": {"title": "Clean Title"}}
                }
            }
        }

    def get_state(self, config):
        assert config["configurable"]["checkpoint_id"] == "before-memory-update"
        return SimpleNamespace(values=self.checkpoint_state)

    def update_state(self, config, values):
        self.current_state = values


def test_restore_checkpoint_removes_corrupted_memory_update() -> None:
    graph = FakeGraph()

    restored = restore_checkpoint(
        graph,
        thread_id="thread-1",
        checkpoint_id="before-memory-update",
    )

    assert restored["memory_context"]["long_term"]["paper_memory_cards"]["p1"][
        "title"
    ] == "Clean Title"
    assert graph.current_state == restored
