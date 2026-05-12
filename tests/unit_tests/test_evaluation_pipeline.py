from pathlib import Path

import pytest


def test_research_agent_eval_writes_outputs(tmp_path: Path) -> None:
    pytest.importorskip("langchain_core")
    pytest.importorskip("langchain_chroma")

    from evaluation.research_agent_eval import run_evaluation

    result = run_evaluation(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="eval_test",
        output_dir=tmp_path / "results",
    )

    assert result.task_count == 50
    assert result.evaluation_mode == "demo"
    assert result.resume_scale_ready is False
    assert result.warnings
    assert result.corpus["paper_count"] >= 5
    assert result.corpus["chunk_count"] > 0
    assert 0 <= result.retrieval_recall_at_3 <= 1
    assert 0 <= result.retrieval_recall_at_5 <= 1
    assert result.memory_compression["raw_session_tokens"] > 0
    assert result.memory_compression["compressed_memory_tokens"] > 0
    assert "session_context_compression_ratio" in result.memory_compression
    assert "memory_compression_ratio" not in result.memory_compression
    assert result.memory_compression["total_context_compression"].startswith("raw ")
    assert len(result.retrieval_quality["comparison_table"]) == 3
    assert 0 <= result.cross_session_information_retention_rate <= 1
    assert result.checkpoint_recovery_success_rate == 1.0
    assert (tmp_path / "results" / "research_agent_eval.json").exists()
    assert (tmp_path / "results" / "research_agent_eval.csv").exists()
    assert (tmp_path / "results" / "retrieval_failures.json").exists()
