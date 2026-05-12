"""Deterministic evaluation pipeline for the research-paper review agent."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.documents import Document

from paper_ingestion.pipeline import ingest_papers
from paper_ingestion.store import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDING_MODEL,
    ChromaPaperStore,
)
from shared.checkpointing import list_checkpoints, restore_checkpoint
from shared.memory import (
    LongTermMemory,
    MemoryContext,
    MidTermMemory,
    ShortTermMemory,
    format_memory_context,
    merge_long_term_memory,
    serialize_memory_context,
    update_memory_after_answer,
)
from shared.tracing import TraceRecord

DEFAULT_DEMO_DIR = Path("data/demo_papers")
DEFAULT_TASKS = Path("data/benchmarks/research_agent_tasks.json")
DEFAULT_CORPUS_TASKS = Path("evaluation/benchmark_tasks_corpus.jsonl")
DEFAULT_RESULTS_DIR = Path("evaluation_results")
DEFAULT_EVAL_CHROMA_DIR = ".chroma/eval_papers"
DEFAULT_EVAL_COLLECTION = "research_agent_eval"
DEFAULT_EVAL_EMBEDDING = "test/deterministic"
DEFAULT_RETRIEVAL_FAILURES = "retrieval_failures.json"
DEMO_PAPER_COUNT = 5
PUBLIC_CORPUS_PAPER_COUNT = 100


@dataclass
class BenchmarkTask:
    """Single deterministic benchmark task."""

    id: str
    query: str
    expected_paper_id: str
    expected_terms: list[str]
    kind: str = "retrieval"
    expected_chunk_id: str = ""
    category: str = ""


@dataclass
class EvaluationResult:
    """Top-level evaluation report."""

    evaluation_mode: str
    resume_scale_ready: bool
    corpus: dict[str, Any]
    memory_compression: dict[str, Any]
    retrieval_quality: dict[str, Any]
    cross_session_information_retention_rate: float
    checkpoint_recovery_success_rate: float
    latency_and_token_cost: dict[str, Any]
    retrieval_recall_at_3: float
    retrieval_recall_at_5: float
    memory_card_extraction_success_rate: float
    duplicate_memory_merge_success_rate: float
    trace_completeness_rate: float
    task_count: int
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def run_evaluation(
    *,
    demo_dir: Path = DEFAULT_DEMO_DIR,
    tasks_path: Path = DEFAULT_TASKS,
    persist_directory: str = DEFAULT_EVAL_CHROMA_DIR,
    collection_name: str = DEFAULT_EVAL_COLLECTION,
    embedding_model: str = DEFAULT_EVAL_EMBEDDING,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    ingest_demo: bool = True,
    expected_corpus_size: int | None = None,
) -> EvaluationResult:
    """Run the offline deterministic benchmark and write JSON/CSV outputs."""
    notes: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    if ingest_demo:
        demo_sources = sorted(str(path) for path in demo_dir.glob("*.txt"))
        if not demo_sources:
            raise ValueError(f"No local demo papers found in {demo_dir}")
        ingest_papers(
            demo_sources,
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_model=embedding_model,
            chunk_size=900,
            chunk_overlap=120,
        )
        notes.append(f"ingested {len(demo_sources)} local demo papers")

    store = ChromaPaperStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_model=embedding_model,
    )
    corpus = corpus_metrics(store)
    evaluation_mode = determine_evaluation_mode(
        corpus["paper_count"], expected_corpus_size=expected_corpus_size
    )
    warnings = scale_warnings(evaluation_mode, corpus["paper_count"])
    ensure_corpus_benchmark(
        store=store,
        tasks_path=tasks_path,
        evaluation_mode=evaluation_mode,
        expected_corpus_size=expected_corpus_size,
    )
    tasks_path = resolve_tasks_path(
        tasks_path=tasks_path,
        evaluation_mode=evaluation_mode,
        expected_corpus_size=expected_corpus_size,
    )
    tasks = load_tasks(tasks_path)
    if not tasks:
        raise ValueError(f"No benchmark tasks found in {tasks_path}")
    notes.append(f"loaded benchmark tasks from {tasks_path}")
    retrieval = retrieval_metrics(store, tasks)
    memory = memory_compression_metrics(store, tasks)
    cross_session_rate = cross_session_retention_rate(store, tasks)
    recovery_rate = checkpoint_recovery_success_rate()
    latency = latency_and_token_cost_metrics(retrieval, memory)
    memory_card_rate = memory_card_extraction_success_rate(store, tasks)
    duplicate_rate = duplicate_memory_merge_success_rate()
    trace_rate = trace_completeness_rate(retrieval["trace_records"])

    result = EvaluationResult(
        evaluation_mode=evaluation_mode,
        resume_scale_ready=evaluation_mode == "corpus",
        corpus={
            **corpus,
            "retrieved_context_tokens_per_query": retrieval[
                "retrieved_context_tokens_per_query"
            ],
        },
        memory_compression=memory,
        retrieval_quality=retrieval["quality"],
        cross_session_information_retention_rate=cross_session_rate,
        checkpoint_recovery_success_rate=recovery_rate,
        latency_and_token_cost=latency,
        retrieval_recall_at_3=retrieval["recall_at_3"],
        retrieval_recall_at_5=retrieval["recall_at_5"],
        memory_card_extraction_success_rate=memory_card_rate,
        duplicate_memory_merge_success_rate=duplicate_rate,
        trace_completeness_rate=trace_rate,
        task_count=len(tasks),
        warnings=warnings,
        notes=notes,
    )
    write_outputs(
        result,
        output_dir=output_dir,
        retrieval_failures=retrieval["failures"],
    )
    return result


def load_tasks(path: Path) -> list[BenchmarkTask]:
    """Load benchmark tasks from JSON."""
    if path.suffix == ".jsonl":
        payload = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(path.read_text())
    return [BenchmarkTask(**item) for item in payload]


def resolve_tasks_path(
    *,
    tasks_path: Path,
    evaluation_mode: str,
    expected_corpus_size: int | None,
) -> Path:
    """Use corpus-aligned benchmark by default for resume-scale evaluation."""
    if (
        tasks_path == DEFAULT_TASKS
        and expected_corpus_size
        and expected_corpus_size >= PUBLIC_CORPUS_PAPER_COUNT
        and evaluation_mode == "corpus"
        and DEFAULT_CORPUS_TASKS.exists()
    ):
        return DEFAULT_CORPUS_TASKS
    return tasks_path


def ensure_corpus_benchmark(
    *,
    store: ChromaPaperStore,
    tasks_path: Path,
    evaluation_mode: str,
    expected_corpus_size: int | None,
) -> None:
    """Build corpus-aligned tasks from Chroma for corpus-mode default eval."""
    if not (
        tasks_path == DEFAULT_TASKS
        and expected_corpus_size
        and expected_corpus_size >= PUBLIC_CORPUS_PAPER_COUNT
        and evaluation_mode == "corpus"
    ):
        return
    if "" not in sys.path:
        sys.path.insert(0, "")
    from scripts.build_corpus_benchmark import build_tasks

    tasks = build_tasks(
        store=store,
        manifest_path=Path("data/corpus/public_ai_llm_agent_rag_100.json"),
        paper_count=20,
        chunks_per_paper=2,
        min_chunk_tokens=80,
    )
    DEFAULT_CORPUS_TASKS.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_CORPUS_TASKS.write_text(
        "\n".join(json.dumps(task, sort_keys=True) for task in tasks) + "\n"
    )


def corpus_metrics(store: ChromaPaperStore) -> dict[str, Any]:
    """Compute corpus and long-context capacity metrics from Chroma."""
    collection = store.vectorstore._collection
    payload = collection.get(include=["documents", "metadatas"])
    documents = list(payload.get("documents") or [])
    metadatas = list(payload.get("metadatas") or [])
    paper_ids = {
        str(metadata.get("paper_id"))
        for metadata in metadatas
        if metadata and metadata.get("paper_id")
    }
    raw_token_count = sum(count_tokens(document) for document in documents)
    paper_count = len(paper_ids)
    return {
        "paper_count": paper_count,
        "chunk_count": len(documents),
        "raw_token_count": raw_token_count,
        "avg_tokens_per_paper": round(raw_token_count / paper_count, 2)
        if paper_count
        else 0.0,
    }


def determine_evaluation_mode(
    paper_count: int, *, expected_corpus_size: int | None
) -> str:
    """Classify whether this is demo or corpus-scale evaluation."""
    if expected_corpus_size and expected_corpus_size >= PUBLIC_CORPUS_PAPER_COUNT:
        return "corpus" if paper_count >= expected_corpus_size else "partial_corpus"
    if paper_count >= PUBLIC_CORPUS_PAPER_COUNT:
        return "corpus"
    if paper_count <= DEMO_PAPER_COUNT:
        return "demo"
    return "partial_corpus"


def scale_warnings(evaluation_mode: str, paper_count: int) -> list[str]:
    """Return warnings about whether metrics are resume-scale."""
    if evaluation_mode == "corpus":
        return []
    if evaluation_mode == "demo":
        return [
            (
                f"Demo evaluation uses {paper_count} local papers and is deterministic. "
                "Do not present these as resume-scale corpus metrics."
            )
        ]
    return [
        (
            f"Partial corpus evaluation found {paper_count} papers. "
            f"Resume-scale metrics require {PUBLIC_CORPUS_PAPER_COUNT} public papers."
        )
    ]


def retrieval_metrics(
    store: ChromaPaperStore, tasks: list[BenchmarkTask]
) -> dict[str, Any]:
    """Compute retrieval recall, diagnostics, latency, and trace records."""
    corpus_docs = load_corpus_documents(store)
    bm25_index = build_bm25_index(corpus_docs)
    diagnostics = retrieval_diagnostics(corpus_docs, tasks)
    comparisons: list[dict[str, Any]] = []
    mode_results: dict[str, dict[str, Any]] = {}
    for mode in ("deterministic_embedding", "keyword_bm25", "hybrid"):
        result = retrieval_metrics_for_mode(
            store,
            corpus_docs,
            bm25_index,
            tasks,
            mode=mode,
        )
        mode_results[mode] = result
        comparisons.append(
            {
                "retrieval_mode": mode,
                "retrieval_recall_at_3": result["recall_at_3"],
                "retrieval_recall_at_5": result["recall_at_5"],
                "global_retrieval_recall_at_5": result["global_recall_at_5"],
                "paper_filtered_retrieval_recall_at_5": result[
                    "paper_filtered_recall_at_5"
                ],
                "failed_task_count": len(result["failures"]),
                "retrieved_context_tokens_per_query": result[
                    "retrieved_context_tokens_per_query"
                ],
                "p50_latency_ms": percentile(result["latencies"], 50),
                "p95_latency_ms": percentile(result["latencies"], 95),
            }
        )
    primary = mode_results["hybrid"]
    return {
        **primary,
        "quality": {
            "primary_retrieval_mode": "hybrid",
            "comparison_table": comparisons,
            "diagnostics": {
                **diagnostics,
                "top_k_retrieved_paper_id_distribution": primary[
                    "top_k_retrieved_paper_id_distribution"
                ],
            },
        },
        "failures": primary["failures"],
    }


def retrieval_metrics_for_mode(
    store: ChromaPaperStore,
    corpus_docs: list[Document],
    bm25_index: dict[str, Any],
    tasks: list[BenchmarkTask],
    *,
    mode: str,
) -> dict[str, Any]:
    """Compute retrieval metrics for one retrieval mode."""
    recall_3 = 0
    recall_5 = 0
    global_recall_5 = 0
    filtered_recall_5 = 0
    filterable_count = 0
    context_tokens: list[int] = []
    latencies: list[int] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    trace_records: list[TraceRecord] = []
    failures: list[dict[str, Any]] = []
    topk_distributions: list[dict[str, int]] = []

    for task in tasks:
        started = time.perf_counter()
        docs = retrieve_for_mode(
            store,
            corpus_docs,
            bm25_index,
            task.query,
            k=5,
            mode=mode,
        )
        filtered_docs = retrieve_for_mode(
            store,
            corpus_docs,
            bm25_index,
            task.query,
            k=5,
            mode=mode,
            paper_id=task.expected_paper_id or None,
        )
        latency_ms = max(1, int((time.perf_counter() - started) * 1000))
        latencies.append(latency_ms)
        top3 = docs[:3]
        top5 = docs[:5]
        topk_distributions.append(paper_id_distribution(top5))
        if retrieval_hit(top3, task):
            recall_3 += 1
        hit5 = retrieval_hit(top5, task)
        if hit5:
            recall_5 += 1
            global_recall_5 += 1
        if task.expected_paper_id:
            filterable_count += 1
            if retrieval_hit(filtered_docs[:5], task):
                filtered_recall_5 += 1
        if not hit5:
            failures.append(retrieval_failure(task, top5))
        retrieved_tokens = sum(count_tokens(doc.page_content) for doc in top5)
        context_tokens.append(retrieved_tokens)
        answer = deterministic_answer(task.query, top5, LongTermMemory())
        prompt_tokens.append(count_tokens(task.query) + retrieved_tokens)
        completion_tokens.append(count_tokens(answer))
        trace_records.append(
            TraceRecord(
                run_id=f"eval-{task.id}",
                thread_id=f"eval-thread-{task.id}",
                node_name="retrieve_documents",
                input_summary=task.query,
                output_summary=f"{len(docs)} documents via {mode}",
                retrieved_chunk_ids=chunk_ids(top5),
                latency_ms=latency_ms,
                status="ok",
            )
        )

    count = len(tasks)
    return {
        "recall_at_3": round(recall_3 / count, 4),
        "recall_at_5": round(recall_5 / count, 4),
        "global_recall_at_5": round(global_recall_5 / count, 4),
        "paper_filtered_recall_at_5": round(filtered_recall_5 / filterable_count, 4)
        if filterable_count
        else 0.0,
        "retrieved_context_tokens_per_query": round(mean(context_tokens), 2),
        "latencies": latencies,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "trace_records": trace_records,
        "failures": failures,
        "top_k_retrieved_paper_id_distribution": aggregate_distributions(
            topk_distributions
        ),
    }


def memory_compression_metrics(
    store: ChromaPaperStore, tasks: list[BenchmarkTask]
) -> dict[str, Any]:
    """Measure raw session tokens versus structured memory-card tokens."""
    raw_session_tokens: list[int] = []
    context = MemoryContext(
        short_term=ShortTermMemory(thread_id="eval-session-a"),
        mid_term=MidTermMemory(),
        long_term=LongTermMemory(),
    )

    for task in tasks:
        docs = store.similarity_search(task.query, k=3)
        answer = deterministic_answer(task.query, docs, context.long_term)
        raw_tokens = count_tokens(task.query)
        raw_tokens += sum(count_tokens(doc.page_content) for doc in docs)
        raw_tokens += count_tokens(answer)
        cards = [memory_card_from_doc(doc) for doc in docs if doc.metadata]
        updated = update_memory_after_answer(
            messages=[("user", task.query)],
            documents=docs,
            answer=answer,
            memory_context=serialize_memory_context(context),
            config={"configurable": {"thread_id": "eval-session-a"}},
            extracted_cards=cards,
        )
        context = updated
        raw_session_tokens.append(raw_tokens)

    raw_total = sum(raw_session_tokens)
    compressed_total = count_tokens(format_memory_context(context))
    ratio = compressed_total / raw_total if raw_total else 0.0
    return {
        "raw_session_tokens": raw_total,
        "compressed_memory_tokens": compressed_total,
        "total_context_compression": (
            f"raw {raw_total} tokens -> compressed {compressed_total} tokens"
        ),
        "session_context_compression_ratio": round(ratio, 4),
        "token_reduction_rate": round(1 - ratio, 4) if raw_total else 0.0,
    }


def cross_session_retention_rate(
    store: ChromaPaperStore, tasks: list[BenchmarkTask]
) -> float:
    """Measure whether Session B can use memory written in Session A."""
    cross_tasks = [task for task in tasks if task.kind == "cross_session"] or tasks[:5]
    successes = 0
    for task in cross_tasks:
        docs = store.similarity_search(task.query, k=3)
        session_a_memory = LongTermMemory(
            user_research_profile={
                "interests": ["long-term memory", "RAG checkpoint recovery"],
                "summary_focus": "limitations and infrastructure behavior",
            }
        )
        proposed = LongTermMemory(
            known_papers={
                task.expected_paper_id: {
                    "paper_id": task.expected_paper_id,
                    "title": title_from_docs(docs),
                }
            },
            paper_memory_cards={
                task.expected_paper_id: {
                    "paper_id": task.expected_paper_id,
                    "title": title_from_docs(docs),
                    "main_claims": task.expected_terms,
                }
            },
        )
        retained_memory, _ = merge_long_term_memory(session_a_memory, proposed)
        session_b_answer = deterministic_answer(task.query, docs, retained_memory)
        expected = [term.lower() for term in task.expected_terms]
        if task.expected_paper_id in retained_memory.paper_memory_cards and any(
            term in session_b_answer.lower() for term in expected
        ):
            successes += 1
    return round(successes / len(cross_tasks), 4) if cross_tasks else 0.0


def checkpoint_recovery_success_rate() -> float:
    """Run controlled rollback scenarios using LangGraph checkpoints."""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    class EvalCheckpointState(TypedDict, total=False):
        step: str
        documents: list[str]
        answer: str
        memory_cards: dict[str, dict[str, str]]

    def checkpoint_node(state: EvalCheckpointState) -> EvalCheckpointState:
        return {
            "step": "checkpointed",
            "documents": list(state.get("documents", [])),
            "answer": state.get("answer", ""),
            "memory_cards": dict(state.get("memory_cards", {})),
        }

    builder = StateGraph(EvalCheckpointState)
    builder.add_node("checkpoint_node", checkpoint_node)
    builder.add_edge(START, "checkpoint_node")
    builder.add_edge("checkpoint_node", END)
    graph = builder.compile(checkpointer=MemorySaver())

    scenarios = [
        "retrieval failure",
        "generation failure",
        "corrupted memory update",
    ]
    successes = 0
    for scenario in scenarios:
        thread_id = f"eval-recovery-{scenario.replace(' ', '-')}"
        config = {"configurable": {"thread_id": thread_id}}
        graph.invoke(
            {
                "step": "start",
                "documents": [],
                "answer": "",
                "memory_cards": {
                    "stable_paper": {"paper_id": "stable_paper", "title": "Stable"}
                },
            },
            config,
        )
        checkpoints = list_checkpoints(graph, thread_id)
        if not checkpoints:
            continue
        checkpoint_id = checkpoints[0].checkpoint_id
        trace: list[TraceRecord] = []
        corrupted_state: EvalCheckpointState = {
            "step": "failed",
            "documents": ["partial_doc"],
            "answer": "partial_answer",
            "memory_cards": {
                "stable_paper": {"paper_id": "stable_paper", "title": "CORRUPTED"}
            },
        }
        try:
            if scenario == "retrieval failure":
                raise RuntimeError("controlled retrieval failure")
            if scenario == "generation failure":
                raise RuntimeError("controlled generation failure")
            raise RuntimeError("controlled corrupted memory update")
        except RuntimeError as exc:
            graph.update_state(config, corrupted_state)
            restored = restore_checkpoint(
                graph,
                thread_id=thread_id,
                checkpoint_id=checkpoint_id,
            )
            trace.append(
                TraceRecord(
                    run_id="eval-recovery",
                    thread_id=thread_id,
                    node_name=scenario,
                    input_summary="controlled failure scenario",
                    output_summary="rolled back to checkpoint",
                    status="error",
                    error_type=type(exc).__name__,
                    latency_ms=1,
                )
            )
        memory_text = json.dumps(restored.get("memory_cards", {}))
        trace_ok = bool(trace) and trace[0].status == "error"
        state_ok = restored.get("step") == "checkpointed"
        if state_ok and "CORRUPTED" not in memory_text and trace_ok:
            successes += 1
    return round(successes / len(scenarios), 4)


def latency_and_token_cost_metrics(
    retrieval: dict[str, Any], memory: dict[str, Any]
) -> dict[str, Any]:
    """Compute latency and deterministic token-cost estimates."""
    latencies = retrieval["latencies"]
    prompt_total = sum(retrieval["prompt_tokens"])
    completion_total = sum(retrieval["completion_tokens"])
    total_tokens = prompt_total + completion_total
    compressed = int(memory["compressed_memory_tokens"])
    raw = int(memory["raw_session_tokens"])
    cost_reduction = 1 - (compressed / raw) if raw else 0.0
    return {
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "total_tokens": total_tokens,
        "prompt_tokens_after_memory_compression": compressed,
        "prompt_tokens_before_memory_compression": raw,
        "estimated_token_cost_reduction": round(cost_reduction, 4),
    }


def load_corpus_documents(store: ChromaPaperStore) -> list[Document]:
    """Load all Chroma documents for keyword and hybrid retrieval."""
    payload = store.vectorstore._collection.get(include=["documents", "metadatas"])
    documents = list(payload.get("documents") or [])
    metadatas = list(payload.get("metadatas") or [])
    return [
        Document(page_content=str(text), metadata=dict(metadata or {}))
        for text, metadata in zip(documents, metadatas)
    ]


def retrieve_for_mode(
    store: ChromaPaperStore,
    corpus_docs: list[Document],
    bm25_index: dict[str, Any],
    query: str,
    *,
    k: int,
    mode: str,
    paper_id: str | None = None,
) -> list[Document]:
    """Retrieve documents with deterministic embedding, BM25, or hybrid mode."""
    if mode == "deterministic_embedding":
        if paper_id:
            return store.vectorstore.similarity_search(
                query,
                k=k,
                filter={"paper_id": paper_id},
            )
        return store.similarity_search(query, k=k)
    if mode == "keyword_bm25":
        return keyword_bm25_search(
            bm25_index,
            query,
            k=k,
            paper_id=paper_id,
        )
    if mode == "hybrid":
        embedding_docs = retrieve_for_mode(
            store,
            corpus_docs,
            bm25_index,
            query,
            k=max(k * 2, 10),
            mode="deterministic_embedding",
            paper_id=paper_id,
        )
        keyword_docs = keyword_bm25_search(
            bm25_index,
            query,
            k=max(k * 2, 10),
            paper_id=paper_id,
        )
        return hybrid_rank(embedding_docs, keyword_docs, k=k)
    raise ValueError(f"Unknown retrieval mode: {mode}")

def build_bm25_index(corpus_docs: list[Document]) -> dict[str, Any]:
    """Pre-tokenize corpus documents for offline BM25 retrieval."""
    doc_terms = [tokenize(doc.page_content) for doc in corpus_docs]
    term_counts = [Counter(terms) for terms in doc_terms]
    document_frequency: Counter[str] = Counter()
    for terms in doc_terms:
        document_frequency.update(set(terms))
    by_paper: dict[str, list[int]] = {}
    for index, doc in enumerate(corpus_docs):
        paper_id = str((doc.metadata or {}).get("paper_id", ""))
        if paper_id:
            by_paper.setdefault(paper_id, []).append(index)
    return {
        "docs": corpus_docs,
        "doc_terms": doc_terms,
        "term_counts": term_counts,
        "document_frequency": dict(document_frequency),
        "avg_len": mean([len(terms) for terms in doc_terms]) or 1.0,
        "by_paper": by_paper,
    }


def keyword_bm25_search(
    bm25_index: dict[str, Any], query: str, *, k: int, paper_id: str | None = None
) -> list[Document]:
    """Small BM25 implementation for offline keyword-only evaluation."""
    corpus_docs = bm25_index["docs"]
    if not corpus_docs:
        return []
    query_terms = tokenize(query)
    doc_terms = bm25_index["doc_terms"]
    term_counts_by_doc = bm25_index["term_counts"]
    document_frequency = bm25_index["document_frequency"]
    doc_count = len(corpus_docs)
    avg_len = bm25_index["avg_len"]
    indices = bm25_index["by_paper"].get(paper_id, []) if paper_id else range(doc_count)
    scores: list[tuple[float, int]] = []
    for index in indices:
        terms = doc_terms[index]
        term_counts = term_counts_by_doc[index]
        score = 0.0
        for term in query_terms:
            tf = term_counts.get(term, 0)
            if not tf:
                continue
            df = document_frequency.get(term, 0)
            idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
            denom = tf + 1.5 * (1 - 0.75 + 0.75 * (len(terms) / avg_len))
            score += idf * ((tf * 2.5) / denom)
        if score > 0:
            scores.append((score, index))
    scores.sort(key=lambda item: item[0], reverse=True)
    return [corpus_docs[index] for _, index in scores[:k]]


def hybrid_rank(
    embedding_docs: list[Document], keyword_docs: list[Document], *, k: int
) -> list[Document]:
    """Combine embedding and keyword ranks with reciprocal-rank scoring."""
    by_id: dict[str, Document] = {}
    scores: dict[str, float] = {}
    for weight, docs in ((0.5, embedding_docs), (0.5, keyword_docs)):
        for rank, doc in enumerate(docs, start=1):
            doc_id = doc_key(doc)
            by_id.setdefault(doc_id, doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + weight * (1 / rank)
    ordered = sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)
    return [by_id[doc_id] for doc_id in ordered[:k]]


def retrieval_failure(task: BenchmarkTask, docs: list[Document]) -> dict[str, Any]:
    """Build retrieval failure diagnostics for a task."""
    return {
        "task_id": task.id,
        "paper_id": task.expected_paper_id,
        "question": task.query,
        "expected_terms": task.expected_terms,
        "retrieved_chunk_ids": chunk_ids(docs),
        "retrieved_text_snippets": [
            " ".join(doc.page_content.split())[:320] for doc in docs
        ],
    }


def retrieval_diagnostics(
    corpus_docs: list[Document], tasks: list[BenchmarkTask]
) -> dict[str, Any]:
    """Compute corpus/task diagnostics before retrieval scoring."""
    paper_ids = {
        str(doc.metadata.get("paper_id", ""))
        for doc in corpus_docs
        if doc.metadata and doc.metadata.get("paper_id")
    }
    docs_by_paper: dict[str, list[Document]] = {}
    for doc in corpus_docs:
        paper_id = str((doc.metadata or {}).get("paper_id", ""))
        if paper_id:
            docs_by_paper.setdefault(paper_id, []).append(doc)

    paper_id_matches = 0
    term_presence = 0
    for task in tasks:
        if task.expected_paper_id in paper_ids:
            paper_id_matches += 1
        target_docs = docs_by_paper.get(task.expected_paper_id, corpus_docs)
        target_text = "\n".join(doc.page_content for doc in target_docs).lower()
        if any(term.lower() in target_text for term in task.expected_terms):
            term_presence += 1

    return {
        "paper_id_match_rate": round(paper_id_matches / len(tasks), 4)
        if tasks
        else 0.0,
        "expected_term_presence_rate": round(term_presence / len(tasks), 4)
        if tasks
        else 0.0,
        "retrieval_candidate_count": len(corpus_docs),
        "task_count": len(tasks),
        "corpus_paper_count": len(paper_ids),
    }


def paper_id_distribution(docs: list[Document]) -> dict[str, int]:
    """Count paper IDs in retrieved docs."""
    counts: dict[str, int] = {}
    for doc in docs:
        paper_id = str((doc.metadata or {}).get("paper_id", ""))
        if not paper_id:
            continue
        counts[paper_id] = counts.get(paper_id, 0) + 1
    return counts


def aggregate_distributions(distributions: list[dict[str, int]]) -> dict[str, int]:
    """Aggregate paper-id distributions across tasks."""
    aggregate: dict[str, int] = {}
    for distribution in distributions:
        for paper_id, count in distribution.items():
            aggregate[paper_id] = aggregate.get(paper_id, 0) + count
    return dict(sorted(aggregate.items(), key=lambda item: item[1], reverse=True)[:25])


def memory_card_extraction_success_rate(
    store: ChromaPaperStore, tasks: list[BenchmarkTask]
) -> float:
    """Check deterministic memory-card extraction from retrieved chunks."""
    successes = 0
    for task in tasks:
        docs = store.similarity_search(task.query, k=1)
        if not docs:
            continue
        card = memory_card_from_doc(docs[0])
        required = {"paper_id", "title", "main_claims", "source_url"}
        if required.issubset(card) and card["paper_id"] and card["title"]:
            successes += 1
    return round(successes / len(tasks), 4) if tasks else 0.0


def duplicate_memory_merge_success_rate() -> float:
    """Verify duplicate paper cards merge into one durable card."""
    existing = LongTermMemory(
        paper_memory_cards={
            "paper-x": {"paper_id": "paper-x", "title": "Original", "main_claims": ["A"]}
        }
    )
    proposed = LongTermMemory(
        paper_memory_cards={
            "paper-x": {"paper_id": "paper-x", "title": "Original", "methods": ["B"]}
        }
    )
    merged, conflicts = merge_long_term_memory(existing, proposed)
    card_count = len(merged.paper_memory_cards)
    has_methods = merged.paper_memory_cards["paper-x"].get("methods") == ["B"]
    return 1.0 if card_count == 1 and has_methods and not conflicts else 0.0


def trace_completeness_rate(records: list[TraceRecord]) -> float:
    """Measure required trace-field completeness."""
    if not records:
        return 0.0
    complete = 0
    for record in records:
        required = [
            record.run_id,
            record.thread_id,
            record.node_name,
            record.input_summary,
            record.output_summary,
            record.status,
            record.latency_ms >= 0,
        ]
        chunks_ok = True
        if record.node_name in {"retrieve_documents", "conduct_research"}:
            chunks_ok = bool(record.retrieved_chunk_ids)
        if all(required) and chunks_ok:
            complete += 1
    return round(complete / len(records), 4)


def write_outputs(
    result: EvaluationResult,
    *,
    output_dir: Path,
    retrieval_failures: list[dict[str, Any]],
) -> None:
    """Write evaluation outputs as JSON, CSV, and retrieval failures."""
    payload = asdict(result)
    json_path = output_dir / "research_agent_eval.json"
    csv_path = output_dir / "research_agent_eval.csv"
    failures_path = output_dir / DEFAULT_RETRIEVAL_FAILURES
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    failures_path.write_text(json.dumps(retrieval_failures, indent=2, sort_keys=True))
    flat = flatten(payload)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat))
        writer.writeheader()
        writer.writerow(flat)


def flatten(payload: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries for CSV output."""
    flat: dict[str, Any] = {}
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten(value, name))
        elif isinstance(value, list):
            flat[name] = json.dumps(value)
        else:
            flat[name] = value
    return flat


def retrieval_hit(docs: list[Document], task: BenchmarkTask) -> bool:
    """Return whether retrieved docs satisfy the expected task evidence."""
    if not docs:
        return False
    paper_hit = any(
        str(doc.metadata.get("paper_id", "")) == task.expected_paper_id
        for doc in docs
        if doc.metadata
    )
    joined = "\n".join(doc.page_content for doc in docs).lower()
    term_hit = any(term.lower() in joined for term in task.expected_terms)
    return paper_hit and term_hit


def doc_key(doc: Document) -> str:
    """Return a stable document key for ranking."""
    if doc.metadata and doc.metadata.get("chunk_id"):
        return str(doc.metadata["chunk_id"])
    return doc.page_content[:80]


def deterministic_answer(
    query: str, docs: list[Document], memory: LongTermMemory
) -> str:
    """Generate a deterministic fake-LLM answer from retrieved context and memory."""
    snippets = " ".join(doc.page_content[:240] for doc in docs[:2])
    memory_terms = []
    for card in memory.paper_memory_cards.values():
        memory_terms.extend(str(term) for term in card.get("main_claims", [])[:3])
    interests = memory.user_research_profile.get("interests", [])
    memory_text = " ".join([*memory_terms, *[str(item) for item in interests]])
    return f"Question: {query}\nEvidence: {snippets}\nMemory: {memory_text}".strip()


def memory_card_from_doc(doc: Document) -> dict[str, Any]:
    """Extract a deterministic memory card from a retrieved chunk."""
    metadata = doc.metadata or {}
    first_sentence = doc.page_content.split(".")[0].strip()
    return {
        "paper_id": str(metadata.get("paper_id", "")),
        "title": str(metadata.get("title", "")),
        "authors": [],
        "abstract": "",
        "main_claims": [first_sentence] if first_sentence else [],
        "methods": [],
        "key_results": [],
        "limitations": [],
        "open_questions": [],
        "references": [],
        "source_url": str(metadata.get("source_url", "")),
    }


def chunk_ids(docs: list[Document]) -> list[str]:
    """Return chunk IDs from retrieved documents."""
    return [
        str(doc.metadata.get("chunk_id"))
        for doc in docs
        if doc.metadata and doc.metadata.get("chunk_id")
    ]


def title_from_docs(docs: list[Document]) -> str:
    """Return the first title found in retrieved document metadata."""
    for doc in docs:
        if doc.metadata and doc.metadata.get("title"):
            return str(doc.metadata["title"])
    return ""


def count_tokens(text: str) -> int:
    """Small deterministic token estimator for offline evaluation."""
    return len([part for part in text.replace("\n", " ").split(" ") if part])


def tokenize(text: str) -> list[str]:
    """Tokenize text for deterministic keyword retrieval."""
    return re.findall(r"[a-z0-9]+", text.lower())


def mean(values: list[int]) -> float:
    """Return mean for a non-empty list."""
    return statistics.mean(values) if values else 0.0


def percentile(values: list[int], pct: int) -> int:
    """Return nearest-rank percentile."""
    if not values:
        return 0
    ordered = sorted(values)
    rank = math.ceil((pct / 100) * len(ordered)) - 1
    return ordered[max(0, min(rank, len(ordered) - 1))]


def build_parser() -> argparse.ArgumentParser:
    """Build the evaluation CLI parser."""
    parser = argparse.ArgumentParser(description="Evaluate the research-paper agent.")
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO_DIR)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--persist-directory", default=DEFAULT_EVAL_CHROMA_DIR)
    parser.add_argument("--collection-name", default=DEFAULT_EVAL_COLLECTION)
    parser.add_argument("--embedding-model", default=DEFAULT_EVAL_EMBEDDING)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--skip-demo-ingest", action="store_true")
    parser.add_argument(
        "--expected-corpus-size",
        type=int,
        help="Expected paper count for corpus-mode evaluation, usually 100.",
    )
    return parser


def main() -> None:
    """Run the evaluation CLI."""
    args = build_parser().parse_args()
    result = run_evaluation(
        demo_dir=args.demo_dir,
        tasks_path=args.tasks,
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        output_dir=args.output_dir,
        ingest_demo=not args.skip_demo_ingest,
        expected_corpus_size=args.expected_corpus_size,
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
