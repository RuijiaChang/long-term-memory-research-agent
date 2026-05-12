# Long-Term Memory Research Agent for Paper Review

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent-green)
![Tests](https://img.shields.io/badge/tests-35%20passed%2C%201%20skipped-brightgreen)

## Overview

This project is a stateful research-paper review agent built with LangGraph, FastAPI, ChromaDB, Redis, PostgreSQL, and Docker. It ingests public arXiv papers, parses and chunks paper text by section, indexes chunks in ChromaDB, and answers paper-review questions using a multi-step LangGraph workflow.

Long-term memory matters for paper review because useful research work often spans many reading sessions. A reviewer may compare papers, revisit unresolved questions, retain preferences about summary style, and build durable knowledge about methods, claims, limitations, and follow-up ideas. A normal RAG system answers one question at a time from retrieved chunks. This project maintains persistent research memory across sessions by compressing reading traces into structured memory cards and retrieving them alongside paper evidence.

This is not a basic RAG chatbot. It combines paper retrieval, memory retrieval, checkpointed graph state, structured trace logging, and evaluation metrics that measure memory-agent infrastructure: compression, cross-session retention, rollback behavior, trace completeness, and retrieval quality over a 100-paper public corpus.

## Key Features

- 100-paper public AI/LLM/Agent/RAG corpus ingestion
- PDF/text paper parsing, section chunking, and ChromaDB indexing
- Hybrid retrieval with deterministic/dense retrieval plus BM25 keyword search
- Short-term, mid-term, and long-term memory layers
- Structured paper memory-card extraction and duplicate-memory merging
- Session context compression for reusable research memory
- Cross-session information retention benchmark
- LangGraph checkpointing for graph state persistence
- Step-level trace logging for debugging and replaying execution timelines
- Dockerized test and evaluation workflow

## Architecture

```text
User Question
  -> FastAPI
  -> LangGraph Agent
  -> Memory Retrieval
  -> Paper Retrieval
  -> Answer Generation
  -> Memory Extraction / Merge
  -> Checkpoint + Trace Logging
  -> Response
```

Storage responsibilities:

- **ChromaDB**: paper chunks, metadata, and vector retrieval.
- **Redis**: session/memory cache for mid-term memory and long-term memory acceleration.
- **PostgreSQL**: long-term memory metadata, checkpoints, trace logs, and reading tasks.
- **Docker Compose**: reproducible local stack for the API, PostgreSQL, Redis, and persistent Chroma storage.

Core code paths:

- `src/paper_ingestion/`: arXiv/PDF/text ingestion, parsing, chunking, and Chroma storage.
- `src/retrieval_graph/`: LangGraph research agent and researcher subgraph.
- `src/shared/`: memory, retrieval, checkpointing, tracing, tasks, and health checks.
- `src/evaluation/`: deterministic evaluation pipeline and retrieval diagnostics.

## Memory Design

The agent does not rely on the LLM itself remembering prior sessions. Memory is externalized into graph state and persistent stores, then injected back into the graph when relevant.

1. **Short-term memory**
   - Active thread state
   - Current paper and current question
   - Recently retrieved chunk IDs

2. **Mid-term memory**
   - Recent reading sessions
   - Unresolved questions
   - Recently discussed papers
   - Stored in Redis with TTL/recency pruning

3. **Long-term memory**
   - Structured paper memory cards
   - User research interests
   - Cross-session research profile
   - Reusable paper-level insights
   - Stored durably in PostgreSQL with Redis cache support

Long-term updates are merged with conflict detection. Duplicate paper cards are merged instead of creating uncontrolled duplicates.

## Checkpointing and Trace Logging

LangGraph checkpointing is used for graph state persistence. Rollback support is state-level recovery around risky steps such as memory updates. It does not automatically undo arbitrary external database side effects unless those side effects are explicitly handled by the code.

Trace replay is log replay, not deterministic re-execution of raw LLM reasoning. The trace stores node name, input/output summaries, retrieved chunk IDs, memory update IDs, status, latency, and error type. This makes debugging and audit review practical without storing full prompts or private reasoning.

## Evaluation

Current verified resume-scale metrics:

| Metric | Result |
|---|---:|
| Public paper corpus | 100 papers |
| Raw corpus size | 2.0M+ tokens |
| Indexed chunks | 8,397 |
| Hybrid Retrieval Recall@3 | 75% |
| Hybrid Retrieval Recall@5 | 85% |
| Session context compression | 56.3K -> 3.3K tokens |
| Estimated token reduction | 94.2% |
| p50 latency | 2.63s |
| p95 latency | 2.84s |
| Docker tests | 35 passed, 1 skipped |

The first demo benchmark is intentionally small and deterministic. Resume-scale metrics are only reported when `evaluation_mode=corpus` and `resume_scale_ready=true`.

Corpus-aligned benchmark tasks are generated from the actually ingested Chroma collection. The builder samples real papers and real chunks, then derives expected retrieval terms from those chunks. This avoids reporting 100-paper metrics from demo tasks or manifest metadata alone.

Evaluation outputs:

- `evaluation_results/research_agent_eval.json`
- `evaluation_results/research_agent_eval.csv`
- `evaluation_results/retrieval_failures.json`

## Quickstart

```bash
git clone <repo-url>
cd long-term-memory-research-agent
cp .env.example .env
```

Fill in environment values as needed:

- `OPENAI_API_KEY` if using real OpenAI LLMs or embeddings.
- `LANGSMITH_API_KEY` only if using optional LangSmith evaluation/tracing.
- Local tests and demo evaluation can run with deterministic fake model/embedding paths where supported.

## Run with Docker

Start the local stack and run tests:

```bash
make docker-up
make docker-test
```

Ingest the checked-in 100-paper public corpus manifest:

```bash
ALLOW_NETWORK=1 make docker-ingest-corpus INGEST_ARGS="--manifest data/corpus/public_ai_llm_agent_rag_100.json --require-count 100 --persist-directory .chroma/papers --collection-name arxiv_papers --allow-network"
```

Run resume-scale evaluation:

```bash
make docker-eval EVAL_ARGS="--skip-demo-ingest --expected-corpus-size 100 --persist-directory .chroma/papers --collection-name arxiv_papers"
```

Inspect results:

```bash
python -m json.tool evaluation_results/research_agent_eval.json
```

Stop and clean Docker volumes:

```bash
make docker-down
```

## Local Development

```bash
make test
make eval
```

- `make test`: offline/local tests.
- `make docker-test`: Dockerized unit and integration tests.
- `make ingest-corpus`: local corpus ingestion command.
- `make docker-ingest-corpus`: corpus ingestion inside Docker.
- `make eval`: local deterministic evaluation.
- `make docker-eval`: evaluation inside Docker.
- `make build-corpus-benchmark`: build corpus-aligned benchmark tasks from the actual Chroma collection.

## API Endpoints

Implemented FastAPI endpoints:

- `GET /health`: backend and dependency health report.
- `POST /ingest`: ingest arXiv IDs, PDF URLs, or local paper files into ChromaDB.
- `GET /trace/{run_id}/replay`: return ordered structured trace replay for a run.
- `POST /tasks`: create a reading task.
- `PATCH /tasks/{task_id}`: update reading task status and next action.
- `POST /tasks/{task_id}/advance`: create the next scheduled instance for a recurring task.

Run the API:

```bash
uvicorn paper_ingestion.api:app --reload
```

## Repository Structure

```text
src/
  paper_ingestion/          # PDF/text ingestion, parsing, chunking, Chroma storage, FastAPI app
  retrieval_graph/          # LangGraph agent and researcher subgraph
  shared/                   # memory, retrieval, checkpointing, tracing, health, tasks
  evaluation/               # evaluation pipeline
scripts/
  ingest_corpus.py
  build_corpus_benchmark.py
  evaluate_research_agent.py
data/
  demo_papers/              # small offline demo papers
  corpus/                   # checked-in 100-paper public corpus manifest
evaluation/
  benchmark_tasks_corpus.jsonl
evaluation_results/
  research_agent_eval.json
  research_agent_eval.csv
  retrieval_failures.json
tests/
  unit_tests/
  integration_tests/
  fixtures/
```

## Reproducibility Notes

- The 100-paper public corpus manifest is checked in at `data/corpus/public_ai_llm_agent_rag_100.json`.
- Live arXiv discovery is optional and can hit rate limits.
- Network access for corpus PDF ingestion must be explicitly enabled with `ALLOW_NETWORK=1` or `--allow-network`.
- Ordinary tests do not require LangSmith.
- LangSmith is optional for trace observability and evaluation workflows.
- Evaluation reports `paper_count` from the actual Chroma collection, not from the manifest alone.

## Limitations

- Retrieval quality depends on PDF parsing and chunking quality.
- Trace replay is log replay, not exact LLM re-execution.
- Checkpoint rollback is state-level recovery and does not automatically undo arbitrary external database side effects unless explicitly handled.
- Evaluation uses corpus-aligned benchmark tasks generated from ingested chunks.
- Some paper PDFs contain noisy extracted text, references, tables, or formatting artifacts.

## Future Work

- Add SPECTER/SciBERT paper embeddings.
- Add richer PDF section parsing.
- Add UI for trace inspection and memory card editing.
- Add human-in-the-loop memory approval.
- Add LangSmith experiment dashboard integration.
