# Public Corpus Manifest

Use this directory for the checked-in 100-paper public AI/LLM/agent/RAG corpus manifest.

The recommended workflow is to ingest the static manifest:

```bash
ALLOW_NETWORK=1 make ingest-corpus INGEST_ARGS="--manifest data/corpus/public_ai_llm_agent_rag_100.json --require-count 100 --embedding-model openai/text-embedding-3-small"
```

Live arXiv discovery is optional and may hit API rate limits:

```bash
ALLOW_NETWORK=1 make ingest-corpus INGEST_ARGS="--write-manifest-live --manifest-output data/corpus/public_ai_llm_agent_rag_100.json --require-count 100"
```

Run evaluation against that corpus:

```bash
make eval EVAL_ARGS="--skip-demo-ingest --expected-corpus-size 100 --embedding-model openai/text-embedding-3-small --persist-directory .chroma/papers --collection-name arxiv_papers"
```

The repository intentionally does not download public papers during tests.
