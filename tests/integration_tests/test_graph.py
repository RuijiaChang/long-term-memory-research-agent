import os
from contextlib import contextmanager
from typing import Generator

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langsmith")

from langchain_core.runnables import RunnableConfig
from langchain_core.vectorstores import VectorStore
from langsmith import expect, unit

from shared.configuration import BaseConfiguration
from shared.retrieval import make_text_encoder


@contextmanager
def make_elastic_vectorstore(
    configuration: BaseConfiguration,
) -> Generator[VectorStore, None, None]:
    """Configure this agent to connect to a specific elastic index."""
    from langchain_elasticsearch import ElasticsearchStore

    embedding_model = make_text_encoder(configuration.embedding_model)
    vstore = ElasticsearchStore(
        es_user=os.environ["ELASTICSEARCH_USER"],
        es_password=os.environ["ELASTICSEARCH_PASSWORD"],
        es_url=os.environ["ELASTICSEARCH_URL"],
        index_name="langchain_index",
        embedding=embedding_model,
    )
    yield vstore


@pytest.mark.asyncio
@unit
async def test_retrieval_graph() -> None:
    required_env = ["ELASTICSEARCH_URL", "ELASTICSEARCH_USER", "ELASTICSEARCH_PASSWORD"]
    if any(name not in os.environ for name in required_env):
        pytest.skip("Elasticsearch integration test requires local Elasticsearch env")

    from index_graph import graph as index_graph
    from retrieval_graph import graph

    simple_doc = (
        "A test arXiv paper reports that its main limitation is evaluating only "
        "small synthetic datasets, which may not represent real-world research workloads."
    )
    config = RunnableConfig(
        configurable={
            "retriever_provider": "elastic-local",
            "embedding_model": "openai/text-embedding-3-small",
        }
    )
    configuration = BaseConfiguration.from_runnable_config(config)

    doc_id = "test_id"
    result = await index_graph.ainvoke(
        {"docs": [{"page_content": simple_doc, "id": doc_id}]}, config
    )
    expect(result["docs"]).against(lambda x: not x)  # we delete after the end
    # test general query
    res = await graph.ainvoke(
        {"messages": [("user", "Hi! How are you?")]},
        config,
    )
    expect(res["router"]["type"]).to_contain("general")

    # test query that needs more info
    res = await graph.ainvoke(
        {"messages": [("user", "I am having issues with the tools")]},
        config,
    )
    expect(res["router"]["type"]).to_contain("more-info")

    # test paper-related query
    res = await graph.ainvoke(
        {"messages": [("user", "What limitation does the indexed paper discuss?")]},
        config,
    )
    expect(res["router"]["type"]).to_contain("paper")
    response = str(res["messages"][-1].content)
    expect(response.lower()).to_contain("synthetic")

    # clean up after test
    with make_elastic_vectorstore(configuration) as vstore:
        await vstore.adelete([doc_id])
