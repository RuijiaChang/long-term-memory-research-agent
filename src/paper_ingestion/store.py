"""ChromaDB storage for paper chunks."""

from __future__ import annotations

from paper_ingestion.models import PaperChunk

DEFAULT_CHROMA_DIR = ".chroma/papers"
DEFAULT_COLLECTION = "arxiv_papers"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"


class ChromaPaperStore:
    """Persistent ChromaDB store for ingested paper chunks."""

    def __init__(
        self,
        persist_directory: str = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        from shared.retrieval import make_text_encoder
        from langchain_chroma import Chroma

        self.vectorstore = Chroma(
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_function=make_text_encoder(embedding_model),
        )

    def add_chunks(self, chunks: list[PaperChunk]) -> None:
        """Store chunks in ChromaDB."""
        from langchain_core.documents import Document

        if not chunks:
            return
        documents = [
            Document(page_content=chunk.text, metadata=chunk.metadata)
            for chunk in chunks
        ]
        self.vectorstore.add_documents(
            documents,
            ids=[chunk.metadata["chunk_id"] for chunk in chunks],
        )

    def similarity_search(self, query: str, *, k: int = 4) -> list[object]:
        """Retrieve similar paper chunks."""
        return self.vectorstore.similarity_search(query, k=k)
