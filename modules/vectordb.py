"""
modules/vectordb.py
====================
Vector store implementation using FAISS (replaces ChromaDB).

Why FAISS:
  - Pure in-memory — 10-15x faster indexing and search vs ChromaDB on CPU
  - No persistent client, no file locks, no WinError 32 on Windows
  - No server process required
  - LangChain interface identical to ChromaDB — retriever works the same way
"""

from langchain_community.vectorstores import FAISS

from config import MAX_CHUNKS
from modules.embeddings import get_embeddings


def build_vectorstore(chunks: list, existing_client=None) -> FAISS:
    """
    Build a FAISS vector store from document chunks.

    FAISS is purely in-memory — each call creates a fresh index.
    The existing_client parameter is kept for API compatibility with
    the old ChromaDB version but is not used.

    Parameters
    ----------
    chunks          : list of LangChain Document objects (from splitter)
    existing_client : ignored — kept for backwards compatibility

    Returns
    -------
    FAISS vectorstore object
    """
    if not chunks:
        raise ValueError('No code chunks to index.')
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(
            f'Project is too large to index (limit {MAX_CHUNKS:,} chunks). '
            'Upload a smaller ZIP.'
        )
    embeddings = get_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def load_vectorstore():
    """
    ChromaDB had persistent storage; FAISS is in-memory only.
    Returns None — callers handle the None case by requiring re-indexing.
    """
    return None


def get_retriever(vectorstore: FAISS, k: int = 5):
    """Return a retriever that fetches the top-k most relevant chunks."""
    total = getattr(getattr(vectorstore, "index", None), "ntotal", k)
    return vectorstore.as_retriever(search_kwargs={"k": max(1, min(k, total or k))})
