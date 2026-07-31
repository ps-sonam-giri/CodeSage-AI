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
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def load_vectorstore():
    """
    ChromaDB had persistent storage; FAISS is in-memory only.
    Returns None — callers handle the None case by requiring re-indexing.
    """
    return None


def get_retriever(vectorstore: FAISS, k: int = 5):
    """Return a retriever that fetches the top-k most relevant chunks."""
    return vectorstore.as_retriever(search_kwargs={"k": k})
