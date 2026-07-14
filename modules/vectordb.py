import os
from typing import Optional
import chromadb
from langchain_core.documents import Document
from langchain_chroma import Chroma
from modules.embeddings import get_embeddings
from config import CHROMA_PATH

# Module-level persistent client — reused across calls to avoid file locks
_persistent_client: Optional[chromadb.PersistentClient] = None
COLLECTION_NAME = "codesage"


def _get_persistent_client() -> chromadb.PersistentClient:
    """Return (or create) the module-level persistent ChromaDB client."""
    global _persistent_client
    if _persistent_client is None:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        _persistent_client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _persistent_client


def build_vectorstore(
    chunks: list,
    existing_client=None,
) -> Chroma:
    """
    Build a ChromaDB vector store from document chunks.

    Uses a single persistent client that is never closed, avoiding WinError 32
    file-lock issues on Windows. The collection is deleted and recreated each
    time so stale data is always cleared.
    """
    embeddings = get_embeddings()
    client = _get_persistent_client()

    # Delete the old collection if it exists — no file deletion needed
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    vectorstore.add_documents(chunks)
    return vectorstore


def load_vectorstore() -> Optional[Chroma]:
    """Load the existing ChromaDB collection. Returns None if not found."""
    try:
        client = _get_persistent_client()
        embeddings = get_embeddings()
        # Check collection exists
        client.get_collection(COLLECTION_NAME)
        return Chroma(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )
    except Exception:
        return None


def get_retriever(vectorstore: Chroma, k: int = 5):
    """Return a retriever that fetches the top-k most relevant chunks."""
    return vectorstore.as_retriever(search_kwargs={"k": k})
