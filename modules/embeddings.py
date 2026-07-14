from langchain_ollama import OllamaEmbeddings
from config import EMBEDDING_MODEL


def get_embeddings() -> OllamaEmbeddings:
    """Return an OllamaEmbeddings instance using the configured model."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL)
