"""Embeddings with provider fallback.

- Gemini key present -> GoogleGenerativeAIEmbeddings (text-embedding-004)
- Ollama reachable   -> OllamaEmbeddings (nomic-embed-text, local)
- Neither            -> deterministic hashing embeddings, so FAISS
  indexing/retrieval still work offline (lexical similarity only).
"""

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

from config import (
    EMBEDDING_MODEL,
    GEMINI_EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
    get_gemini_api_key,
    llm_provider,
)


class HashingEmbeddings(Embeddings):
    """Offline bag-of-words hashing embeddings (no API, no download)."""

    def __init__(self, dim=512):
        self.dim = dim

    def _embed(self, text):
        vec = [0.0] * self.dim
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower()):
            idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


def get_embeddings():
    provider = llm_provider()
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=GEMINI_EMBEDDING_MODEL,
            google_api_key=get_gemini_api_key(),
        )
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    return HashingEmbeddings()
