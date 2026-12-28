"""Embeddings with provider fallback.

- Gemini key present -> GoogleGenerativeAIEmbeddings
  (``gemini-embedding-001`` by default; the old ``text-embedding-004``
  was shut down on the Gemini API, do not use it)
- Ollama reachable   -> OllamaEmbeddings (nomic-embed-text, local)
- Neither            -> deterministic hashing embeddings, so FAISS
  indexing/retrieval still work offline (lexical similarity only).

Fallback is dimension-safe: if document embedding fails, the whole index
is built with hashing vectors and queries use hashing too. If documents
succeeded with the primary model but a later query fails, we raise a
clean error instead of querying a 3072-dim index with a 512-dim vector.
"""

import hashlib
import logging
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

logger = logging.getLogger(__name__)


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


class _FallbackEmbeddings(Embeddings):
    """Primary embeddings with a dimension-consistent hashing fallback."""

    def __init__(self, primary):
        self.primary = primary
        self.fallback = HashingEmbeddings()
        self._failed = False
        self._primary_dim = None

    @staticmethod
    def _check(vectors):
        if not vectors or not vectors[0]:
            raise ValueError("Embedding provider returned no vectors.")
        dim = len(vectors[0])
        if any(len(v) != dim for v in vectors):
            raise ValueError("Embedding provider returned inconsistent dimensions.")
        return dim

    def embed_documents(self, texts):
        if not self._failed:
            try:
                vectors = self.primary.embed_documents(texts)
                self._primary_dim = self._check(vectors)
                return vectors
            except Exception as exc:  # log type only, never the API key/body
                logger.warning("Primary embeddings failed (%s); using hashing fallback.", type(exc).__name__)
                self._failed = True
        return self.fallback.embed_documents(texts)

    def embed_query(self, text):
        if self._failed:
            return self.fallback.embed_query(text)
        try:
            vector = self.primary.embed_query(text)
            dim = self._check([vector])
        except Exception as exc:
            logger.warning("Primary embedding query failed (%s).", type(exc).__name__)
            if self._primary_dim is not None and self._primary_dim != self.fallback.dim:
                # Index was built with primary vectors; a hashing query
                # vector would crash FAISS / return garbage.
                raise RuntimeError(
                    "Embedding service is temporarily unavailable. "
                    "Please re-index your code and try again."
                ) from None
            self._failed = True
            return self.fallback.embed_query(text)
        if self._primary_dim is not None and dim != self._primary_dim:
            raise RuntimeError(
                "Embedding service returned an unexpected vector size. "
                "Please re-index your code and try again."
            )
        return vector


def get_embeddings():
    provider = llm_provider()
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return _FallbackEmbeddings(
            GoogleGenerativeAIEmbeddings(
                model=GEMINI_EMBEDDING_MODEL,
                google_api_key=get_gemini_api_key(),
            )
        )
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return _FallbackEmbeddings(
            OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
        )
    return HashingEmbeddings()
