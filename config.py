"""Central config + LLM provider detection.

Provider priority (free deployment friendly):
1. Gemini  - if GEMINI_API_KEY (or GOOGLE_API_KEY) is set in the
   environment or in Streamlit secrets (Streamlit Community Cloud).
2. Ollama  - local only, if a server answers on OLLAMA_BASE_URL.
3. None    - static-analyzer-only mode (deterministic error detection
   + fixes still work; no LLM explanations).

No secrets are stored in this repo. On Streamlit Community Cloud add
GEMINI_API_KEY under App settings -> Secrets.
"""

import os
import urllib.request

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:1.5b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

EMBEDDING_MODEL = os.environ.get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.environ.get(
    "GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"
)

UPLOAD_FOLDER = "uploads"

SUPPORTED_EXTENSIONS = [
    ".py", ".java", ".cpp", ".c", ".js", ".ts", ".html", ".css", ".md",
]


def get_gemini_api_key():
    """GEMINI_API_KEY / GOOGLE_API_KEY from env or Streamlit secrets."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.environ.get(name)
        if value:
            return value
    try:
        import streamlit as st

        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            if name in st.secrets and st.secrets[name]:
                return str(st.secrets[name])
    except Exception:
        pass
    return None


def _ollama_reachable(timeout=0.6):
    try:
        with urllib.request.urlopen(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=timeout
        ) as resp:
            return resp.status == 200
    except Exception:
        return False


_provider_cache = None


def llm_provider():
    """Return 'gemini', 'ollama', or 'none' (cached per process)."""
    global _provider_cache
    if _provider_cache is None:
        if get_gemini_api_key():
            _provider_cache = "gemini"
        elif _ollama_reachable():
            _provider_cache = "ollama"
        else:
            _provider_cache = "none"
    return _provider_cache


def provider_label():
    provider = llm_provider()
    if provider == "gemini":
        return f"Gemini ({GEMINI_MODEL})"
    if provider == "ollama":
        return f"Ollama local ({OLLAMA_MODEL})"
    return "Static analyzer only (no LLM configured)"
