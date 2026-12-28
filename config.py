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

# ---------------------------------------------------------------------------
# Production safety limits (free-tier friendly; enforced in loader/app/reviewer)
# ---------------------------------------------------------------------------
MAX_ZIP_UPLOAD_BYTES = 10 * 1024 * 1024      # compressed ZIP size
MAX_ZIP_ENTRIES = 500                        # entries inspected in a ZIP
MAX_EXTRACTED_BYTES = 25 * 1024 * 1024       # total uncompressed bytes extracted
MAX_FILE_BYTES = 512 * 1024                  # per source file indexed
MAX_INDEX_FILES = 200                        # files indexed from one ZIP
MAX_TOTAL_INDEX_CHARS = 2_000_000            # total indexed text
MAX_CHUNKS = 2500                            # chunks embedded per index
MAX_SNIPPET_CHARS = 60_000                   # code sent to review/fix at once
MAX_QUESTION_CHARS = 2_000                   # Ask-tab question
MAX_ISSUE_CHARS = 2_000                      # Fix-tab issue description
MAX_REVIEW_FILES = 30                        # auto LLM reviews per ZIP (quota guard)
MAX_CHAT_MESSAGES = 50                       # kept in session state

# Compiling untrusted Java/C/C++ with javac/gcc is OFF by default in
# production. Opt in locally only: CODESAGE_ALLOW_COMPILER_CHECKS=1
ALLOW_COMPILER_CHECKS = os.environ.get(
    "CODESAGE_ALLOW_COMPILER_CHECKS", ""
).strip().lower() in {"1", "true", "yes"}
