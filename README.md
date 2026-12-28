# CodeSage AI

AI code reviewer and fixer: upload a project ZIP or paste a snippet, get a
file-by-file review, deterministic bug fixes, and RAG chat over your code.

**Live demo:** https://codesage-ai-sonam.streamlit.app/

Built with Streamlit, LangChain, FAISS, a deterministic static analyzer, and
Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`) on the free
tier. Locally it can run fully offline with Ollama instead.

> **Privacy:** when Gemini is configured, submitted code is sent to Google's
> Gemini API for review/embedding. Don't upload secrets, API keys, or code
> you can't share. Uploads are extracted to a per-session temp directory,
> indexed in memory, and not stored after the session. With local Ollama
> (or no LLM), no code leaves your machine.

---

## Features

- **Code Review** — syntax, spelling, logic, runtime, infinite-loop and
  index errors, verified by static analysis before the LLM sees the code
- **Code Fix** — deterministic rule-based fixes for verified errors, plus
  LLM explanation
- **ZIP Project Review** — file-by-file review with progress (auto-review
  capped at 30 files to protect free-tier quota; all files stay searchable)
- **Ask About Code** — RAG questions over the indexed codebase (FAISS)
- **Multi-language** — Python, Java, C, C++, JavaScript, TypeScript, HTML,
  CSS, Markdown
- **Graceful degradation** — no API key? Static analysis + deterministic
  fixes still work, and retrieval falls back to offline hashing embeddings

## Safety limits (production)

| Limit | Value |
|---|---|
| ZIP upload | 10 MB compressed, 500 entries, 25 MB extracted |
| Per source file | 512 KB, max 200 files / 2M chars indexed |
| Snippet review/fix | 60,000 characters |
| Question / issue text | 2,000 characters |
| Auto ZIP review | first 30 files (1 LLM call each) |

ZIP extraction rejects path traversal, absolute paths, symlinks, encrypted
entries and zip bombs, and only extracts supported source extensions.
Compiling untrusted Java/C/C++ with `javac`/`gcc` is **off by default**;
enable locally only with `CODESAGE_ALLOW_COMPILER_CHECKS=1`.

---

## Deploy on Streamlit Community Cloud (free)

1. Push this repo to GitHub. **Never commit a real API key** —
   `.streamlit/secrets.toml` is gitignored.
2. Get a free Gemini key from [Google AI Studio](https://aistudio.google.com/apikey).
3. On [share.streamlit.io](https://share.streamlit.io) → **Create app** →
   pick this repo/branch, main file `app.py`.
4. **Advanced settings → Python version: 3.12** (the pinned
   `requirements.txt` is tested on 3.12).
5. **App settings → Secrets**, add exactly:

   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```

   (See `.streamlit/secrets.toml.example`. Do not set `GEMINI_MODEL` /
   `GEMINI_EMBEDDING_MODEL` unless you know the model ID is current —
   deprecated IDs such as `text-embedding-004` will fail.)
6. **App settings → Sharing:** set who can view to **anyone with the link**
   if this is a public portfolio demo, otherwise visitors hit a login wall.
7. Deploy. After changing secrets, reboot the app (provider detection is
   cached per process).

Free-tier notes: the app sleeps when idle (first visit wakes it), Gemini
free quota is shared by all visitors, and the FAISS index is in-memory per
session — re-upload after a restart.

## Run locally

```bash
git clone https://github.com/ps-sonam-giri/CodeSage-AI.git
cd CodeSage-AI
python -m venv venv && source venv/bin/activate   # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py        # http://localhost:8501
```

LLM options, in priority order:

1. **Gemini** — set `GEMINI_API_KEY` in the environment or in
   `.streamlit/secrets.toml` (copy the `.example`, never commit it).
2. **Ollama (offline)** — install [Ollama](https://ollama.com), then
   `ollama pull qwen2.5-coder:1.5b && ollama pull nomic-embed-text`.
3. **None** — static-analyzer-only mode.

Optional env overrides: `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`,
`OLLAMA_MODEL`, `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_BASE_URL`.

## Tests

```bash
python -m unittest discover -s tests -v
```

Covers ZIP traversal/bomb guards, input caps, embedding fallback
dimension safety, static analysis, and review/fix/ask in static-only mode
(no API key needed).

## Project structure

```
app.py                  Streamlit UI (sidebar, Review/Fix/Ask tabs)
config.py               Provider detection, model IDs, safety limits
modules/
  loader.py             Safe ZIP extraction + file loading
  splitter.py           Language-aware chunking (1000 chars, 150 overlap)
  embeddings.py         Gemini / Ollama / hashing embeddings + fallback
  vectordb.py           In-memory FAISS index + retriever
  rag.py                LLM factory + RAG chain
  reviewer.py           review_code / fix_code / ask_about_code
  static_analyzer.py    AST + rule-based verified error detection
  code_fixer.py         Deterministic rule-based fixes
prompts/                Review / fix / QA prompt templates
utils/helpers.py        Prompt loading, source formatting
tests/                  Unit tests (unittest, no network)
.streamlit/             Theme/server config + secrets example
```

## License

MIT
