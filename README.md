# CodeSage AI

A local AI-powered code reviewer and fixer. Upload a project ZIP or paste any code snippet and get a detailed review, bug detection, and a complete fixed version — all running on your machine with no data sent to the cloud.

Built with Streamlit, LangChain, ChromaDB, and Ollama.

---

## Features

- **Code Review** — finds every error: syntax, spelling, typos, logic, runtime, infinite loops, wrong operators, missing keywords
- **Code Fix** — returns the complete corrected file with a list of every change made
- **ZIP Project Review** — upload an entire project as a ZIP and get a file-by-file review with a progress bar
- **Ask About Code** — ask natural language questions about your codebase using RAG
- **Multi-language** — Python, Java, C, C++, JavaScript, TypeScript, HTML, CSS
- **100% local** — no API keys, no internet, no data leaves your machine
- **Static analysis layer** — Python syntax errors, spelling typos, division by zero, infinite loops, and index errors are caught before the LLM even runs

---

## Architecture

```
User
 │
 ▼
┌─────────────────────────────────────────────────────┐
│                  Streamlit UI (app.py)               │
│  Sidebar: Upload ZIP / Paste Snippet                 │
│  Tab 1: Review Code                                  │
│  Tab 2: Fix Code                                     │
│  Tab 3: Ask About Code                               │
└───────────────────────┬─────────────────────────────┘
                        │
          ┌─────────────┼──────────────┐
          ▼             ▼              ▼
   ┌─────────────┐ ┌──────────┐ ┌──────────────┐
   │   loader.py │ │splitter  │ │  reviewer.py │
   │  (ZIP/file  │ │  .py     │ │  (review,    │
   │   loading)  │ │ (chunk)  │ │  fix, ask)   │
   └──────┬──────┘ └────┬─────┘ └──────┬───────┘
          │             │               │
          ▼             ▼               ▼
   ┌─────────────────────────┐  ┌──────────────────┐
   │       vectordb.py        │  │ static_analyzer  │
   │  (ChromaDB vector store) │  │      .py         │
   │  + embeddings.py         │  │ (Python AST,     │
   │  (nomic-embed-text)      │  │  Java/C++ checks)│
   └────────────┬────────────┘  └──────────────────┘
                │                        │
                ▼                        ▼
        ┌──────────────┐        ┌────────────────┐
        │    rag.py    │        │  review_prompt  │
        │ (LangChain   │        │  fix_prompt     │
        │  LCEL chain) │        │  qa_prompt      │
        └──────┬───────┘        └────────────────┘
               │
               ▼
        ┌──────────────┐
        │  Ollama LLM  │
        │ qwen2.5-coder│
        │   :1.5b      │
        └──────────────┘
```

### How a review works step by step

1. User pastes code or uploads ZIP → `loader.py` reads the files
2. `splitter.py` splits files into language-aware chunks (1000 tokens, 150 overlap)
3. `embeddings.py` embeds chunks using `nomic-embed-text` via Ollama
4. `vectordb.py` stores chunks in ChromaDB (persistent, single client to avoid Windows file locks)
5. `static_analyzer.py` runs language-specific checks on the raw code
6. `reviewer.py` formats static results as context, then calls the LLM via `rag.py`
7. The LLM (`qwen2.5-coder:1.5b`) performs a full analysis and returns the review
8. Streamlit renders the result in the Review tab

---

## Project Structure

```
CodeSage-AI/
│
├── app.py                   # Streamlit UI — all pages and session state
├── config.py                # Central config: model names, paths, file extensions
├── requirements.txt         # Python dependencies
├── .gitignore
│
├── modules/
│   ├── __init__.py
│   ├── loader.py            # ZIP extraction and file loading into Documents
│   ├── splitter.py          # Language-aware text chunking
│   ├── embeddings.py        # Ollama nomic-embed-text embeddings
│   ├── vectordb.py          # ChromaDB vector store (build, load, retrieve)
│   ├── rag.py               # LangChain LCEL chain (LLM + retriever)
│   ├── reviewer.py          # review_code, fix_code, ask_about_code logic
│   └── static_analyzer.py   # AST-based Python analysis + typo checks for all languages
│
├── prompts/
│   ├── review_prompt.txt    # Prompt for code review + fix output
│   ├── fix_prompt.txt       # Prompt for dedicated code fixing
│   └── qa_prompt.txt        # Prompt for Ask About Code (RAG Q&A)
│
└── utils/
    ├── __init__.py
    └── helpers.py           # load_prompt, format_source_docs, ensure_dirs
```

### File descriptions

| File | What it does |
|---|---|
| `app.py` | Entry point. Builds the entire Streamlit UI — sidebar, three tabs, session state management, progress bars for ZIP review |
| `config.py` | Single place to change the LLM model, embedding model, ChromaDB path, upload folder, and supported file extensions |
| `modules/loader.py` | Extracts ZIP archives, walks directories, loads source files as LangChain `Document` objects with metadata (source path, language) |
| `modules/splitter.py` | Splits documents into overlapping chunks using `RecursiveCharacterTextSplitter` with language-specific separators for Python, Java, C/C++, JS, HTML |
| `modules/embeddings.py` | Returns an `OllamaEmbeddings` instance using the `nomic-embed-text` model for generating vector representations |
| `modules/vectordb.py` | Manages a persistent ChromaDB client. Builds/rebuilds the vector store by deleting and recreating the collection (avoids Windows WinError 32 file locks) |
| `modules/rag.py` | Builds a LangChain LCEL chain using `OllamaLLM`. `build_rag_chain` is used for the Ask tab (retrieval). Direct LLM calls are used for review/fix |
| `modules/reviewer.py` | Orchestrates the review pipeline: runs static analysis → formats context → calls LLM → returns result. Exposes `review_code`, `fix_code`, `review_all_files`, `ask_about_code` |
| `modules/static_analyzer.py` | Runs real static analysis per language. Python: uses `ast.parse` for syntax errors, AST walking for division by zero, infinite loops, index errors, and a typo dictionary. Java/JS/C++: typo checks and brace matching (falls back gracefully when `javac`/`gcc` are not installed) |
| `prompts/review_prompt.txt` | Instructs the LLM to act as a compiler + reviewer. Lists every error category to check (syntax, spelling, logic, runtime, loops, operators). Asks for fixed code if errors are found |
| `prompts/fix_prompt.txt` | Instructs the LLM to find and fix every error, return the complete corrected file, and list every change with reasons |
| `prompts/qa_prompt.txt` | Instructs the LLM to answer questions using retrieved codebase context |
| `utils/helpers.py` | `load_prompt` reads prompt files, `format_source_docs` formats retrieval results, `ensure_dirs` creates directories, `get_language_label` maps extensions to Markdown labels |

---

## Requirements

- Python 3.11 or 3.12 (recommended — 3.13+ may have compatibility issues with some packages)
- [Ollama](https://ollama.com) installed and running

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/ps-sonam-giri/CodeSage-AI.git
cd CodeSage-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

- Windows: `.\venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install langchain-ollama langchain-chroma sentence-transformers
```

### 4. Install and start Ollama

Download from [https://ollama.com](https://ollama.com), then pull the required models:

```bash
ollama pull qwen2.5-coder:1.5b
ollama pull nomic-embed-text
```

Ollama starts automatically on install. If it is not running:

```bash
ollama serve
```

### 5. Run the app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## Usage

### Review a code snippet

1. In the sidebar select **Paste code snippet**
2. Enter a filename with the correct extension (e.g. `Main.java`, `sort.cpp`, `app.py`)
3. Paste your code
4. Click **Index & Review**
5. The review appears automatically in the **Review Code** tab

### Review a ZIP project

1. In the sidebar select **Upload ZIP**
2. Upload your project ZIP file
3. Click **Index & Review All Files**
4. A progress bar shows each file being reviewed
5. Results appear as expandable sections, one per file

### Fix code

1. Go to the **Fix Code** tab
2. Paste the buggy code (pre-filled from the last snippet)
3. Optionally describe the issue
4. Click **Fix Code**
5. Get the complete corrected file with a list of every change

### Ask about your code

1. Go to the **Ask About Code** tab
2. Type any question: "What does the merge function do?", "Are there any security issues?", "Explain the architecture"
3. The answer is based on your uploaded code using RAG retrieval

---

## Configuration

Edit `config.py` to change settings:

```python
OLLAMA_MODEL = "qwen2.5-coder:1.5b"   # LLM for review and fix
EMBEDDING_MODEL = "nomic-embed-text"    # Embeddings model
CHROMA_PATH = "chroma_db"              # Where ChromaDB stores data
UPLOAD_FOLDER = "uploads"              # Where ZIPs are extracted
SUPPORTED_EXTENSIONS = [".py", ".java", ".cpp", ...]  # File types to index
```

### Switching models

For faster responses (less accurate):
```python
OLLAMA_MODEL = "qwen2.5-coder:1.5b"   # 986 MB, ~15-25s per review
```

For more accurate reviews (slower):
```python
OLLAMA_MODEL = "llama3.2"              # 2 GB, ~50-70s per review
```

For best code accuracy:
```python
OLLAMA_MODEL = "qwen2.5-coder:7b"     # pull first: ollama pull qwen2.5-coder:7b
```

---

## Supported Languages

| Language | Review | Fix | Static Analysis |
|---|---|---|---|
| Python | Yes | Yes | Full (AST-based) |
| Java | Yes | Yes | Typos + `javac` if installed |
| C++ | Yes | Yes | Typos + `g++` if installed |
| C | Yes | Yes | Typos + `gcc` if installed |
| JavaScript | Yes | Yes | Typos + brace matching |
| TypeScript | Yes | Yes | Typos + brace matching |
| HTML | Yes | Yes | LLM only |
| CSS | Yes | Yes | LLM only |
| Markdown | Yes | — | LLM only |

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| LLM | Ollama (`qwen2.5-coder:1.5b`) |
| Embeddings | Ollama (`nomic-embed-text`) |
| Vector store | ChromaDB |
| LLM framework | LangChain + LCEL |
| Static analysis | Python `ast` module + custom checks |
| Code chunking | LangChain `RecursiveCharacterTextSplitter` |

---

## License

MIT
