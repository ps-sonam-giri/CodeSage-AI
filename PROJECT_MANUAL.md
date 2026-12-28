# CodeSage AI — Complete Project Manual

> ⚠️ **Historical document.** Parts describe the old ChromaDB/Ollama-only
> design. For current architecture, limits and Streamlit Cloud deployment,
> see `README.md`.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Features](#2-features)
3. [System Requirements](#3-system-requirements)
4. [Project Structure](#4-project-structure)
5. [File-by-File Explanation](#5-file-by-file-explanation)
6. [Architecture & How It Works](#6-architecture--how-it-works)
7. [Step-by-Step Setup Guide](#7-step-by-step-setup-guide)
8. [How to Run the Project](#8-how-to-run-the-project)
9. [How to Use the App](#9-how-to-use-the-app)
10. [Configuration Guide](#10-configuration-guide)
11. [Supported Languages](#11-supported-languages)
12. [Troubleshooting](#12-troubleshooting)
13. [Tech Stack](#13-tech-stack)
14. [Evaluation Matrix](#14-evaluation-matrix)

---

## 1. Project Overview

**CodeSage AI** is a fully local, AI-powered code reviewer and fixer. You upload any code — a single snippet or an entire project as a ZIP — and it analyses every line, finds every error, and gives you a complete fixed version.

No internet. No API keys. No data ever leaves your machine.

It uses a local LLM (Ollama) combined with LangChain for prompt engineering, ChromaDB for vector storage, and Streamlit for the web interface.

---

## 2. Features

| Feature | Description |
|---|---|
| Code Review | Finds syntax errors, spelling mistakes, typos, logic errors, runtime errors, infinite loops, wrong operators, missing keywords |
| Code Fix | Returns the complete corrected file with a list of every change made |
| ZIP Project Review | Upload an entire project as a ZIP — each file is reviewed individually with a progress bar |
| Ask About Code | Ask natural language questions about your codebase using RAG (Retrieval-Augmented Generation) |
| Multi-language | Python, Java, C, C++, JavaScript, TypeScript, HTML, CSS, Markdown |
| Auto language detection | Detects the language from code content even if the filename has the wrong extension |
| Static analysis layer | Python: AST-based checks for syntax, division by zero, infinite loops, index errors, typos. Java/JS/C++: typo checks and compiler integration when available |
| 100% local | All processing happens on your machine — no cloud, no API |

---

## 3. System Requirements

| Requirement | Minimum |
|---|---|
| OS | Windows 10/11, macOS, Linux |
| Python | 3.11 or 3.12 recommended (3.13 may have issues) |
| RAM | 8 GB minimum, 16 GB recommended |
| Disk | ~3 GB free (for models) |
| Ollama | Latest version |
| Internet | Only needed for initial setup (model downloads) |

---

## 4. Project Structure

```
CodeSage-AI/
│
├── app.py                        # Main Streamlit application
├── config.py                     # All configuration settings
├── requirements.txt              # Python package dependencies
├── README.md                     # GitHub readme
├── PROJECT_MANUAL.md             # This file — full project manual
├── benchmark.py                  # Quick latency + keyword smoke-test
├── evaluate.py                   # Full 20-metric evaluation runner
├── .gitignore                    # Files excluded from git
│
├── modules/                      # Core backend logic
│   ├── __init__.py
│   ├── loader.py                 # File loading and ZIP extraction
│   ├── splitter.py               # Code chunking
│   ├── embeddings.py             # Vector embeddings via Ollama
│   ├── vectordb.py               # ChromaDB vector store management
│   ├── rag.py                    # LangChain LLM chain
│   ├── reviewer.py               # Review, fix, and Q&A logic
│   └── static_analyzer.py       # Language-specific static analysis
│
├── prompts/                      # LLM prompt templates
│   ├── review_prompt.txt         # Prompt for code review + fix
│   ├── fix_prompt.txt            # Prompt for dedicated code fixing
│   └── qa_prompt.txt             # Prompt for Q&A about code
│
├── tests/                        # Evaluation dataset
│   └── eval_cases.py             # Buggy, correct, RAG, and error-injection cases
│
├── utils/                        # Utility helpers
│   ├── __init__.py
│   └── helpers.py                # load_prompt, format_source_docs, etc.
│
├── chroma_db/                    # ChromaDB data (auto-created, gitignored)
└── uploads/                      # Extracted ZIP files (auto-created, gitignored)
```

---

## 5. File-by-File Explanation

### `app.py`
The entry point. Builds the entire Streamlit web interface.

- **Sidebar**: Two input modes — Upload ZIP or Paste code snippet. Clear Index button.
- **Tab 1 — Review Code**: Shows auto-review after indexing. Supports manual review of any snippet. Shows file-by-file results with a progress bar for ZIP uploads.
- **Tab 2 — Fix Code**: Paste buggy code, optionally describe the issue, get complete fixed code.
- **Tab 3 — Ask About Code**: Chat interface for asking questions about the uploaded codebase using RAG.
- Manages all Streamlit session state (vectorstore, retriever, snippet code, chat history, ZIP review results).

---

### `config.py`
Single place for all configuration. Edit this to change models, paths, or supported file types.

```python
OLLAMA_MODEL = "qwen2.5-coder:1.5b"   # LLM used for review and fix
EMBEDDING_MODEL = "nomic-embed-text"    # Embedding model for ChromaDB
CHROMA_PATH = "chroma_db"              # Where ChromaDB stores its data
UPLOAD_FOLDER = "uploads"              # Where ZIPs are extracted
SUPPORTED_EXTENSIONS = [...]           # File types that get indexed
```

---

### `modules/loader.py`
Handles all file input.

- `extract_zip(zip_file, extract_to)` — Extracts a ZIP archive to a folder, clearing old contents first.
- `load_code_files(directory)` — Walks a directory recursively, reads every supported source file, wraps each as a LangChain `Document` with metadata: `source` (relative path), `language` (file extension), `filename`.
- `load_single_file(content, filename)` — Wraps a pasted code string as a Document.

---

### `modules/splitter.py`
Splits documents into overlapping chunks for embedding.

- Uses `RecursiveCharacterTextSplitter` from LangChain.
- Language-aware: uses specific separators for Python, Java, C/C++, JavaScript, HTML.
- Chunk size: 1000 tokens. Overlap: 150 tokens.
- Falls back to a generic splitter for unsupported languages.

---

### `modules/embeddings.py`
Returns an `OllamaEmbeddings` instance using `nomic-embed-text`. Used by `vectordb.py` to convert code chunks into vector representations.

---

### `modules/vectordb.py`
Manages the ChromaDB vector store.

- Uses a single persistent client (module-level global) that is never closed — this avoids `WinError 32` file lock errors on Windows.
- `build_vectorstore(chunks)` — Deletes the existing `codesage` collection and creates a fresh one with the new chunks. No file deletion, so no file lock issues.
- `get_retriever(vectorstore, k=5)` — Returns a retriever that finds the top-5 most similar chunks for a query.

---

### `modules/rag.py`
Builds the LangChain LCEL (LangChain Expression Language) chain.

- `_get_llm()` — Returns `OllamaLLM` with `temperature=0.0` (deterministic output).
- `build_rag_chain(retriever, prompt_template)` — Builds a chain that retrieves context then sends it with the question to the LLM. Used by the Ask tab.
- `run_chain(chain_bundle, query)` — Executes the chain, returns `{"result": str, "source_documents": list}`.

---

### `modules/reviewer.py`
Orchestrates the full review pipeline.

- `_review(prompt_template, code, filename)` — Core function: runs static analysis → formats results as context → calls LLM → returns result.
- `review_code(retriever, code, filename)` — Loads `review_prompt.txt` and calls `_review`.
- `fix_code(retriever, code, issue, filename)` — Loads `fix_prompt.txt`, prepends issue hint, calls `_review`.
- `review_all_files(retriever, docs)` — Loops through a list of Documents, calls `_review` on each, returns a list of results.
- `ask_about_code(retriever, question)` — Uses `build_rag_chain` to answer questions with retrieved codebase context.

---

### `modules/static_analyzer.py`
Runs real static analysis before the LLM sees the code.

**Python** (full AST-based analysis):
- `ast.parse` for syntax errors
- AST walking for: division by zero (literal and variable), infinite while loops (counter never updated, `while True` with no break), index out of range
- Typo dictionary: `pint→print`, `retrun→return`, `whlie→while`, etc.
- Unused import detection

**Java** (when `javac` is in PATH):
- Compiles to a temp file and returns real compiler errors
- Falls back to: typo checks + semicolon detection

**C/C++** (when `gcc`/`g++` is in PATH):
- Compiles with `-fsyntax-only -Wall` and returns real errors
- Falls back to: brace matching + typo checks

**JavaScript/TypeScript**:
- Brace and parenthesis matching
- Typo checks

**Language auto-detection**: If the filename is ambiguous (e.g. `snippet.py` for Java code), detects the language from content using regex patterns.

---

### `utils/helpers.py`
Utility functions used across the project.

- `load_prompt(filename)` — Reads a `.txt` file from the `prompts/` directory.
- `format_source_docs(docs)` — Formats retrieved Documents into a readable markdown string for display.
- `ensure_dirs(*dirs)` — Creates directories if they don't exist.
- `get_language_label(filename)` — Maps file extension to Markdown code fence language label.

---

### `prompts/review_prompt.txt`
Instructs the LLM to act as a code reviewer AND fixer:
1. State language and purpose
2. List every error with line number, exact broken line, and explanation
3. Provide complete fixed code if errors exist
4. Rate the code (Poor / Fair / Good / Excellent)

---

### `prompts/fix_prompt.txt`
Instructs the LLM to:
1. Find every error
2. Return the complete corrected file
3. List every change made with reasons
4. Provide testing tips

---

### `prompts/qa_prompt.txt`
Instructs the LLM to answer questions using retrieved codebase context. References specific files and functions. Admits when the answer is not in the context rather than guessing.

---

## 6. Architecture & How It Works

### Full data flow

```
User Input (paste code / upload ZIP)
         │
         ▼
    loader.py
    ─ Extract ZIP or wrap snippet as Document(s)
    ─ Metadata: source path, language, filename
         │
         ▼
    splitter.py
    ─ Language-aware chunking (1000 tokens, 150 overlap)
         │
         ▼
    embeddings.py + vectordb.py
    ─ Embed chunks with nomic-embed-text
    ─ Store in ChromaDB (persistent, single client)
         │
         ├─────────────────────────────────┐
         ▼                                 ▼
  [Review / Fix]                    [Ask About Code]
         │                                 │
         ▼                                 ▼
  static_analyzer.py              rag.py build_rag_chain
  ─ Python: AST analysis          ─ Retrieve top-5 chunks
  ─ Java/C++: compiler            ─ Format as context
  ─ JS/TS: text checks            ─ Send to LLM
         │                                 │
         ▼                                 ▼
  reviewer.py _review()           reviewer.py ask_about_code()
  ─ Format static results                  │
    as LLM context                         │
  ─ Call LLM via rag.py                    │
         │                                 │
         └─────────────┬───────────────────┘
                       ▼
              Ollama LLM (qwen2.5-coder:1.5b)
              temperature=0.0
                       │
                       ▼
              Streamlit UI (app.py)
              ─ Display review / fix / answer
```

### Why static analysis + LLM together?

Static analysis is used as a **first pass** — it catches real errors with 100% accuracy (Python `ast.parse` never lies). The results are passed as context to the LLM, giving it a factual grounding before it does its own deeper analysis. This reduces hallucination on correct code.

---

## 7. Step-by-Step Setup Guide

### Step 1 — Install Python

Download Python **3.11 or 3.12** from https://www.python.org/downloads/

During installation on Windows, check **"Add Python to PATH"**.

Verify:
```cmd
python --version
```

---

### Step 2 — Install Ollama

Download from https://ollama.com and install it.

Verify Ollama is running:
```cmd
ollama --version
```

---

### Step 3 — Pull the required models

Open a terminal and run:
```cmd
ollama pull qwen2.5-coder:1.5b
ollama pull nomic-embed-text
```

This downloads ~1.3 GB total. Only needed once.

Verify:
```cmd
ollama list
```
You should see both models listed.

---

### Step 4 — Clone or download the project

```cmd
git clone https://github.com/ps-sonam-giri/CodeSage-AI.git
cd CodeSage-AI
```

Or download the ZIP from GitHub and extract it.

---

### Step 5 — Create a virtual environment

```cmd
python -m venv venv
```

Activate it:
```cmd
.\venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

---

### Step 6 — Install Python dependencies

```cmd
pip install streamlit langchain langchain-community langchain-text-splitters langgraph chromadb sentence-transformers ollama pypdf tiktoken python-dotenv watchdog langchain-ollama langchain-chroma
```

---

### Step 7 — Verify the setup

```cmd
python -m py_compile app.py modules/reviewer.py modules/rag.py config.py
```

If no output appears, all files are syntax-clean.

---

## 8. How to Run the Project

### Every time you want to use the app:

**Step 1 — Make sure Ollama is running**

Ollama usually starts automatically. To check:
```cmd
ollama list
```

If it is not running:
```cmd
ollama serve
```

You will see: `Error: listen tcp 127.0.0.1:11434: bind: Only one usage...` if it is already running — that is fine, it means Ollama is up.

**Step 2 — Activate the virtual environment**

```cmd
cd C:\Users\YourName\Desktop\CodeSage-AI
.\venv\Scripts\activate
```

**Step 3 — Start the app**

```cmd
streamlit run app.py
```

Or to avoid the file-watcher spam in the terminal:
```cmd
streamlit run app.py --server.fileWatcherType none
```

**Step 4 — Open in browser**

Go to: http://localhost:8501

If port 8501 is busy use:
```cmd
streamlit run app.py --server.port 8502
```

---

## 9. How to Use the App

### Reviewing a code snippet

1. In the sidebar, select **Paste code snippet**
2. Enter the correct filename with extension in the **Filename** box:
   - Python: `main.py`
   - Java: `Main.java`
   - C++: `sort.cpp`
   - JavaScript: `app.js`
3. Paste your code in the text area
4. Click **Index & Review**
5. The review appears automatically in the **Review Code** tab

---

### Reviewing a ZIP project

1. In the sidebar, select **Upload ZIP**
2. Click **Browse files** and select your project ZIP
3. Click **Index & Review All Files**
4. Wait for the progress bar — each file is reviewed one by one
5. Results appear as expandable sections labelled with the filename
6. Click any file to expand and read its review

---

### Fixing buggy code

1. Go to the **Fix Code** tab
2. The code from the last indexed snippet is pre-filled
3. Optionally type a description of the issue in the right panel
4. Click **Fix Code**
5. Get the complete corrected file with all changes listed

---

### Asking questions about your code

1. Go to the **Ask About Code** tab
2. Type any question in the chat box:
   - "What does the merge function do?"
   - "Are there any security vulnerabilities?"
   - "Explain the sorting algorithm used"
   - "What files depend on the loader module?"
3. Press Enter
4. The answer uses your actual code as context

---

### Clearing and starting fresh

Click **Clear Index** in the sidebar to wipe the current project from memory and start with a new one.

---

## 10. Configuration Guide

All settings are in `config.py`. Edit this file to customise the behaviour.

### Change the LLM model

```python
# Fastest (default) — code-specialized, 986 MB
OLLAMA_MODEL = "qwen2.5-coder:1.5b"

# More accurate — general purpose, 2 GB
OLLAMA_MODEL = "llama3.2"

# Best for code — requires more RAM, 4.7 GB
# First run: ollama pull qwen2.5-coder:7b
OLLAMA_MODEL = "qwen2.5-coder:7b"
```

### Change the embedding model

```python
# Default — fast and accurate
EMBEDDING_MODEL = "nomic-embed-text"

# Alternative
EMBEDDING_MODEL = "mxbai-embed-large"
```

### Add more supported file types

```python
SUPPORTED_EXTENSIONS = [
    ".py", ".java", ".cpp", ".c",
    ".js", ".ts", ".html", ".css", ".md",
    ".go",     # add Go
    ".rs",     # add Rust
    ".rb",     # add Ruby
    ".php",    # add PHP
]
```

---

## 11. Supported Languages

| Language | Extension | Review | Fix | Static Analysis |
|---|---|---|---|---|
| Python | `.py` | Yes | Yes | Full (AST-based: syntax, division by zero, infinite loops, index errors, typos) |
| Java | `.java` | Yes | Yes | Full with `javac` installed; typos + semicolons otherwise |
| C++ | `.cpp` | Yes | Yes | Full with `g++` installed; brace matching + typos otherwise |
| C | `.c` | Yes | Yes | Full with `gcc` installed; brace matching + typos otherwise |
| JavaScript | `.js` | Yes | Yes | Brace/paren matching + typos |
| TypeScript | `.ts` | Yes | Yes | Brace/paren matching + typos |
| HTML | `.html` | Yes | Yes | LLM only |
| CSS | `.css` | Yes | Yes | LLM only |
| Markdown | `.md` | Yes | — | LLM only |

### To get full static analysis for Java/C/C++

Install the compilers and add them to your PATH:

- **Java**: Install JDK from https://adoptium.net — `javac` will be available
- **C/C++**: Install MinGW-w64 (Windows) from https://winlibs.com — `gcc` and `g++` will be available

CodeSage will automatically detect and use them.

---

## 12. Troubleshooting

### App shows "Welcome to Streamlit" page
You ran `streamlit run` without specifying `app.py`. Run:
```cmd
streamlit run app.py
```

### "Connection refused" or "WinError 10061"
Ollama stopped running. Restart it:
```cmd
ollama serve
```

### "peer closed connection without sending complete message body"
The code file is too large for the model's context window. Try:
1. Reviewing one function at a time instead of the whole file
2. Switch to a larger model: `OLLAMA_MODEL = "qwen2.5-coder:7b"` in `config.py`

### "No module named X"
The virtual environment is not activated, or a package is missing.
```cmd
.\venv\Scripts\activate
pip install langchain-ollama langchain-chroma
```

### "Error during indexing: WinError 32"
A previous ChromaDB session left locked files. Restart the app completely:
```cmd
# Kill all Python processes
taskkill /F /IM python.exe
# Then restart
streamlit run app.py
```

### Review is very slow (50-70 seconds per file)
You are running on CPU. Options:
1. Use a smaller model: `OLLAMA_MODEL = "qwen2.5-coder:1.5b"` (already the default)
2. Review one file at a time instead of full ZIP
3. If you have an NVIDIA GPU, install the CUDA version of Ollama for 10x speedup

### Static analysis says "No errors" but LLM finds errors
This is expected behaviour. The static analyzer only catches what it can verify with certainty (Python syntax via AST, compiler output). The LLM catches everything else. Both results are shown — trust the LLM's analysis for non-Python languages.

---

## 13. Tech Stack

| Component | Technology | Version |
|---|---|---|
| Web UI | Streamlit | 1.59+ |
| LLM | Ollama + qwen2.5-coder:1.5b | Latest |
| Embeddings | Ollama + nomic-embed-text | Latest |
| Vector store | ChromaDB | 1.5+ |
| LLM framework | LangChain + LCEL | 1.3+ |
| Static analysis | Python `ast` module | Built-in |
| Code chunking | LangChain RecursiveCharacterTextSplitter | Latest |
| RAG | LangChain RetrievalQA / LCEL chain | Latest |
| Language | Python | 3.11 / 3.12 |

---

---

## 14. Evaluation Matrix

CodeSage AI uses two standard RAG evaluation metrics for the **Ask About Code** tab. Both are sourced from the industry-standard RAG evaluation framework (Ragas / DeepEval / TruLens).

---

### 14.1 Faithfulness (Groundedness)

**What it measures:** Every factual claim in the answer must be traceable back to the retrieved context (source documents). An answer that introduces information not present in the retrieved chunks is considered unfaithful — i.e. the model hallucinated.

**Standard libraries:** Ragas, DeepEval, TruLens, LangSmith

**Why chosen for this project:** CodeSage AI retrieves top-5 code chunks from ChromaDB and passes them as context to the LLM. If the LLM's answer references functions, variables, or behaviour that do not exist in those chunks, it is giving the user wrong information about their own codebase. Faithfulness directly catches this failure mode.

| Property | Value |
|---|---|
| Score range | 0.0 – 1.0 (1.0 = fully grounded) |
| Pass threshold | ≥ 0.50 |
| Implementation | `compute_faithfulness()` in `evaluate.py` |
| How it works | Tokenises answer and all retrieved chunks; score = (answer tokens found in context) ÷ (total answer tokens) |

---

### 14.2 Answer Relevancy

**What it measures:** Whether the answer directly addresses the user's question. An answer can be factually grounded but still off-topic — this metric catches that.

**Standard libraries:** Ragas, DeepEval, TruLens

**Why chosen for this project:** The Ask About Code tab is a Q&A interface. A user asking "What does the calculate_tax function do?" should not receive an answer about a different function. Answer Relevancy ensures the model stays on-topic for every query.

| Property | Value |
|---|---|
| Score range | 0.0 – 1.0 (1.0 = perfectly on-topic) |
| Pass threshold | ≥ 0.40 |
| Implementation | `compute_answer_relevancy()` in `evaluate.py` |
| How it works | Extracts key tokens from the question; score = (question tokens found in answer) ÷ (total question tokens) |

---

### 14.3 How to Run

```cmd
# Activate venv first
.\venv\Scripts\activate

# Run both metrics on all RAG test cases (Ollama must be running)
python evaluate.py

# Save results as JSON
python evaluate.py --output eval_report.json

# Save results as plain text
python evaluate.py --output eval_report.txt
```

**Files involved:**

| File | Purpose |
|---|---|
| `evaluate.py` | Metric implementations + runner |
| `tests/eval_cases.py` | RAG test cases (`RAG_CASES` — 5 cases, 3 answerable + 2 unanswerable) |

**Example output:**

```
  Metric                           Avg Score    Threshold    Status
  ────────────────────────────────────────────────────────────────
  Faithfulness (Groundedness)         72.4%       ≥ 50%      PASS
  Answer Relevancy                    65.1%       ≥ 40%      PASS
  ────────────────────────────────────────────────────────────────
  Metrics passed: 2/2
```

---

*CodeSage AI — Built by Sonam Giri*
# Activate the venv first — every time
.\venv\Scripts\activate

# Quick check — no Ollama needed, completes in ~12 seconds
python evaluate.py --skip-llm

# Full 20-metric run — Ollama must be running (it already is)
python evaluate.py

# Full run, save report
python evaluate.py --output eval_report.json

