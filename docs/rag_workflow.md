# RAG Workflow — Ingestion & Retrieval Phases

CodeSage AI uses a **Retrieval-Augmented Generation (RAG)** pipeline across all
three core operations. The pipeline has two distinct phases:

1. **Ingestion Phase** — runs once when the user uploads/pastes code and clicks *Index*
2. **Retrieval Phase** — runs for every operation: Code Review, Fix Code, and Ask About Code

> **Important distinction:** Code Review and Fix Code use **static analysis output**
> as their context (deterministic, 100% accurate). Ask About Code uses
> **ChromaDB vector retrieval** as its context. Both feed into the same LLM chain.

---

## Phase 1 — Ingestion

The goal of ingestion is to take raw source files and store them as
searchable vector embeddings in ChromaDB.

```
 User Input
 (ZIP upload  OR  paste snippet)
         │
         ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/loader.py                                            │
 │                                                               │
 │  ZIP path  ──► extract_zip()        Unzips to uploads/        │
 │  Directory ──► load_code_files()    Walks all file extensions │
 │  Snippet   ──► load_single_file()   Wraps text as Document   │
 │                                                               │
 │  Output: list[Document]                                       │
 │  Each Document:                                               │
 │    .page_content  =  raw file text                            │
 │    .metadata      =  { source, language, filename }           │
 └───────────────────────────┬───────────────────────────────────┘
                             │  list[Document]
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/splitter.py                                          │
 │                                                               │
 │  split_documents()                                            │
 │                                                               │
 │  Language-aware splitting via RecursiveCharacterTextSplitter: │
 │    .py   → PYTHON separators                                  │
 │    .java → JAVA   separators                                  │
 │    .cpp  → CPP    separators                                  │
 │    .c    → C      separators                                  │
 │    .js   → JS     separators                                  │
 │    .ts   → JS     separators                                  │
 │    .html → HTML   separators                                  │
 │    other → generic recursive splitter                         │
 │                                                               │
 │  chunk_size    = 1000 tokens                                  │
 │  chunk_overlap = 150  tokens  (preserves cross-chunk context) │
 │                                                               │
 │  Output: list[Document]  (smaller page_content per chunk)     │
 └───────────────────────────┬───────────────────────────────────┘
                             │  list[Document]  (chunks)
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/embeddings.py                                        │
 │                                                               │
 │  get_embeddings()                                             │
 │  → OllamaEmbeddings(model="nomic-embed-text")                 │
 │                                                               │
 │  Converts each chunk's text into a dense float vector.        │
 │  Vector dimensions: 768                                       │
 │  Runs fully locally via Ollama — no external API              │
 └───────────────────────────┬───────────────────────────────────┘
                             │  embedding function
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/vectordb.py                                          │
 │                                                               │
 │  build_vectorstore(chunks)                                    │
 │                                                               │
 │  1. _get_persistent_client()                                  │
 │     → chromadb.PersistentClient(path="chroma_db/")            │
 │       Single module-level client (never closed — avoids       │
 │       WinError 32 file-lock on Windows)                       │
 │                                                               │
 │  2. delete_collection("codesage")                             │
 │     Wipes stale data from the previous session                │
 │                                                               │
 │  3. Chroma(client, collection="codesage", embedding=...)      │
 │     Creates a fresh collection                                │
 │                                                               │
 │  4. vectorstore.add_documents(chunks)                         │
 │     Embeds every chunk and writes to ChromaDB:                │
 │       • id         → auto UUID                                │
 │       • embedding  → 768-float vector                         │
 │       • document   → raw chunk text                           │
 │       • metadata   → source, language, filename               │
 │                                                               │
 │  Output: Chroma vectorstore object                            │
 └───────────────────────────┬───────────────────────────────────┘
                             │  Chroma vectorstore
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/vectordb.py                                          │
 │                                                               │
 │  get_retriever(vectorstore, k=5)                              │
 │  → vectorstore.as_retriever(search_kwargs={"k": 5})           │
 │                                                               │
 │  Output: LangChain Retriever                                  │
 │  Stored in: st.session_state.retriever  (Streamlit app state) │
 └───────────────────────────────────────────────────────────────┘
```

---

## Phase 2 — Retrieval

The retrieval phase has **three separate paths**, one for each operation.
All three share the same ingestion output (the retriever) but use
different context sources and prompt templates.

---

### 2A — Code Review

Triggered when the user pastes code and clicks **Index & Review** (auto) or
**Run Review** (manual) in the Review Code tab.

```
 User submits code snippet + filename
         │
         ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/reviewer.py                                          │
 │                                                               │
 │  review_code(retriever, code, filename)                       │
 │  → calls _review(review_prompt.txt, code, filename)           │
 └───────────────────────────┬───────────────────────────────────┘
                             │  code string + filename
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/static_analyzer.py                                   │
 │                                                               │
 │  analyze(code, filename)                                      │
 │                                                               │
 │  Language dispatch:                                           │
 │  .py  → _analyze_python()                                     │
 │         • ast.parse()  ─ syntax errors                        │
 │         • AST walker   ─ ZeroDivisionError                    │
 │         • AST walker   ─ Infinite loops (while / while True)  │
 │         • AST walker   ─ IndexError (range vs list length)    │
 │         • regex        ─ common typos (pint→print, etc.)      │
 │         • ast walk     ─ unused imports                       │
 │                                                               │
 │  .java → _analyze_java()                                      │
 │         • javac compile (if available in PATH)                │
 │         • fallback: semicolon checks + Java typos             │
 │                                                               │
 │  .cpp/.c → _analyze_c()                                       │
 │         • g++/gcc -fsyntax-only -Wall (if available)          │
 │         • fallback: brace matching + C++ typos                │
 │                                                               │
 │  .js/.ts → _analyze_js()                                      │
 │         • brace/paren balance + JS typos                      │
 │                                                               │
 │  Output: static dict                                          │
 │  {                                                            │
 │    language   : "Python",                                     │
 │    errors     : [ {line, message, type} ... ],                │
 │    warnings   : [ {line, message} ... ],                      │
 │    has_errors : bool,                                         │
 │    summary    : "❌ 2 error(s) found..."                       │
 │  }                                                            │
 └───────────────────────────┬───────────────────────────────────┘
                             │  static dict
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/static_analyzer.py                                   │
 │                                                               │
 │  format_static_results(static, code_lines)                    │
 │                                                               │
 │  Formats errors + warnings as a plain-text block:             │
 │  "=== VERIFIED STATIC ANALYSIS RESULTS (Python) ==="          │
 │  "VERIFIED ERRORS:                                            │
 │    1. [ZeroDivisionError] Line 4: ..."                        │
 │  "=== END STATIC ANALYSIS ==="                                │
 │                                                               │
 │  This is injected as {context} in the LLM prompt.             │
 │  The LLM is told these are 100% real errors — do not add to   │
 │  or alter this list.                                          │
 │                                                               │
 │  Output: static_context string                                │
 └───────────────────────────┬───────────────────────────────────┘
                             │  static_context string (= {context})
                             │  code string            (= {question})
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  prompts/review_prompt.txt                                    │
 │                                                               │
 │  PromptTemplate variables:                                    │
 │    {context}  ← static analysis results (verified errors)     │
 │    {question} ← the raw code submitted by the user            │
 │                                                               │
 │  LLM is instructed to:                                        │
 │    1. State language + purpose (1-2 sentences)                │
 │    2. List EVERY error (syntax, logic, runtime, typos, loops) │
 │    3. Provide COMPLETE fixed code if errors exist             │
 │    4. If no errors → "✅ The code is correct."                 │
 │    5. Rate the code (Poor / Fair / Good / Excellent)          │
 └───────────────────────────┬───────────────────────────────────┘
                             │  filled prompt
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  OllamaLLM  (via LCEL chain in reviewer.py)                   │
 │                                                               │
 │  model       = qwen2.5-coder:1.5b  (config.py)               │
 │  temperature = 0.0   (deterministic output)                   │
 │  num_predict = 512   (caps response length)                   │
 │  num_ctx     = 2048  (context window)                         │
 │                                                               │
 │  Output: review result string                                 │
 └───────────────────────────┬───────────────────────────────────┘
                             │  {result, source_documents:[], static_analysis}
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  app.py  (Tab 1 — Review Code)                                │
 │                                                               │
 │  Renders markdown:                                            │
 │    ## Language & Purpose                                      │
 │    ## Errors Found                                            │
 │    ## Fixed Code          (only if errors exist)              │
 │    ## Changes Made        (only if errors exist)              │
 │    ## Rating                                                  │
 └───────────────────────────────────────────────────────────────┘
```

---

### 2B — Fix Code

Triggered when the user pastes code and clicks **Fix Code** in the Fix Code tab.
Optionally the user describes the issue — this is prepended to the code as a hint.

```
 User submits code + optional issue description
         │
         ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/reviewer.py                                          │
 │                                                               │
 │  fix_code(retriever, code, issue_description, filename)       │
 │                                                               │
 │  If issue_description provided:                               │
 │    hint = "Known issue: <description>\n\n"                    │
 │    question = hint + code   ← passed to _review()             │
 │  Else:                                                        │
 │    question = code                                            │
 │                                                               │
 │  → calls _review(fix_prompt.txt, code, filename, hint)        │
 └───────────────────────────┬───────────────────────────────────┘
                             │  code + optional hint
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/static_analyzer.py                                   │
 │                                                               │
 │  Same static analysis path as Code Review (2A above).         │
 │  Output: static_context string                                │
 │                                                               │
 │  Static results are passed as {context} to give the LLM       │
 │  a factual grounding before it generates the fix.             │
 └───────────────────────────┬───────────────────────────────────┘
                             │  static_context (= {context})
                             │  hint + code    (= {question})
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  prompts/fix_prompt.txt                                       │
 │                                                               │
 │  PromptTemplate variables:                                    │
 │    {context}  ← static analysis results                       │
 │    {question} ← "Known issue: ..." + raw code                 │
 │                                                               │
 │  LLM is instructed to:                                        │
 │    1. List EVERY error with line number + description          │
 │    2. Return the COMPLETE corrected file                       │
 │    3. Bullet-list every change made with reason                │
 │    4. Provide testing tips and expected output                 │
 └───────────────────────────┬───────────────────────────────────┘
                             │  filled prompt
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  OllamaLLM  (via LCEL chain in reviewer.py)                   │
 │                                                               │
 │  Same LLM config as Code Review.                              │
 │  Output: fix result string                                     │
 └───────────────────────────┬───────────────────────────────────┘
                             │  {result, source_documents:[], static_analysis}
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  app.py  (Tab 2 — Fix Code)                                   │
 │                                                               │
 │  Renders markdown:                                            │
 │    ## Errors Found                                            │
 │    ## Fixed Code                                              │
 │    ## Changes Made                                            │
 │    ## Testing                                                 │
 └───────────────────────────────────────────────────────────────┘
```

---

### 2C — Ask About Code

Triggered when the user types a question in the **Ask About Code** tab chat input.
This is the only operation that uses ChromaDB vector retrieval as its context.

```
 User types a question in the chat input
         │
         ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/reviewer.py                                          │
 │                                                               │
 │  ask_about_code(retriever, question)                          │
 │                                                               │
 │  1. load_prompt("qa_prompt.txt")                              │
 │  2. build_rag_chain(retriever, prompt_template)               │
 │     → returns chain_bundle { chain, retriever }               │
 │  3. run_chain(chain_bundle, question)                         │
 └───────────────────────────┬───────────────────────────────────┘
                             │  question string
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/rag.py                                               │
 │                                                               │
 │  run_chain() — Step A: Vector Retrieval                       │
 │                                                               │
 │  retriever.invoke(question)                                   │
 │                                                               │
 │  • question → embedded by nomic-embed-text → 768-float vector │
 │  • cosine similarity search against all chunk vectors         │
 │    stored in the "codesage" ChromaDB collection               │
 │  • returns top-5 most similar Document chunks                 │
 │                                                               │
 │  Output: source_docs  list[Document]  (k=5)                   │
 └───────────────────────────┬───────────────────────────────────┘
                             │  top-5 source Document chunks
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  modules/rag.py                                               │
 │                                                               │
 │  run_chain() — Step B: Format Context                         │
 │                                                               │
 │  _format_docs(source_docs)                                    │
 │  Joins chunk texts: "\n\n---\n\n".join(chunk.page_content)    │
 │                                                               │
 │  Output: context string  (all 5 chunks as plain text)         │
 └───────────────────────────┬───────────────────────────────────┘
                             │  context string (= {context})
                             │  question       (= {question})
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  prompts/qa_prompt.txt                                        │
 │                                                               │
 │  PromptTemplate variables:                                    │
 │    {context}  ← top-5 retrieved code chunks from ChromaDB     │
 │    {question} ← the user's natural language question          │
 │                                                               │
 │  LLM is instructed to:                                        │
 │    • Answer using ONLY the retrieved context                  │
 │    • Reference specific files and functions by name           │
 │    • If answer is not in context → admit it, do NOT guess     │
 └───────────────────────────┬───────────────────────────────────┘
                             │  filled prompt
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  OllamaLLM  (via LCEL chain in rag.py)                        │
 │                                                               │
 │  model       = qwen2.5-coder:1.5b                             │
 │  temperature = 0.0                                            │
 │  num_predict = 512                                            │
 │  num_ctx     = 2048                                           │
 │                                                               │
 │  Output: answer string                                        │
 └───────────────────────────┬───────────────────────────────────┘
                             │  { result, source_documents }
                             ▼
 ┌───────────────────────────────────────────────────────────────┐
 │  app.py  (Tab 3 — Ask About Code)                             │
 │                                                               │
 │  Renders answer in chat UI                                    │
 │  Expandable "Source references" section shows which files     │
 │  were retrieved (via format_source_docs() in helpers.py)      │
 └───────────────────────────────────────────────────────────────┘
```

---

## Side-by-Side Comparison of All Three Retrieval Paths

| | Code Review (2A) | Fix Code (2B) | Ask About Code (2C) |
|---|---|---|---|
| **Entry function** | `review_code()` | `fix_code()` | `ask_about_code()` |
| **Context source** | Static analysis output | Static analysis output | ChromaDB vector retrieval |
| **Context content** | Verified errors/warnings from AST / compiler | Same as review + optional issue hint | Top-5 semantically similar code chunks |
| **Prompt file** | `review_prompt.txt` | `fix_prompt.txt` | `qa_prompt.txt` |
| **`{context}` contains** | `format_static_results()` string | `format_static_results()` string | `_format_docs(top-5 chunks)` string |
| **`{question}` contains** | Raw code | `"Known issue: ..." + raw code` | User's natural language question |
| **LLM output** | Language, errors, fixed code, rating | Fixed code, changes made, testing tips | Answer grounded in codebase |
| **source_documents** | `[]` (none — static, not vector) | `[]` (none — static, not vector) | Top-5 retrieved Documents |
| **ChromaDB used?** | No | No | Yes |

---

## Complete End-to-End Map

```
  ┌─────────────────────────────────────────────────────────────┐
  │                    INGESTION  (once per Index click)        │
  │  loader → splitter → embeddings → vectordb → retriever      │
  │                                      ↑                      │
  │                                 chroma_db/ (persisted)       │
  └────────────────────────┬────────────────────────────────────┘
                           │  st.session_state.retriever
           ┌───────────────┼───────────────────┐
           ▼               ▼                   ▼
  ┌─────────────┐  ┌─────────────┐   ┌──────────────────┐
  │  REVIEW     │  │  FIX CODE   │   │  ASK ABOUT CODE  │
  │  (2A)       │  │  (2B)       │   │  (2C)            │
  │             │  │             │   │                  │
  │ static      │  │ static      │   │ retriever        │
  │ analyzer    │  │ analyzer    │   │ .invoke(question)│
  │    ↓        │  │    ↓        │   │      ↓           │
  │ review_     │  │ fix_        │   │ top-5 chunks     │
  │ prompt.txt  │  │ prompt.txt  │   │ qa_prompt.txt    │
  │    ↓        │  │    ↓        │   │      ↓           │
  │ OllamaLLM   │  │ OllamaLLM   │   │ OllamaLLM        │
  │    ↓        │  │    ↓        │   │      ↓           │
  │ Tab 1 UI    │  │ Tab 2 UI    │   │ Tab 3 Chat UI    │
  └─────────────┘  └─────────────┘   └──────────────────┘
```

---

## Module Responsibility Summary

| Module | Phase | Role |
|---|---|---|
| `modules/loader.py` | Ingestion | Load files / ZIP into LangChain Documents |
| `modules/splitter.py` | Ingestion | Language-aware chunking (1000t / 150 overlap) |
| `modules/embeddings.py` | Ingestion + 2C | `nomic-embed-text` embedding function |
| `modules/vectordb.py` | Ingestion + 2C | Manage ChromaDB; build vectorstore; expose retriever |
| `modules/static_analyzer.py` | 2A + 2B | AST / compiler analysis → verified context string |
| `modules/reviewer.py` | 2A + 2B + 2C | Orchestrate all three retrieval operations |
| `modules/rag.py` | 2C | Build LLM chain; vector retrieval; generate answer |
| `prompts/review_prompt.txt` | 2A | Review + fix instructions for the LLM |
| `prompts/fix_prompt.txt` | 2B | Fix-focused instructions for the LLM |
| `prompts/qa_prompt.txt` | 2C | Q&A instructions grounded in retrieved context |
| `app.py` | Both phases | Trigger ingestion on Index; trigger retrieval on user action |

---

*CodeSage AI — RAG Workflow Document*
