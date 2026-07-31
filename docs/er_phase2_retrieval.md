# ER Diagram — Phase 2: Retrieval

This diagram shows the entities (data structures) and their relationships
across all three retrieval operations: Code Review, Fix Code, and Ask About Code.

---

## 2A — Code Review Retrieval

```
┌─────────────────────────────────────────────────────────────────────────┐
│                  PHASE 2A — CODE REVIEW RETRIEVAL                       │
└─────────────────────────────────────────────────────────────────────────┘


 ┌──────────────────┐      SUBMITS     ┌───────────────────────────────┐
 │   REVIEW_INPUT   │ ──────────────── │       CODE_SNIPPET            │
 ├──────────────────┤ 1            1   ├───────────────────────────────┤
 │ PK: input_id     │                  │ PK: snippet_id                │
 │ code_text        │                  │ FK: input_id                  │
 │ filename         │                  │ raw_code (full text)          │
 └──────────────────┘                  │ filename                      │
                                       └───────────────┬───────────────┘
                                                       │
                         ┌─────────────────────────────┘
                         │
              ANALYZED BY│ 1
                         ▼
              ┌───────────────────────────────┐
              │       STATIC_ANALYSIS         │
              ├───────────────────────────────┤
              │ PK: analysis_id               │
              │ FK: snippet_id                │
              │ language  (Python/Java/C...)  │
              │ has_errors  (bool)            │
              │ errors[]                      │
              │   ├─ line    (int)            │
              │   ├─ message (str)            │
              │   └─ type    (SyntaxError...) │
              │ warnings[]                    │
              │   ├─ line    (int)            │
              │   └─ message (str)            │
              │ summary   (str)               │
              └───────────────┬───────────────┘
                              │
                              │ FORMATTED INTO
                              │ 1
                              ▼
              ┌───────────────────────────────┐
              │      STATIC_CONTEXT           │
              ├───────────────────────────────┤
              │ PK: context_id                │
              │ FK: analysis_id               │
              │ formatted_text                │
              │ (= {context} in prompt)       │
              └───────────────┬───────────────┘
                              │
              ┌───────────────┘
              │                    LOADED FROM
              │              ┌─────────────────────────────┐
              │              │     REVIEW_PROMPT           │
              │              ├─────────────────────────────┤
              │              │ PK: prompt_id               │
              │              │ template_text               │
              │              │ input_vars: [context,       │
              │              │             question]       │
              │              │ file: review_prompt.txt     │
              │              └──────────────┬──────────────┘
              │                             │
              └──────────────┬──────────────┘
                             │ COMBINED INTO
                             │ 1
                             ▼
              ┌───────────────────────────────┐
              │       FILLED_PROMPT           │
              ├───────────────────────────────┤
              │ PK: fprompt_id                │
              │ {context} = static_context    │
              │ {question} = raw_code         │
              └───────────────┬───────────────┘
                              │
                              │ SENT TO
                              │ 1
                              ▼
              ┌───────────────────────────────┐
              │          LLM                  │
              ├───────────────────────────────┤
              │ PK: llm_id                    │
              │ model = qwen2.5-coder:1.5b    │
              │ temperature = 0.0             │
              │ num_predict = 512             │
              │ num_ctx = 2048                │
              └───────────────┬───────────────┘
                              │
                              │ PRODUCES
                              │ 1
                              ▼
              ┌───────────────────────────────┐
              │       REVIEW_RESULT           │
              ├───────────────────────────────┤
              │ PK: result_id                 │
              │ FK: fprompt_id                │
              │ result_text                   │
              │ source_documents = []         │
              │ static_analysis (dict)        │
              └───────────────────────────────┘
```

---

## 2B — Fix Code Retrieval

```
┌─────────────────────────────────────────────────────────────────────────┐
│                   PHASE 2B — FIX CODE RETRIEVAL                         │
└─────────────────────────────────────────────────────────────────────────┘


 ┌──────────────────┐              ┌───────────────────────────────┐
 │    FIX_INPUT     │ ──────────── │       CODE_SNIPPET            │
 ├──────────────────┤ 1        1   ├───────────────────────────────┤
 │ PK: input_id     │              │ PK: snippet_id                │
 │ code_text        │              │ FK: input_id                  │
 │ issue_hint (opt) │              │ raw_code                      │
 │ filename         │              │ filename                      │
 └──────────────────┘              └───────────────┬───────────────┘
                                                   │
                                    SAME STATIC     │
                                    ANALYSIS PATH   │
                                    as 2A ──────────┘
                                                   │
              ┌────────────────────────────────────┘
              │
              │              LOADED FROM
              │    ┌─────────────────────────────┐
              │    │      FIX_PROMPT             │
              │    ├─────────────────────────────┤
              │    │ PK: prompt_id               │
              │    │ template_text               │
              │    │ input_vars: [context,       │
              │    │             question]       │
              │    │ file: fix_prompt.txt        │
              │    └──────────────┬──────────────┘
              │                   │
              └──────┬────────────┘
                     │ COMBINED INTO
                     ▼
              ┌───────────────────────────────┐
              │       FILLED_PROMPT           │
              ├───────────────────────────────┤
              │ PK: fprompt_id                │
              │ {context} = static_context    │
              │ {question} = issue_hint       │
              │             + raw_code        │
              └───────────────┬───────────────┘
                              │ SENT TO LLM
                              ▼
              ┌───────────────────────────────┐
              │          LLM                  │  (same as 2A)
              └───────────────┬───────────────┘
                              │ PRODUCES
                              ▼
              ┌───────────────────────────────┐
              │        FIX_RESULT             │
              ├───────────────────────────────┤
              │ PK: result_id                 │
              │ FK: fprompt_id                │
              │ result_text                   │
              │   ├─ ## Errors Found          │
              │   ├─ ## Fixed Code            │
              │   ├─ ## Changes Made          │
              │   └─ ## Testing               │
              │ source_documents = []         │
              └───────────────────────────────┘
```

---

## 2C — Ask About Code Retrieval

```
┌─────────────────────────────────────────────────────────────────────────┐
│                 PHASE 2C — ASK ABOUT CODE RETRIEVAL                     │
│          (only operation that uses ChromaDB vector search)              │
└─────────────────────────────────────────────────────────────────────────┘


 ┌────────────────┐     SUBMITS     ┌──────────────────────────────────┐
 │  USER_QUESTION │ ─────────────── │          QUERY                   │
 ├────────────────┤ 1           1   ├──────────────────────────────────┤
 │ PK: q_id       │                 │ PK: query_id                     │
 │ question_text  │                 │ FK: q_id                         │
 └────────────────┘                 │ question_text                    │
                                    └─────────────────┬────────────────┘
                                                      │
                                                      │ EMBEDDED BY
                                                      │ 1
                                                      ▼
                                    ┌──────────────────────────────────┐
                                    │        QUERY_EMBEDDING           │
                                    ├──────────────────────────────────┤
                                    │ PK: qemb_id                      │
                                    │ FK: query_id                     │
                                    │ model = nomic-embed-text         │
                                    │ vector [768 floats]              │
                                    └─────────────────┬────────────────┘
                                                      │
                                                      │ SEARCHED AGAINST
                                                      │ N (cosine/L2)
                                                      ▼
                                    ┌──────────────────────────────────┐
                                    │      CHROMA_COLLECTION           │
                                    ├──────────────────────────────────┤
                                    │ (from Phase 1 ingestion)         │
                                    │ name = "codesage"                │
                                    │ contains N chunk embeddings      │
                                    └─────────────────┬────────────────┘
                                                      │
                                                      │ RETURNS
                                                      │ top 5
                                                      ▼
                                    ┌──────────────────────────────────┐
                                    │       SOURCE_DOCUMENT            │
                                    ├──────────────────────────────────┤
                                    │ PK: src_id                       │
                                    │ FK: query_id                     │
                                    │ page_content  (chunk text)       │
                                    │ metadata.source  (file path)     │
                                    │ metadata.language                │
                                    │ metadata.filename                │
                                    │ similarity_rank (1–5)            │
                                    └─────────────────┬────────────────┘
                                                      │
                                                      │ JOINED AS
                                                      │ 5 to 1
                                                      ▼
                                    ┌──────────────────────────────────┐
                                    │         RAG_CONTEXT              │
                                    ├──────────────────────────────────┤
                                    │ PK: ctx_id                       │
                                    │ FK: query_id                     │
                                    │ combined_text                    │
                                    │ (chunks joined by "---")         │
                                    │ (= {context} in prompt)          │
                                    └─────────────────┬────────────────┘
                                                      │
                              LOADED FROM             │
                   ┌──────────────────────────┐       │
                   │       QA_PROMPT          │       │
                   ├──────────────────────────┤       │
                   │ PK: prompt_id            │       │
                   │ template_text            │       │
                   │ input_vars: [context,    │       │
                   │             question]    │       │
                   │ file: qa_prompt.txt      │       │
                   └──────────┬───────────────┘       │
                              │                       │
                              └──────────┬────────────┘
                                         │ COMBINED INTO
                                         ▼
                              ┌──────────────────────────────────┐
                              │          FILLED_PROMPT           │
                              ├──────────────────────────────────┤
                              │ PK: fprompt_id                   │
                              │ {context}  = rag_context         │
                              │ {question} = user question text  │
                              └──────────────┬───────────────────┘
                                             │ SENT TO
                                             ▼
                              ┌──────────────────────────────────┐
                              │             LLM                  │
                              ├──────────────────────────────────┤
                              │ model = qwen2.5-coder:1.5b       │
                              │ temperature = 0.0                │
                              │ num_predict = 512                │
                              │ num_ctx = 2048                   │
                              └──────────────┬───────────────────┘
                                             │ PRODUCES
                                             ▼
                              ┌──────────────────────────────────┐
                              │           ASK_RESULT             │
                              ├──────────────────────────────────┤
                              │ PK: result_id                    │
                              │ FK: fprompt_id                   │
                              │ result_text  (answer)            │
                              │ source_documents[]               │
                              │   (list of SOURCE_DOCUMENT)      │
                              └──────────────────────────────────┘
```

---

## Entity Descriptions

| Entity | Description | Module |
|---|---|---|
| `USER_QUESTION` | Natural language question typed by the user | `app.py` chat input |
| `QUERY` | The question wrapped for processing | `modules/reviewer.py` → `ask_about_code()` |
| `QUERY_EMBEDDING` | 768-float vector of the question | `modules/embeddings.py` via `nomic-embed-text` |
| `CHROMA_COLLECTION` | The indexed code from Phase 1 (shared between phases) | `modules/vectordb.py` |
| `SOURCE_DOCUMENT` | Top-5 most similar code chunks returned by vector search | `modules/rag.py` → `retriever.invoke()` |
| `RAG_CONTEXT` | All 5 chunk texts joined into one context string | `modules/rag.py` → `_format_docs()` |
| `QA_PROMPT` | Prompt template from `prompts/qa_prompt.txt` | `utils/helpers.py` → `load_prompt()` |
| `FILLED_PROMPT` | Prompt with `{context}` and `{question}` substituted | `modules/rag.py` → `build_rag_chain()` |
| `LLM` | Ollama-hosted `qwen2.5-coder:1.5b` model | `modules/rag.py` → `_get_llm()` |
| `ASK_RESULT` | Final answer + source references | `modules/rag.py` → `run_chain()` |

---

## Cardinality Summary — Phase 2C

| Relationship | Type | Description |
|---|---|---|
| USER_QUESTION → QUERY | 1 : 1 | Each question maps to one query |
| QUERY → QUERY_EMBEDDING | 1 : 1 | Each query has one embedding vector |
| QUERY_EMBEDDING → CHROMA_COLLECTION | N : 1 | Query vector searched against all stored vectors |
| CHROMA_COLLECTION → SOURCE_DOCUMENT | 1 : 5 | Top-5 most similar chunks returned |
| SOURCE_DOCUMENT → RAG_CONTEXT | N : 1 | All 5 chunks joined into one context string |
| RAG_CONTEXT + QA_PROMPT → FILLED_PROMPT | N : 1 | Context + question fill the template |
| FILLED_PROMPT → LLM → ASK_RESULT | 1 : 1 | One prompt → one answer |

---

## Key Difference Between 2A/2B and 2C

| Aspect | 2A Review / 2B Fix | 2C Ask |
|---|---|---|
| Context source | `static_analyzer.py` (deterministic AST/compiler) | `chroma_db/` (vector similarity search) |
| ChromaDB used | No | Yes |
| Context content | Verified errors and warnings | Top-5 similar code chunks |
| Retriever used | No | Yes |
| Hallucination risk | Low (static context is facts) | Higher (LLM explains retrieved chunks) |

---

*CodeSage AI — Phase 2 Retrieval ER Diagram*
