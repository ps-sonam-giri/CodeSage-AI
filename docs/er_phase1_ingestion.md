# ER Diagram — Phase 1: Ingestion

This diagram shows the entities (data structures) and their relationships
during the ingestion pipeline.

---

## Entity-Relationship Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         PHASE 1 — INGESTION                             │
└─────────────────────────────────────────────────────────────────────────┘


 ┌──────────────┐         PRODUCES         ┌──────────────────────────┐
 │  USER_INPUT  │ ──────────────────────── │       RAW_FILE           │
 ├──────────────┤   1                  N   ├──────────────────────────┤
 │ PK: input_id │                          │ PK: file_id              │
 │ type         │                          │ FK: input_id             │
 │ (zip/snippet)│                          │ filename                 │
 │ filename     │                          │ file_path                │
 │ raw_content  │                          │ raw_content  (text)      │
 └──────────────┘                          │ extension (.py/.java...) │
                                           └────────────┬─────────────┘
                                                        │
                                                        │ HAS
                                                        │ 1
                                                        ▼
                                           ┌──────────────────────────┐
                                           │       DOCUMENT           │
                                           ├──────────────────────────┤
                                           │ PK: doc_id               │
                                           │ FK: file_id              │
                                           │ page_content (full text) │
                                           │ metadata.source          │
                                           │ metadata.language        │
                                           │ metadata.filename        │
                                           └────────────┬─────────────┘
                                                        │
                                                        │ SPLIT INTO
                                                        │ 1 to N
                                                        ▼
                                           ┌──────────────────────────┐
                                           │         CHUNK            │
                                           ├──────────────────────────┤
                                           │ PK: chunk_id             │
                                           │ FK: doc_id               │
                                           │ page_content (partial)   │
                                           │ chunk_size = 1000 tokens │
                                           │ chunk_overlap = 150      │
                                           │ metadata.source          │
                                           │ metadata.language        │
                                           │ metadata.filename        │
                                           └────────────┬─────────────┘
                                                        │
                                                        │ EMBEDDED BY
                                                        │ 1
                                                        ▼
                                           ┌──────────────────────────┐
                                           │       EMBEDDING          │
                                           ├──────────────────────────┤
                                           │ PK: embedding_id         │
                                           │ FK: chunk_id             │
                                           │ model = nomic-embed-text │
                                           │ vector [768 floats]      │
                                           └────────────┬─────────────┘
                                                        │
                                                        │ STORED IN
                                                        │ N to 1
                                                        ▼
                                           ┌──────────────────────────┐
                                           │    CHROMA_COLLECTION     │
                                           ├──────────────────────────┤
                                           │ PK: collection_id        │
                                           │ name = "codesage"        │
                                           │ path = chroma_db/        │
                                           │ distance_metric = L2     │
                                           └────────────┬─────────────┘
                                                        │
                                                        │ EXPOSES
                                                        │ 1
                                                        ▼
                                           ┌──────────────────────────┐
                                           │       RETRIEVER          │
                                           ├──────────────────────────┤
                                           │ PK: retriever_id         │
                                           │ FK: collection_id        │
                                           │ search_type = similarity │
                                           │ k = 5 (top results)      │
                                           │ stored in session_state  │
                                           └──────────────────────────┘
```

---

## Entity Descriptions

| Entity | Description | Created by |
|---|---|---|
| `USER_INPUT` | The raw input from the user — a ZIP file path or pasted code string | `app.py` sidebar |
| `RAW_FILE` | Individual source files extracted from ZIP or the single pasted snippet | `modules/loader.py` → `extract_zip()`, `load_code_files()` |
| `DOCUMENT` | LangChain `Document` object wrapping each file with metadata | `modules/loader.py` → `load_code_files()`, `load_single_file()` |
| `CHUNK` | Smaller piece of a Document, split language-awarely | `modules/splitter.py` → `split_documents()` |
| `EMBEDDING` | 768-dimensional float vector representing a chunk | `modules/embeddings.py` → `get_embeddings()` via `nomic-embed-text` |
| `CHROMA_COLLECTION` | Persistent ChromaDB collection storing all chunk embeddings | `modules/vectordb.py` → `build_vectorstore()` |
| `RETRIEVER` | LangChain retriever object wrapping the collection for similarity search | `modules/vectordb.py` → `get_retriever()` |

---

## Cardinality Summary

| Relationship | Type | Description |
|---|---|---|
| USER_INPUT → RAW_FILE | 1 : N | One ZIP produces many files; one snippet produces one file |
| RAW_FILE → DOCUMENT | 1 : 1 | Each file becomes exactly one Document |
| DOCUMENT → CHUNK | 1 : N | Each Document is split into one or more Chunks |
| CHUNK → EMBEDDING | 1 : 1 | Each Chunk has exactly one embedding vector |
| EMBEDDING → CHROMA_COLLECTION | N : 1 | Many embeddings stored in one collection |
| CHROMA_COLLECTION → RETRIEVER | 1 : 1 | One collection exposes one retriever |

---

## Key Constraints

- The `CHROMA_COLLECTION` is **wiped and recreated** on every Index click — no stale data persists
- A single persistent `chromadb.PersistentClient` is reused to avoid Windows file-lock errors (WinError 32)
- `CHUNK.metadata` inherits all fields from `DOCUMENT.metadata` — source path, language, filename are preserved through splitting

---

*CodeSage AI — Phase 1 Ingestion ER Diagram*
