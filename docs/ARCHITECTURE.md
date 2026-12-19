# GraphLens Architecture

## Overview

GraphLens is a multi-document Knowledge-Graph Retrieval-Augmented Generation (GraphRAG / MMKG) web application. It ingests heterogeneous documents, indexes overlapping chunks into a FAISS cosine-similarity vector store, extracts structured `(subject, predicate, object)` triples into a persistent knowledge graph with cross-document entity resolution, and answers questions using hybrid vector + graph retrieval with grounded, cited streaming responses.

The project lives directly at the repository root (`a:\MMKG`) so `uvicorn app.main:app` runs without extra path nesting.

## High-Level Data Flow

```text
Upload (PDF, DOCX, PPTX, TXT, MD, CSV, XLSX, HTML, JSON)
  │
  ├─► File validation & sanitization (size cap, extension allow-list)
  ├─► Document loaders (page / slide / sheet metadata preserved)
  ├─► Multimodal parser (Phase 7: table row facts + image metadata/captions)
  ├─► Boundary-aware chunker (~500 tokens, 80 overlap)
  ├─► Sentence-transformers (all-MiniLM-L6-v2) → normalized FAISS IndexFlatIP
  └─► Background task:
        ├─► LLM triple extraction (Ollama or Gemini via llm_client.py)
        ├─► Entity resolution (normalize → alias → rapidfuzz → embedding → optional LLM tie-break)
        └─► Persistent NetworkX MultiDiGraph (GraphStore) + SQLite provenance

Question (POST /ask, SSE stream)
  │
  ├─► Zero-document guard (returns no_documents without calling any LLM)
  ├─► Entity detection on query (LLM + fuzzy/embedding fallback)
  ├─► Graph expansion (1–3 hops, node cap, ranked facts + shortest reasoning paths)
  ├─► Vector search (FAISS top-k cosine similarity)
  ├─► Reciprocal Rank Fusion (RRF) + deduplication + token budget cap
  ├─► Prompt assembly: DOCUMENT EXCERPTS + KNOWLEDGE GRAPH FACTS
  ├─► Streaming LLM generation (Ollama or Gemini)
  └─► Persist turn, sources, and graph evidence in SQLite
```

## Module Layout

| Path | Responsibility |
|---|---|
| `app/config.py` | Environment-driven Pydantic settings (paths, models, thresholds, flags). |
| `app/llm_client.py` | Single boundary for all LLM calls (Ollama + Google Gemini), robust JSON repair, retries, concurrency limits, exponential backoff. |
| `app/db.py` | SQLite persistence for documents, chunks metadata, conversations, messages (with sources & graph evidence), graph provenance, and suggested questions. |
| `app/ingestion/loaders.py` | Loader factory returning structured `DocumentPage` records for all 9 formats. |
| `app/ingestion/chunking.py` | Paragraph/sentence-aware overlapping chunker (~500 tokens, 80 overlap). |
| `app/ingestion/multimodal.py` | Table extraction into row-level text & triples; image extraction from PDF/PPTX/DOCX with optional vision captioning (Gemini or local Ollama vision model) and metadata-only fallback. |
| `app/retrieval/embeddings.py` | Lazy-loaded `all-MiniLM-L6-v2` embedder with deterministic L2 normalization and a pluggable interface for offline tests. |
| `app/retrieval/vector_store.py` | FAISS `IndexFlatIP` wrapper with metadata mapping, delete-by-document rebuild, and disk persistence. |
| `app/graph/schema.py` | Pydantic models for `Entity`, `Relation`, `Provenance`, `ExtractedGraph`, `EntityType`. |
| `app/graph/extractor.py` | Prompt builder, strict triple validation, normalization, predicate snake_case enforcement, noise filtering, per-chunk cap. |
| `app/graph/entity_resolution.py` | Cross-document entity merging (normalization, aliases, rapidfuzz, embedding cosine similarity, optional LLM tie-breaker). Never merges different entity types. |
| `app/graph/store.py` | Abstract `GraphStore` interface and persistent `NetworkXGraphStore` backend (JSON/node-link persistence, provenance-scoped deletion, orphan cleanup, BFS neighbors, shortest paths, subgraph export). |
| `app/retrieval/graph_retrieval.py` | Query entity detection, bounded multi-hop traversal, fact ranking, reasoning path extraction. |
| `app/retrieval/hybrid.py` | RRF fusion of vector excerpts and graph facts, deduplication, tagging (`vector` / `graph` / `both`), context token budget enforcement. |
| `app/generation/answer.py` | Grounded prompt builder (compact for small local models), streaming generator, suggested-questions generator. |
| `app/pipeline.py` | High-level orchestrator wiring ingestion, background graph indexing, deletion, reindexing, and streaming hybrid QA. |
| `app/main.py` | FastAPI app, REST + SSE endpoints, static SPA serving, startup reload. |
| `frontend/` | Original vanilla HTML/CSS/JS SPA with light/dark themes, chat streaming, evidence drawers, and interactive vis-network graph explorer. |

## Design Decisions

1. **Repository root layout**: Files live directly under the active workspace (`app/`, `frontend/`, `data/`, etc.) instead of an extra nested `graphlens/` directory so commands match the prompt verbatim (`uvicorn app.main:app`).
2. **Token approximation**: Chunking uses a lightweight word/subword estimator (`~1.33 tokens/word` with a `tiktoken`-free regex tokenizer) so offline environments and tests never block on downloading BPE files.
3. **LLM key privacy**: Gemini API keys are accepted per request in request bodies (never query strings), held only in memory for the duration of the call, never written to SQLite/disk, and never logged.
4. **Gemini model fallback**: Configurable via `GEMINI_MODEL` or UI override; if a requested model returns a not-found error, `llm_client.py` automatically tries the fallback chain (`gemini-2.5-flash`, `gemini-2.0-flash`, `gemini-2.0-flash-lite`, `gemini-1.5-flash`).
5. **Graph persistence format**: `NetworkXGraphStore` persists a clean JSON snapshot (`data/graph.json`) using atomic temp-file writes to avoid pickle security issues and enable easy inspection.
6. **FAISS deletion semantics**: Deleting a document removes its entries from metadata and rebuilds the `IndexFlatIP` from remaining vectors (or persisted chunk texts on disk). This keeps IDs strictly consistent for small/medium corpora without complex tombstone drift.
7. **Evaluation honesty**: `evaluation/run_eval.py` reports exact computed metrics (token/keyword answer match, expected-source recall, latency, graph coverage) and clearly labels heuristic scores as retrieval confidence. No fabricated metrics are stored or shown.
8. **Optional Neo4j extension**: `GraphStore` is an abstract base class so a Neo4j backend can be selected via `GRAPH_BACKEND=neo4j` in the future without modifying retrieval or generation code.
9. **Multimodal fallback**: If neither a Gemini API key nor a local Ollama vision model (e.g., `llava`, `llama3.2-vision`, `moondream`) is available during ingestion, extracted images are still indexed with honest metadata-only descriptions (filename, page/slide, dimensions, format) and flagged accordingly.
10. **ENABLE_GRAPH flag**: When `ENABLE_GRAPH=false`, background extraction is skipped, `/ask` forces plain vector retrieval regardless of requested mode, and the UI surfaces graph-disabled status cleanly.

## Phased Delivery Plan

1. **Phase 1**: Project scaffold, `config.py`, `llm_client.py` (Ollama + Gemini + JSON repair + retries), `/health` and `/ai-engine`, unit tests.
2. **Phase 2**: Document loaders, chunker, embeddings, FAISS store, SQLite DB, plain vector RAG with SSE streaming, minimal working UI, tests.
3. **Phase 3**: Graph schema, triple extractor, entity resolution, `NetworkXGraphStore`, background extraction status, `/graph` endpoints, tests.
4. **Phase 4**: Graph retrieval, hybrid RRF fusion, `graph_evidence` SSE event, `vector|graph|hybrid` modes, zero-doc & `ENABLE_GRAPH=false` guards, tests.
5. **Phase 5**: Polished SPA with light/dark theme, sidebar controls, grouped conversation history, expandable Sources & Graph Evidence, interactive vis-network Graph tab with answer-path highlighting.
6. **Phase 6**: 25+ question evaluation dataset over a cohesive sample corpus, `evaluation/run_eval.py`, and honestly generated `evaluation/results.md`.
7. **Phase 7**: Multimodal ingestion (images + tables) linked to graph entities.
8. **Phase 8**: Dockerfile, docker-compose, GitHub Actions CI, MIT LICENSE, comprehensive README, full verification pass.
