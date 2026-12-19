# GraphLens

**GraphLens** is a multi-document Knowledge-Graph Retrieval-Augmented Generation (GraphRAG / MMKG) web application built with FastAPI, FAISS, NetworkX, SQLite, sentence-transformers, and a lightweight vanilla HTML/CSS/JS frontend featuring an interactive `vis-network` graph explorer.

It connects facts spread across multiple documents into a single persistent knowledge graph, answers single-hop and multi-hop questions via **hybrid retrieval** (FAISS vector search + bounded graph traversal fused with Reciprocal Rank Fusion), streams grounded cited answers, and highlights the exact reasoning path used in the visual graph.

---

## Architecture

```text
Upload (PDF, DOCX, PPTX, TXT, MD, CSV, XLSX, HTML, JSON)
  │
  ├─► Validation & sanitization (extension allow-list, size limit, no traversal)
  ├─► Loaders (page / slide / sheet metadata preserved)
  ├─► Boundary-aware chunker (~500 tokens, 80 overlap)
  ├─► all-MiniLM-L6-v2 embeddings → normalized FAISS IndexFlatIP
  └─► Background graph task:
        ├─► Triple extraction via llm_client.py (Ollama or Gemini)
        ├─► Multimodal tables & images (vision caption or honest metadata-only fallback)
        ├─► Entity resolution (normalize → alias → rapidfuzz → embedding → optional LLM tie-break)
        └─► NetworkX MultiDiGraph (GraphStore) + SQLite provenance

Question (POST /ask, SSE stream)
  ├─► Zero-document guard (returns no_documents without calling any LLM)
  ├─► Query entity detection (LLM + lexical/fuzzy/embedding fallback)
  ├─► Multi-hop graph traversal (1–3 hops, ranked by hop/confidence/similarity)
  ├─► FAISS top-k vector search
  ├─► Reciprocal Rank Fusion (RRF) + deduplication + token budget
  ├─► Compact grounded prompt (DOCUMENT EXCERPTS + KNOWLEDGE GRAPH FACTS)
  └─► Streaming SSE answer + persisted history + interactive path highlight
```

---

## The 3-Document Multi-Hop Example

Upload three separate files:
- `doc1.txt`: `"Ravi worked at Infosys."`
- `doc2.txt`: `"Infosys built the PayFlow app."`
- `doc3.txt`: `"PayFlow uses Python and AWS."`

Ask:
> *"What technologies were used in projects connected to Ravi's employer?"*

Plain vector RAG with small `k` retrieves only `doc1.txt` and misses `Python` and `AWS`. GraphLens merges `Infosys` across documents, traverses `Ravi → Infosys → PayFlow → Python / AWS`, sends both excerpts and graph facts to the LLM, and returns **Python and AWS** citing `[doc1.txt, p.1]`, `[doc2.txt, p.1]`, and `[doc3.txt, p.1]`.

---

## Quick Start

### 1. Install & configure

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Choose an LLM provider (both are first-class)

- **Option A — Ollama (local, offline):**
  ```bash
  ollama pull llama3.2
  # Optional local vision model for Phase 7 image captioning:
  # ollama pull llava
  ```
  Defaults: `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=llama3.2`.

- **Option B — Google Gemini (cloud, bring-your-own-key):**
  Open the web UI, switch the sidebar toggle to **Gemini (BYOK)**, and paste your API key. Your key is stored **only in browser `localStorage`**, sent per request, and never saved or logged on the server.
  Model defaults & fallback chain are controlled by `GEMINI_MODEL` and `GEMINI_FALLBACK_MODELS`.

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

Open `http://localhost:8000`.

### 4. Run with Docker Compose

```bash
# App only (connect to host Ollama or use Gemini BYOK):
docker compose up --build

# App + bundled Ollama container:
docker compose --profile ollama up --build -d
docker exec -it graphlens-ollama ollama pull llama3.2
```

---

## API Overview

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Server status, index counts, Ollama reachability, and Gemini key check (via `X-Gemini-API-Key` header). |
| `GET` | `/ai-engine` | Available providers, default model names, installed Ollama models, and `ENABLE_GRAPH` flag. |
| `POST` | `/upload` | Validate, chunk, vector-index a file, and queue background graph + multimodal extraction. |
| `GET` | `/documents` | List uploaded documents with chunk counts and per-document graph status. |
| `DELETE` | `/documents/{filename}` | Delete document file, SQLite rows, FAISS vectors, and graph provenance (pruning orphans). |
| `POST` | `/reindex` | Rebuild the FAISS vector index from persisted SQLite chunks. |
| `POST` | `/ask` | SSE streaming QA. Events: `conversation_meta`, `sources`, `graph_evidence`, `token`, `complete`, `error`, `no_documents`. |
| `GET` | `/graph` | Export vis-network `{nodes, edges, stats}` with optional `document`, `types`, `search`, `limit` filters. |
| `GET` | `/graph/entity/{id}` | Entity details: aliases, documents, incoming/outgoing relations, and source provenance. |
| `GET` | `/graph/status` | Graph node/edge counts and per-document extraction statuses. |
| `POST` | `/graph/rebuild` | Clear and rebuild the knowledge graph from stored chunks. |
| `GET` | `/conversations` | List persisted chat conversations. |
| `GET` | `/conversations/{id}` | Load a saved conversation with stored sources & graph evidence (no LLM re-run). |
| `DELETE` | `/conversations/{id}` | Delete a conversation and its messages. |
| `GET/POST` | `/suggested-questions` | Retrieve or regenerate document-aware suggested questions. |

---

## Testing & Evaluation

Run all offline unit tests (mocked LLMs + deterministic offline embedder):

```bash
pytest -v
ruff check app tests evaluation
```

Run the 26-question retrieval evaluation comparing `vector`, `graph`, and `hybrid`:

```bash
# Reproducible offline retrieval eval (seed graph + DeterministicEmbedder):
python evaluation/run_eval.py --top-k 1

# With real sentence-transformers and a live LLM provider:
python evaluation/run_eval.py --real-embeddings --provider ollama
python evaluation/run_eval.py --real-embeddings --provider gemini --api-key YOUR_KEY
```

Current offline retrieval results from [`evaluation/results.md`](evaluation/results.md) (computed directly on `evaluation/dataset.json`, 26 questions, `top_k=1`, curated seed graph, `DeterministicEmbedder`):

| Mode | Overall Term Recall | Single-Hop Term Recall | Multi-Hop Term Recall | Overall Source Recall | Multi-Hop Source Recall | Avg Latency (ms) | LLM Answer Term Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vector` | 42.3% | 58.3% | 28.6% | 38.5% | 21.4% | 0.23 | n/a (offline) |
| `graph` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 5.00 | n/a (offline) |
| `hybrid` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 5.09 | n/a (offline) |

*Note: Offline scores measure retrieval over curated triples (`triples_seed`) without live LLM extraction noise. Real-world accuracy depends heavily on the extraction model.*

---

## Honest Limitations

- **Small-model extraction quality:** Smaller local models (e.g., `llama3.2` 3B) occasionally miss triples, emit noisy predicates, or produce malformed JSON despite automatic repair and retries.
- **Entity-resolution errors:** Ambiguous names or abbreviations outside the seed alias table can either stay split (missed multi-hop link) or over-merge if fuzzy/embedding thresholds are lowered too far.
- **Indexing latency:** Background triple extraction runs sequentially per chunk on CPU/local Ollama hardware and can take tens of seconds for long PDFs.
- **No authentication or multi-tenancy yet:** All documents and conversations share a single workspace; do not expose publicly without adding auth and isolation.
- **Offline eval scope:** Default CI evaluation uses a deterministic hashed bag-of-words embedder and seeded triples rather than live LLM calls.

## Roadmap

- Authentication and per-user/workspace isolation
- Neo4j backend behind the existing `GraphStore` interface (`GRAPH_BACKEND=neo4j`)
- Cross-encoder reranker on fused hybrid chunks
- OCR for scanned PDFs and richer chart/diagram understanding
- Incremental FAISS deletions with HNSW indexing for larger corpora

## License

MIT — see [`LICENSE`](LICENSE).
