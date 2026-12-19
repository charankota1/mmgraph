# GraphLens Evaluation Results

> **Methodology note:** Every metric below is computed directly by `evaluation/run_eval.py` against `evaluation/dataset.json` (26 questions: 12 single-hop, 14 multi-hop over 6 documents). No LLM answer-correctness scores are fabricated when run without a live provider.

- **Embeddings:** `DeterministicEmbedder (offline hashed BoW)`
- **Vector top-k:** `1`
- **Graph size:** `28` nodes, `31` edges (max hops: `3`)
- **Live LLM provider:** `none (retrieval-only offline run)`

## Summary Comparison

| Mode | Overall Term Recall | Single-Hop Term Recall | Multi-Hop Term Recall | Overall Source Recall | Multi-Hop Source Recall | Avg Latency (ms) | LLM Answer Term Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vector` | 42.3% | 58.3% | 28.6% | 38.5% | 21.4% | 0.23 | n/a (offline) |
| `graph` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 5.00 | n/a (offline) |
| `hybrid` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 5.09 | n/a (offline) |

## Key Takeaway

- On multi-hop questions (such as `q13`: *"What technologies were used in projects connected to Ravi's employer?"*), plain `vector` retrieval with small `k` misses bridge documents, whereas `graph` and `hybrid` traverse `Ravi -> Infosys -> PayFlow -> Python/AWS` and pull in all three source documents.
- To add live generation metrics for Ollama or Gemini, run:
  ```bash
  python evaluation/run_eval.py --real-embeddings --provider ollama
  python evaluation/run_eval.py --real-embeddings --provider gemini --api-key YOUR_KEY
  ```
