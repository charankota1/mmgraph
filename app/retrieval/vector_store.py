"""Persistent FAISS cosine-similarity vector store (IndexFlatIP over normalized vectors)."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from app.ingestion.chunking import TextChunk
from app.retrieval.embeddings import Embedder, l2_normalize

logger = logging.getLogger(__name__)


@dataclass
class VectorHit:
    """A single vector search result."""

    chunk_id: str
    filename: str
    page: int
    page_label: str
    text: str
    score: float
    source_kind: str = "text"


class VectorStore:
    """FAISS IndexFlatIP wrapper with JSON metadata sidecar and disk persistence."""

    def __init__(
        self,
        index_path: Path,
        meta_path: Path,
        embedder: Embedder,
    ) -> None:
        self.index_path = index_path
        self.meta_path = meta_path
        self.embedder = embedder
        self._lock = threading.RLock()
        self._index: faiss.IndexFlatIP | None = None
        self._metadata: list[dict] = []
        self._dimension: int | None = None

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._metadata)

    def _ensure_index(self, dim: int) -> faiss.IndexFlatIP:
        if self._index is None or self._dimension != dim:
            self._index = faiss.IndexFlatIP(dim)
            self._dimension = dim
        return self._index

    def load(self) -> None:
        """Load persisted FAISS index and metadata from disk if present."""
        with self._lock:
            if not self.index_path.exists() or not self.meta_path.exists():
                self._index = None
                self._metadata = []
                return
            try:
                loaded_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                loaded_index = faiss.read_index(str(self.index_path))
                if loaded_index.ntotal != len(loaded_meta):
                    logger.warning(
                        "FAISS index count (%d) disagrees with metadata count (%d); starting fresh.",
                        loaded_index.ntotal,
                        len(loaded_meta),
                    )
                    self._index = None
                    self._metadata = []
                    return
                self._index = loaded_index
                self._metadata = loaded_meta
                self._dimension = int(loaded_index.d)
                logger.info("Loaded FAISS index with %d chunks.", len(self._metadata))
            except Exception as exc:
                logger.warning("Failed to load FAISS index: %s", exc)
                self._index = None
                self._metadata = []

    def save(self) -> None:
        """Persist FAISS index and metadata atomically to disk."""
        with self._lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            self.meta_path.parent.mkdir(parents=True, exist_ok=True)
            if self._index is None:
                if self.index_path.exists():
                    self.index_path.unlink()
                self.meta_path.write_text("[]", encoding="utf-8")
                return
            tmp_idx = self.index_path.with_suffix(".tmp")
            tmp_meta = self.meta_path.with_suffix(".tmp")
            faiss.write_index(self._index, str(tmp_idx))
            tmp_meta.write_text(json.dumps(self._metadata, ensure_ascii=False), encoding="utf-8")
            tmp_idx.replace(self.index_path)
            tmp_meta.replace(self.meta_path)

    def add_chunks(self, chunks: Sequence[TextChunk]) -> int:
        """Embed and append chunks to the index."""
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        vectors = l2_normalize(self.embedder.embed_texts(texts))
        with self._lock:
            index = self._ensure_index(int(vectors.shape[1]))
            index.add(vectors)
            for chunk in chunks:
                self._metadata.append(asdict(chunk))
            self.save()
        return len(chunks)

    def search(self, query: str, k: int = 6) -> list[VectorHit]:
        """Return top-k cosine similarity matches for query."""
        with self._lock:
            if self._index is None or not self._metadata or k <= 0:
                return []
            top_k = min(k, len(self._metadata))
            q_vec = l2_normalize(self.embedder.embed_query(query))
            scores, indices = self._index.search(q_vec, top_k)
            hits: list[VectorHit] = []
            for score, idx in zip(scores[0], indices[0], strict=False):
                if idx < 0 or idx >= len(self._metadata):
                    continue
                meta = self._metadata[int(idx)]
                hits.append(
                    VectorHit(
                        chunk_id=meta["chunk_id"],
                        filename=meta["filename"],
                        page=int(meta["page"]),
                        page_label=meta.get("page_label", f"p.{meta['page']}"),
                        text=meta["text"],
                        score=float(score),
                        source_kind=meta.get("source_kind", "text"),
                    )
                )
            return hits

    def remove_document(self, filename: str) -> int:
        """Remove all chunks belonging to filename without re-embedding remaining vectors."""
        with self._lock:
            if not self._metadata:
                return 0
            keep_indices = [
                idx for idx, meta in enumerate(self._metadata) if meta.get("filename") != filename
            ]
            removed = len(self._metadata) - len(keep_indices)
            if removed == 0:
                return 0

            remaining = [self._metadata[idx] for idx in keep_indices]
            if not remaining:
                self._index = None
                self._metadata = []
                self.save()
                return removed

            # Copy surviving vectors straight out of FAISS (sub-millisecond, no PyTorch re-encode).
            if self._index is not None and self._index.ntotal == len(self._metadata):
                try:
                    vectors = np.stack(
                        [self._index.reconstruct(idx) for idx in keep_indices],
                        axis=0,
                    ).astype(np.float32)
                    new_index = faiss.IndexFlatIP(int(vectors.shape[1]))
                    new_index.add(vectors)
                    self._index = new_index
                    self._dimension = int(vectors.shape[1])
                    self._metadata = remaining
                    self.save()
                    return removed
                except Exception as exc:
                    logger.warning("Fast FAISS vector removal failed (%s); falling back to rebuild.", exc)

            self.rebuild_from_metadata(remaining)
            return removed

    def rebuild_from_metadata(self, metadata_items: Sequence[dict]) -> None:
        """Rebuild the FAISS index from chunk metadata dicts."""
        with self._lock:
            items = list(metadata_items)
            if not items:
                self._index = None
                self._metadata = []
                self.save()
                return
            vectors = l2_normalize(self.embedder.embed_texts([m["text"] for m in items]))
            index = faiss.IndexFlatIP(int(vectors.shape[1]))
            index.add(vectors)
            self._index = index
            self._dimension = int(vectors.shape[1])
            self._metadata = items
            self.save()

    def clear(self) -> None:
        """Clear all vectors and metadata."""
        with self._lock:
            self._index = None
            self._metadata = []
            self.save()

    def get_all_metadata(self) -> list[dict]:
        """Return a shallow copy of stored chunk metadata."""
        with self._lock:
            return [dict(m) for m in self._metadata]
