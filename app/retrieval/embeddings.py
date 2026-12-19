"""Local sentence-transformers embedding wrapper with L2 normalization."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Protocol implemented by embedding backends."""

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array row-wise for cosine similarity via inner product."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class SentenceTransformerEmbedder:
    """Lazy-loaded local SentenceTransformer embedder (default: all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._dimension = 384

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model '%s'...", self.model_name)
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                logger.info("Model '%s' not cached locally; downloading...", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(
                self._model, "get_sentence_embedding_dimension", None
            )
            dim = dim_fn() if dim_fn is not None else None
            if dim:
                self._dimension = int(dim)
            logger.info("Embedding model '%s' ready (dim=%d).", self.model_name, self._dimension)
        return self._model

    def preload(self) -> None:
        """Warm up the embedding model ahead of the first request."""
        self._load()

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._load()
        vecs = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return l2_normalize(vecs)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]
