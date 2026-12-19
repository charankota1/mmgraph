"""Shared offline test fixtures (deterministic embedder and SSE parser)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from app.retrieval.embeddings import l2_normalize

_WORD_RE = re.compile(r"[a-z0-9]+")


class DeterministicEmbedder:
    """Fast, offline hashed bag-of-words embedder for unit tests."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for token in _WORD_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "little") % self._dim
            vec[idx] += 1.0
        if np.linalg.norm(vec) == 0.0:
            vec[0] = 1.0
        return vec

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        matrix = np.stack([self._encode_one(t) for t in texts], axis=0)
        return l2_normalize(matrix)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


def parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE response body into (event_name, json_data) tuples."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events
