"""Cross-document entity resolution with normalization, aliases, fuzzy, embedding, and LLM tie-break."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel
from rapidfuzz import fuzz

from app.graph.schema import Entity, EntityType
from app.llm_client import LLMClient
from app.retrieval.embeddings import Embedder

logger = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[^\w\s]+")
_SPACE_RE = re.compile(r"\s+")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_CORP_SUFFIX_RE = re.compile(r"\b(inc|ltd|llc|corp|corporation|limited|co|app|platform|system|portal)\b\.?$", re.IGNORECASE)

# Seed alias table mapping common surface variants to a normalized canonical key.
DEFAULT_ALIAS_TABLE: dict[str, str] = {
    "aws": "amazon web services",
    "amazon aws": "amazon web services",
    "gcp": "google cloud platform",
    "google cloud": "google cloud platform",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "postgres": "postgresql",
    "ms": "microsoft",
    "openai inc": "openai",
}


class _TieBreakResponse(BaseModel):
    same_entity: bool
    reason: str = ""


def normalize_entity_name(name: str, strip_suffix: bool = False) -> str:
    """Normalize casing, articles, punctuation, and whitespace for entity comparison."""
    cleaned = name.strip().lower()
    cleaned = _LEADING_ARTICLE_RE.sub("", cleaned)
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if strip_suffix:
        stripped = _CORP_SUFFIX_RE.sub("", cleaned).strip()
        if len(stripped) >= 2:
            cleaned = stripped
    return cleaned


def make_entity_id(name: str, entity_type: EntityType) -> str:
    """Build a deterministic node id from normalized name and type."""
    norm = normalize_entity_name(name)
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_") or "entity"
    return f"{entity_type.value.lower()}:{slug}"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class EntityResolver:
    """Resolves entity mentions against existing graph nodes without crossing entity types."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        llm_client: LLMClient | None = None,
        fuzzy_threshold: float = 88.0,
        embed_threshold: float = 0.86,
        tiebreak_low: float = 0.72,
        tiebreak_high: float = 0.86,
        enable_llm_tiebreak: bool = False,
        alias_table: dict[str, str] | None = None,
    ) -> None:
        self.embedder = embedder
        self.llm_client = llm_client
        self.fuzzy_threshold = fuzzy_threshold
        self.embed_threshold = embed_threshold
        self.tiebreak_low = tiebreak_low
        self.tiebreak_high = tiebreak_high
        self.enable_llm_tiebreak = enable_llm_tiebreak
        self.alias_table = dict(DEFAULT_ALIAS_TABLE)
        if alias_table:
            self.alias_table.update({k.lower(): v.lower() for k, v in alias_table.items()})
        self._embed_cache: dict[str, np.ndarray] = {}

    def _alias_canonical(self, name: str) -> str:
        norm = normalize_entity_name(name)
        return self.alias_table.get(norm, norm)

    def _get_embedding(self, text: str) -> np.ndarray | None:
        if self.embedder is None:
            return None
        key = normalize_entity_name(text)
        if key not in self._embed_cache:
            self._embed_cache[key] = self.embedder.embed_query(text)
        return self._embed_cache[key]

    def _can_compare_types(self, a: EntityType, b: EntityType) -> bool:
        """Never merge two different known types; allow OTHER to absorb into a known type."""
        if a == b:
            return True
        return a == EntityType.OTHER or b == EntityType.OTHER

    async def _llm_tiebreak(
        self,
        candidate_name: str,
        existing_name: str,
        entity_type: EntityType,
        context_snippet: str = "",
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> bool:
        if not self.enable_llm_tiebreak or self.llm_client is None:
            return False
        prompt = (
            f"Do these two {entity_type.value} mentions refer to the exact same real-world entity?\n"
            f"Mention A: {candidate_name}\n"
            f"Mention B: {existing_name}\n"
            f"Context: {context_snippet[:240]}\n"
            'Return strict JSON: {"same_entity": true/false, "reason": "short reason"}'
        )
        res = await self.llm_client.generate_json(
            prompt=prompt,
            schema=_TieBreakResponse,
            system="You are an entity resolution judge. Be conservative; say false when unsure.",
            provider=provider,
            model=model,
            api_key=api_key,
            max_json_retries=1,
            context_label="entity_tiebreak",
        )
        return bool(res and res.same_entity)

    async def resolve(
        self,
        name: str,
        entity_type: EntityType,
        existing_entities: Sequence[Entity],
        context_snippet: str = "",
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> tuple[str, bool]:
        """Resolve a mention to an existing Entity ID or create a new canonical ID.

        Returns (entity_id, merged_into_existing).
        """
        norm_name = normalize_entity_name(name)
        norm_stripped = normalize_entity_name(name, strip_suffix=True)
        canon_alias = self._alias_canonical(name)

        same_type = [ent for ent in existing_entities if self._can_compare_types(ent.type, entity_type)]

        # 1. Exact normalized / suffix-stripped / alias match
        for ent in same_type:
            variants = [ent.name, *ent.aliases]
            for variant in variants:
                v_norm = normalize_entity_name(variant)
                v_stripped = normalize_entity_name(variant, strip_suffix=True)
                v_alias = self._alias_canonical(variant)
                if norm_name == v_norm or canon_alias == v_alias or (norm_stripped == v_stripped and len(norm_stripped) >= 3):
                    return ent.id, True

        # 2. Fuzzy match (rapidfuzz)
        best_fuzzy_ent: Entity | None = None
        best_fuzzy_score = 0.0
        for ent in same_type:
            for variant in [ent.name, *ent.aliases]:
                score = float(fuzz.token_sort_ratio(norm_name, normalize_entity_name(variant)))
                if score > best_fuzzy_score:
                    best_fuzzy_score = score
                    best_fuzzy_ent = ent
        if best_fuzzy_ent is not None and best_fuzzy_score >= self.fuzzy_threshold:
            return best_fuzzy_ent.id, True

        # 3. Embedding similarity + optional LLM tie-breaker for borderline pairs
        cand_vec = self._get_embedding(name)
        if cand_vec is not None and same_type:
            best_emb_ent: Entity | None = None
            best_emb_score = -1.0
            for ent in same_type:
                ent_vec = self._get_embedding(ent.name)
                if ent_vec is None:
                    continue
                sim = _cosine(cand_vec, ent_vec)
                if sim > best_emb_score:
                    best_emb_score = sim
                    best_emb_ent = ent
            if best_emb_ent is not None:
                if best_emb_score >= self.embed_threshold:
                    return best_emb_ent.id, True
                if self.tiebreak_low <= best_emb_score < self.tiebreak_high:
                    is_same = await self._llm_tiebreak(
                        candidate_name=name,
                        existing_name=best_emb_ent.name,
                        entity_type=entity_type,
                        context_snippet=context_snippet,
                        provider=provider,
                        model=model,
                        api_key=api_key,
                    )
                    if is_same:
                        return best_emb_ent.id, True

        return make_entity_id(name, entity_type), False
