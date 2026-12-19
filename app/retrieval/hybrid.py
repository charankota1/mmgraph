"""Hybrid fusion of vector search hits and graph-retrieved evidence via Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.ingestion.chunking import estimate_tokens
from app.retrieval.vector_store import VectorHit


def fuse_retrieval_results(
    vector_hits: Sequence[VectorHit],
    graph_facts: Sequence[dict[str, Any]],
    chunk_lookup: Mapping[str, dict[str, Any]],
    mode: str = "hybrid",
    rrf_k: int = 60,
    token_budget: int = 2200,
    min_vector_score: float = 0.22,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fuse vector excerpts and graph facts using RRF, deduplicating within a token budget.

    Returns (sources, selected_facts). Each source is tagged as 'vector', 'graph', or 'both'.
    """
    normalized_mode = mode.lower()
    if normalized_mode not in {"vector", "graph", "hybrid"}:
        normalized_mode = "hybrid"

    rrf_scores: dict[str, float] = {}
    origin_tags: dict[str, set[str]] = {}
    chunk_data: dict[str, dict[str, Any]] = {}

    if normalized_mode in {"vector", "hybrid"}:
        # Always drop weak, unrelated vector noise so out-of-scope questions do not
        # pull irrelevant documents into the prompt (whether or not graph facts matched).
        for rank, hit in enumerate(vector_hits, start=1):
            if hit.score < min_vector_score:
                continue
            cid = hit.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            origin_tags.setdefault(cid, set()).add("vector")
            chunk_data[cid] = {
                "chunk_id": hit.chunk_id,
                "filename": hit.filename,
                "page": hit.page,
                "page_label": hit.page_label,
                "text": hit.text,
                "score": round(float(hit.score), 4),
                "source_kind": hit.source_kind,
            }

    selected_facts: list[dict[str, Any]] = []
    if normalized_mode in {"graph", "hybrid"}:
        selected_facts = list(graph_facts)
        # Aggregate graph-supported chunk ranks from provenance edges.
        seen_graph_chunks: dict[str, int] = {}
        rank_counter = 0
        for fact in selected_facts:
            provs = fact.get("provenance") or [
                {
                    "chunk_id": fact.get("chunk_id", ""),
                    "filename": fact.get("filename", ""),
                    "page": fact.get("page", 1),
                    "snippet": fact.get("snippet", ""),
                }
            ]
            for prov in provs:
                cid = str(prov.get("chunk_id", "")).strip()
                if not cid or cid in seen_graph_chunks:
                    continue
                rank_counter += 1
                seen_graph_chunks[cid] = rank_counter
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank_counter)
                origin_tags.setdefault(cid, set()).add("graph")
                if cid not in chunk_data:
                    if cid in chunk_lookup:
                        raw = chunk_lookup[cid]
                        chunk_data[cid] = {
                            "chunk_id": cid,
                            "filename": raw.get("filename", prov.get("filename", "")),
                            "page": int(raw.get("page", prov.get("page", 1))),
                            "page_label": raw.get("page_label", f"p.{prov.get('page', 1)}"),
                            "text": raw.get("text", prov.get("snippet", "")),
                            "score": float(fact.get("retrieval_confidence", 0.5)),
                            "source_kind": raw.get("source_kind", "text"),
                        }
                    else:
                        chunk_data[cid] = {
                            "chunk_id": cid,
                            "filename": str(prov.get("filename", "")),
                            "page": int(prov.get("page", 1)),
                            "page_label": str(prov.get("page_label", f"p.{prov.get('page', 1)}")),
                            "text": str(prov.get("snippet", "")),
                            "score": float(fact.get("retrieval_confidence", 0.5)),
                            "source_kind": str(prov.get("source_kind", "text")),
                        }

    # Rank chunks by fused RRF score and enforce token budget.
    ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    fused_sources: list[dict[str, Any]] = []
    seen_text_keys: set[str] = set()
    used_tokens = 0
    # Reserve up to ~35% of the budget for graph facts when graph facts are present.
    fact_budget = int(token_budget * 0.35) if selected_facts else 0
    chunk_budget = max(250, token_budget - fact_budget)

    for cid in ranked_ids:
        item = chunk_data.get(cid)
        if not item:
            continue
        text_norm = " ".join(str(item.get("text", "")).lower().split())[:200]
        if text_norm and text_norm in seen_text_keys:
            continue
        toks = estimate_tokens(str(item.get("text", "")))
        if fused_sources and used_tokens + toks > chunk_budget:
            continue
        seen_text_keys.add(text_norm)
        used_tokens += toks
        tags = origin_tags.get(cid, set())
        tag_label = "both" if {"vector", "graph"}.issubset(tags) else next(iter(tags), "vector")
        fused_sources.append(
            {
                **item,
                "rrf_score": round(rrf_scores[cid], 6),
                "retrieval_source": tag_label,
            }
        )

    # Enforce token budget and deduplicate selected graph facts while preserving attribution.
    kept_facts: list[dict[str, Any]] = []
    seen_fact_keys: set[tuple[str, str, str]] = set()
    used_fact_tokens = 0
    for fact in selected_facts:
        filename = str(fact.get("filename", "")).strip()
        if not filename:
            provs = fact.get("provenance") or []
            if provs:
                filename = str(provs[0].get("filename", "")).strip()
                fact = {
                    **fact,
                    "filename": filename,
                    "page": int(fact.get("page") or provs[0].get("page", 1)),
                    "confidence": float(fact.get("confidence") or provs[0].get("confidence", 0.8)),
                }
        if not filename:
            continue
        fkey = (
            str(fact.get("subject", "")).strip().lower(),
            str(fact.get("predicate", "")).strip().lower(),
            str(fact.get("object", "")).strip().lower(),
        )
        if not all(fkey) or fkey in seen_fact_keys:
            continue
        line = f"{fact.get('subject', '')} {fact.get('predicate', '')} {fact.get('object', '')} [{filename}]"
        toks = estimate_tokens(line)
        if kept_facts and fact_budget > 0 and used_fact_tokens + toks > fact_budget:
            break
        seen_fact_keys.add(fkey)
        used_fact_tokens += toks
        kept_facts.append(fact)

    return fused_sources, kept_facts
