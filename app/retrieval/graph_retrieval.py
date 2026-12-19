"""Graph retrieval: query entity detection, bounded multi-hop expansion, and fact ranking."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from app.graph.entity_resolution import DEFAULT_ALIAS_TABLE, normalize_entity_name
from app.graph.schema import Entity
from app.graph.store import GraphStore
from app.llm_client import LLMClient
from app.retrieval.embeddings import Embedder

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


class _QueryEntities(BaseModel):
    entities: list[str] = Field(default_factory=list)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


async def detect_query_entities(
    question: str,
    entities: Sequence[Entity],
    llm_client: LLMClient | None = None,
    embedder: Embedder | None = None,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_matches: int = 6,
) -> list[Entity]:
    """Identify graph entities referenced in the question using LLM + fuzzy/embedding fallback."""
    if not entities:
        return []

    q_norm = normalize_entity_name(question)
    q_tokens = set(_WORD_RE.findall(q_norm))
    scored: dict[str, float] = {}

    # 1. Fast lexical & alias substring matching (always runs as reliable anchor)
    for ent in entities:
        variants = [ent.name, *ent.aliases]
        for variant in variants:
            v_norm = normalize_entity_name(variant)
            if len(v_norm) < 2:
                continue
            if re.search(rf"\b{re.escape(v_norm)}\b", q_norm):
                scored[ent.id] = max(scored.get(ent.id, 0.0), 1.0)
            alias_canon = DEFAULT_ALIAS_TABLE.get(v_norm)
            if alias_canon and re.search(rf"\b{re.escape(alias_canon)}\b", q_norm):
                scored[ent.id] = max(scored.get(ent.id, 0.0), 0.95)
            # Token overlap partial fuzzy check for multi-word entity names
            v_tokens = set(_WORD_RE.findall(v_norm))
            if v_tokens and v_tokens.issubset(q_tokens):
                scored[ent.id] = max(scored.get(ent.id, 0.0), 0.92)

    # 2. LLM-assisted query entity extraction (when reachable)
    if llm_client is not None:
        prompt = (
            "Extract the key named entities (people, organizations, projects, technologies, "
            "locations, dates, concepts) mentioned in this question.\n"
            f"QUESTION: {question.strip()}\n"
            'Return strict JSON: {"entities": ["..."]}'
        )
        res = await llm_client.generate_json(
            prompt=prompt,
            schema=_QueryEntities,
            system="Return ONLY valid JSON with an 'entities' array of strings.",
            provider=provider,
            model=model,
            api_key=api_key,
            max_json_retries=0,
            context_label="query_entities",
        )
        if res and res.entities:
            for mention in res.entities:
                m_norm = normalize_entity_name(mention)
                if len(m_norm) < 2:
                    continue
                for ent in entities:
                    for variant in [ent.name, *ent.aliases]:
                        sim = float(fuzz.token_sort_ratio(m_norm, normalize_entity_name(variant)))
                        if sim >= 80.0:
                            scored[ent.id] = max(scored.get(ent.id, 0.0), sim / 100.0)

    # 3. Fuzzy fallback against question text when nothing matched directly
    if not scored:
        for ent in entities:
            best = max(
                float(fuzz.partial_ratio(normalize_entity_name(v), q_norm))
                for v in [ent.name, *ent.aliases]
                if len(normalize_entity_name(v)) >= 3
            ) if any(len(normalize_entity_name(v)) >= 3 for v in [ent.name, *ent.aliases]) else 0.0
            if best >= 82.0:
                scored[ent.id] = best / 100.0

    # 4. Embedding fallback if still empty or to enrich borderline recall
    if not scored and embedder is not None:
        q_vec = embedder.embed_query(question)
        ent_names = [e.name for e in entities]
        ent_vecs = embedder.embed_texts(ent_names)
        for ent, e_vec in zip(entities, ent_vecs, strict=False):
            sim = _cosine(q_vec, e_vec)
            if sim >= 0.45:
                scored[ent.id] = sim

    by_id = {e.id: e for e in entities}
    ranked_ids = sorted(scored.keys(), key=lambda eid: scored[eid], reverse=True)[:max_matches]
    return [by_id[eid] for eid in ranked_ids]


def _format_path_chain(steps: Sequence[dict[str, Any]]) -> str:
    if not steps:
        return ""
    parts = [steps[0]["subject"]]
    for step in steps:
        parts.append(f"--{step['predicate']}--> {step['object']}")
    return " ".join(parts)


def _normalize_fact_attribution(fact: dict[str, Any]) -> dict[str, Any] | None:
    """Ensure every returned fact carries source filename, page, and confidence metadata."""
    enriched = dict(fact)
    provs = enriched.get("provenance") or []
    primary = provs[0] if provs else {}

    filename = str(enriched.get("filename") or primary.get("filename") or "").strip()
    if not filename:
        return None
    page = enriched.get("page")
    if page is None:
        page = primary.get("page", 1)
    confidence = enriched.get("confidence")
    if confidence is None:
        confidence = primary.get("confidence", 0.8)

    enriched["filename"] = filename
    enriched["page"] = int(page)
    enriched["confidence"] = round(max(0.0, min(1.0, float(confidence))), 4)
    return enriched


def _deduplicate_facts(facts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate facts by canonical (subject, predicate, object), preserving best attribution."""
    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in facts:
        attributed = _normalize_fact_attribution(raw)
        if attributed is None:
            continue
        key = (
            str(attributed.get("subject", "")).strip().lower(),
            str(attributed.get("predicate", "")).strip().lower(),
            str(attributed.get("object", "")).strip().lower(),
        )
        if not all(key):
            continue
        existing = best.get(key)
        if existing is None:
            best[key] = attributed
            continue
        # Keep the closer hop, breaking ties by higher retrieval_confidence / confidence.
        cand_score = (
            -int(attributed.get("hop", 99)),
            float(attributed.get("retrieval_confidence", attributed.get("confidence", 0.0))),
            float(attributed.get("confidence", 0.0)),
        )
        prev_score = (
            -int(existing.get("hop", 99)),
            float(existing.get("retrieval_confidence", existing.get("confidence", 0.0))),
            float(existing.get("confidence", 0.0)),
        )
        if cand_score > prev_score:
            best[key] = attributed
    return list(best.values())


def _select_diverse_facts(
    facts: Sequence[dict[str, Any]],
    max_facts: int,
    max_per_node: int = 4,
) -> list[dict[str, Any]]:
    """Balance selected facts across hops, source nodes, and documents with a per-node quota."""
    deduped = _deduplicate_facts(facts)
    if not deduped or max_facts <= 0:
        return []

    # Sort each source-node bucket by relevance/confidence so round-robin picks strongest per node.
    buckets: dict[str, list[dict[str, Any]]] = {}
    for fact in sorted(
        deduped,
        key=lambda f: (float(f.get("retrieval_confidence", 0.0)), -int(f.get("hop", 1))),
        reverse=True,
    ):
        src_key = str(fact.get("source") or fact.get("subject", "")).strip().lower()
        buckets.setdefault(src_key, []).append(fact)

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    node_counts: dict[str, int] = {}
    seen_docs: set[str] = set()
    seen_hops: set[int] = set()

    def _fact_uid(f: dict[str, Any]) -> str:
        return str(f.get("id") or f"{f.get('subject')}|{f.get('predicate')}|{f.get('object')}").lower()

    def _try_add(fact: dict[str, Any], enforce_cap: bool = True) -> bool:
        uid = _fact_uid(fact)
        if uid in selected_ids:
            return False
        src_key = str(fact.get("source") or fact.get("subject", "")).strip().lower()
        if enforce_cap and node_counts.get(src_key, 0) >= max_per_node:
            return False
        selected.append(fact)
        selected_ids.add(uid)
        node_counts[src_key] = node_counts.get(src_key, 0) + 1
        seen_docs.add(fact["filename"])
        seen_hops.add(int(fact.get("hop", 1)))
        return True

    # Pass 1: Guarantee coverage across every hop level represented in retrieved edges.
    available_hops = sorted({int(f.get("hop", 1)) for f in deduped})
    for hop in available_hops:
        if len(selected) >= max_facts:
            break
        candidates = [f for f in deduped if int(f.get("hop", 1)) == hop]
        candidates.sort(
            key=lambda f: (f["filename"] not in seen_docs, float(f.get("retrieval_confidence", 0.0))),
            reverse=True,
        )
        for cand in candidates:
            if _try_add(cand, enforce_cap=True):
                break

    # Pass 2: Round-robin across source-node buckets, preferring uncovered documents first.
    bucket_keys = sorted(
        buckets.keys(),
        key=lambda k: float(buckets[k][0].get("retrieval_confidence", 0.0)),
        reverse=True,
    )
    progress = True
    while progress and len(selected) < max_facts:
        progress = False
        for bkey in bucket_keys:
            if len(selected) >= max_facts:
                break
            if node_counts.get(bkey, 0) >= max_per_node:
                continue
            bucket = buckets[bkey]
            # Prefer a fact from an unseen document within this node bucket.
            chosen = next(
                (f for f in bucket if _fact_uid(f) not in selected_ids and f["filename"] not in seen_docs),
                None,
            ) or next((f for f in bucket if _fact_uid(f) not in selected_ids), None)
            if chosen is not None and _try_add(chosen, enforce_cap=True):
                progress = True

    # Pass 3: If slots remain on a small graph where nodes hit max_per_node, backfill top remaining facts.
    if len(selected) < max_facts:
        for fact in sorted(
            deduped,
            key=lambda f: (float(f.get("retrieval_confidence", 0.0)), -int(f.get("hop", 1))),
            reverse=True,
        ):
            if len(selected) >= max_facts:
                break
            _try_add(fact, enforce_cap=False)

    # Order final facts cleanly by hop depth then relevance so chains read smoothly.
    selected.sort(
        key=lambda f: (int(f.get("hop", 1)), -float(f.get("retrieval_confidence", 0.0)))
    )
    return selected


async def retrieve_graph_context(
    question: str,
    graph_store: GraphStore,
    llm_client: LLMClient | None = None,
    embedder: Embedder | None = None,
    max_hops: int = 2,
    max_nodes: int = 40,
    max_facts: int = 20,
    max_per_node: int = 4,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Detect query entities, expand bounded neighborhood, and rank multi-hop facts + paths."""
    all_entities = graph_store.list_entities()
    if not all_entities:
        return {
            "seed_entities": [],
            "entities": [],
            "facts": [],
            "paths": [],
            "path_edges": [],
            "fallback_note": "Knowledge graph is empty.",
        }

    seeds = await detect_query_entities(
        question=question,
        entities=all_entities,
        llm_client=llm_client,
        embedder=embedder,
        provider=provider,
        model=model,
        api_key=api_key,
    )
    if not seeds:
        return {
            "seed_entities": [],
            "entities": [],
            "facts": [],
            "paths": [],
            "path_edges": [],
            "fallback_note": "No matching entities found in the knowledge graph for this question.",
        }

    # Expand 1..3 hops (bump to 3 hops automatically for multi-hop wording such as "connected to").
    q_lower = question.lower()
    effective_hops = max_hops
    if any(cue in q_lower for cue in ("connected", "related", "chain", "through", "indirect", "employer", "used in")):
        effective_hops = max(effective_hops, 3)
    effective_hops = max(1, min(3, effective_hops))

    collected_nodes: dict[str, dict[str, Any]] = {}
    collected_facts: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        nbr = graph_store.neighbors(seed.id, hops=effective_hops, max_nodes=max_nodes)
        for node in nbr["nodes"]:
            existing = collected_nodes.get(node["id"])
            if existing is None or node["hop"] < existing["hop"]:
                collected_nodes[node["id"]] = node
        for fact in nbr["facts"]:
            fid = fact["id"]
            existing_f = collected_facts.get(fid)
            if existing_f is None or fact["hop"] < existing_f["hop"]:
                collected_facts[fid] = dict(fact)

    facts_list = list(collected_facts.values())

    # Rank facts by hop proximity, confidence, and cosine similarity to the question.
    sim_scores: dict[str, float] = {}
    if embedder is not None and facts_list:
        q_vec = embedder.embed_query(question)
        fact_texts = [
            f"{f['subject']} {f['predicate'].replace('_', ' ')} {f['object']}" for f in facts_list
        ]
        f_vecs = embedder.embed_texts(fact_texts)
        for fact, vec in zip(facts_list, f_vecs, strict=False):
            sim_scores[fact["id"]] = max(0.0, _cosine(q_vec, vec))

    for fact in facts_list:
        hop = max(1, int(fact.get("hop", 1)))
        conf = float(fact.get("confidence", 0.8))
        q_sim = sim_scores.get(fact["id"], 0.0)
        # Retrieval confidence heuristic (explicitly NOT a calibrated accuracy metric)
        fact["retrieval_confidence"] = round(
            0.45 * (1.0 / hop) + 0.30 * conf + 0.25 * q_sim,
            4,
        )

    facts_list.sort(key=lambda f: (f["retrieval_confidence"], -f.get("hop", 1)), reverse=True)
    top_facts = _select_diverse_facts(
        facts_list,
        max_facts=max_facts,
        max_per_node=max_per_node,
    )

    # Compute shortest reasoning paths between pairs of seed entities or from seed to farthest relevant fact node.
    reasoning_paths: list[str] = []
    path_edge_ids: set[str] = set()
    path_node_ids: set[str] = {s.id for s in seeds}

    if len(seeds) >= 2:
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                for steps in graph_store.shortest_paths(seeds[i].id, seeds[j].id, max_hops=4):
                    chain = _format_path_chain(steps)
                    if chain and chain not in reasoning_paths:
                        reasoning_paths.append(chain)
                    for step in steps:
                        path_edge_ids.add(step["id"])
                        path_node_ids.add(step["source"])
                        path_node_ids.add(step["target"])

    # Also build multi-hop chains starting from the primary seed outward to 2-3 hop reached nodes.
    if not reasoning_paths and seeds:
        primary = seeds[0]
        far_nodes = [
            nid
            for nid, info in collected_nodes.items()
            if nid != primary.id and info.get("hop", 0) >= 2
        ]
        # Prefer nodes appearing in top-ranked facts.
        top_fact_nodes = {f["target"] for f in top_facts} | {f["source"] for f in top_facts}
        far_nodes.sort(key=lambda nid: (nid in top_fact_nodes, collected_nodes[nid]["hop"]), reverse=True)
        for target_id in far_nodes[:4]:
            for steps in graph_store.shortest_paths(primary.id, target_id, max_hops=effective_hops):
                chain = _format_path_chain(steps)
                if chain and chain not in reasoning_paths:
                    reasoning_paths.append(chain)
                for step in steps:
                    path_edge_ids.add(step["id"])
                    path_node_ids.add(step["source"])
                    path_node_ids.add(step["target"])
                break

    if not path_edge_ids:
        for fact in top_facts[:8]:
            path_edge_ids.add(fact["id"])
            path_node_ids.add(fact["source"])
            path_node_ids.add(fact["target"])

    return {
        "seed_entities": [{"id": s.id, "name": s.name, "type": s.type.value} for s in seeds],
        "entities": list(collected_nodes.values()),
        "highlight_node_ids": sorted(path_node_ids),
        "highlight_edge_ids": sorted(path_edge_ids),
        "facts": top_facts,
        "paths": reasoning_paths[:6],
        "fallback_note": None,
    }
