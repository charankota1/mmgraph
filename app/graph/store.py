"""GraphStore abstraction and persistent NetworkX MultiDiGraph implementation."""

from __future__ import annotations

import json
import logging
import threading
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from app.graph.entity_resolution import EntityResolver, make_entity_id
from app.graph.schema import Entity, EntityType, Provenance, ResolvedTriple, coerce_entity_type

logger = logging.getLogger(__name__)


class GraphStore(ABC):
    """Abstract knowledge graph backend interface (allows swapping NetworkX for Neo4j)."""

    @abstractmethod
    async def add_triples(
        self,
        triples: Sequence[ResolvedTriple],
        resolver: EntityResolver | None = None,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> tuple[int, int]:
        """Insert triples with entity resolution; returns (entity_count_touched, relations_added)."""

    @abstractmethod
    def remove_document(self, filename: str) -> dict[str, int]:
        """Remove provenance for a single document and prune orphaned edges/nodes."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all nodes and edges from the graph."""

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        """Return summary statistics (node count, edge count, types, documents)."""

    @abstractmethod
    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        """Return full entity details, aliases, incident relations, and provenance."""

    @abstractmethod
    def list_entities(self) -> list[Entity]:
        """Return all entities currently stored in the graph."""

    @abstractmethod
    def neighbors(self, entity_id: str, hops: int = 2, max_nodes: int = 40) -> dict[str, Any]:
        """Return bounded multi-hop neighborhood facts around entity_id."""

    @abstractmethod
    def shortest_paths(self, source_id: str, target_id: str, max_hops: int = 4) -> list[list[dict[str, Any]]]:
        """Return undirected shortest reasoning paths between two entity IDs."""

    @abstractmethod
    def export_subgraph(
        self,
        doc_filter: str | None = None,
        entity_types: Sequence[str] | None = None,
        search: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Export vis-network friendly {nodes, edges} with optional filters."""

    @abstractmethod
    def save(self) -> None:
        """Persist graph state to durable storage."""

    @abstractmethod
    def load(self) -> None:
        """Load persisted graph state from storage."""


class NetworkXGraphStore(GraphStore):
    """Persistent knowledge graph backed by a NetworkX MultiDiGraph saved as JSON."""

    def __init__(self, graph_path: Path) -> None:
        self.graph_path = graph_path
        self._lock = threading.RLock()
        self._graph: nx.MultiDiGraph = nx.MultiDiGraph()

    def _edge_key(self, predicate: str) -> str:
        return predicate.strip().lower()

    def _upsert_node(
        self,
        entity_id: str,
        name: str,
        entity_type: EntityType,
        filename: str,
    ) -> None:
        if not self._graph.has_node(entity_id):
            self._graph.add_node(
                entity_id,
                id=entity_id,
                name=name,
                type=entity_type.value,
                aliases=[name],
                documents=[filename] if filename else [],
            )
            return
        data = self._graph.nodes[entity_id]
        aliases: list[str] = list(data.get("aliases", []))
        if name and name not in aliases:
            aliases.append(name)
        data["aliases"] = aliases
        docs: list[str] = list(data.get("documents", []))
        if filename and filename not in docs:
            docs.append(filename)
        data["documents"] = docs
        # Prefer a non-OTHER type if the existing node had OTHER.
        if data.get("type") == EntityType.OTHER.value and entity_type != EntityType.OTHER:
            data["type"] = entity_type.value

    def _add_edge(self, src_id: str, dst_id: str, predicate: str, provenance: Provenance) -> bool:
        edge_key = self._edge_key(predicate)
        prov_dict = provenance.model_dump()
        if self._graph.has_edge(src_id, dst_id, key=edge_key):
            edge_data = self._graph.edges[src_id, dst_id, edge_key]
            provs: list[dict[str, Any]] = list(edge_data.get("provenance", []))
            duplicate = any(
                p.get("filename") == provenance.filename
                and p.get("chunk_id") == provenance.chunk_id
                and p.get("page") == provenance.page
                for p in provs
            )
            if not duplicate:
                provs.append(prov_dict)
                edge_data["provenance"] = provs
                edge_data["confidence"] = max(float(edge_data.get("confidence", 0.0)), provenance.confidence)
            return not duplicate

        self._graph.add_edge(
            src_id,
            dst_id,
            key=edge_key,
            id=f"{src_id}|{edge_key}|{dst_id}",
            predicate=edge_key,
            confidence=provenance.confidence,
            provenance=[prov_dict],
        )
        return True

    async def add_triples(
        self,
        triples: Sequence[ResolvedTriple],
        resolver: EntityResolver | None = None,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> tuple[int, int]:
        if not triples:
            return 0, 0

        touched_nodes: set[str] = set()
        relations_added = 0
        # Local cache avoids re-serializing the entire graph twice per triple.
        entity_cache: dict[str, Entity] = {e.id: e for e in self.list_entities()}

        def _update_cache(eid: str, name: str, etype: EntityType, filename: str) -> None:
            cur = entity_cache.get(eid)
            if cur is None:
                entity_cache[eid] = Entity(
                    id=eid,
                    name=name,
                    type=etype,
                    aliases=[name] if name else [],
                    documents=[filename] if filename else [],
                )
                return
            if name and name not in cur.aliases:
                cur.aliases.append(name)
            if filename and filename not in cur.documents:
                cur.documents.append(filename)
            if cur.type == EntityType.OTHER and etype != EntityType.OTHER:
                cur.type = etype

        for triple in triples:
            existing_list = list(entity_cache.values())
            if resolver is not None:
                src_id, _ = await resolver.resolve(
                    triple.subject_name,
                    triple.subject_type,
                    existing_list,
                    context_snippet=triple.provenance.snippet,
                    provider=provider,
                    model=model,
                    api_key=api_key,
                )
            else:
                src_id = make_entity_id(triple.subject_name, triple.subject_type)

            with self._lock:
                self._upsert_node(src_id, triple.subject_name, triple.subject_type, triple.provenance.filename)
                _update_cache(src_id, triple.subject_name, triple.subject_type, triple.provenance.filename)
                touched_nodes.add(src_id)

            existing_list = list(entity_cache.values())
            if resolver is not None:
                dst_id, _ = await resolver.resolve(
                    triple.object_name,
                    triple.object_type,
                    existing_list,
                    context_snippet=triple.provenance.snippet,
                    provider=provider,
                    model=model,
                    api_key=api_key,
                )
            else:
                dst_id = make_entity_id(triple.object_name, triple.object_type)

            with self._lock:
                self._upsert_node(dst_id, triple.object_name, triple.object_type, triple.provenance.filename)
                _update_cache(dst_id, triple.object_name, triple.object_type, triple.provenance.filename)
                touched_nodes.add(dst_id)
                if src_id != dst_id:
                    added = self._add_edge(src_id, dst_id, triple.predicate, triple.provenance)
                    if added:
                        relations_added += 1

        self.save()
        return len(touched_nodes), relations_added

    def remove_document(self, filename: str) -> dict[str, int]:
        with self._lock:
            edges_to_remove: list[tuple[str, str, str]] = []
            edges_updated = 0

            for u, v, key, data in list(self._graph.edges(keys=True, data=True)):
                provs = list(data.get("provenance", []))
                kept = [p for p in provs if p.get("filename") != filename]
                if len(kept) == len(provs):
                    continue
                if not kept:
                    edges_to_remove.append((u, v, key))
                else:
                    data["provenance"] = kept
                    data["confidence"] = max(float(p.get("confidence", 0.5)) for p in kept)
                    edges_updated += 1

            for u, v, key in edges_to_remove:
                self._graph.remove_edge(u, v, key=key)

            # Recompute node document sets from remaining incident edges and prune orphans.
            orphan_nodes: list[str] = []
            for node_id, data in list(self._graph.nodes(data=True)):
                remaining_docs: set[str] = set()
                for _, _, edata in self._graph.out_edges(node_id, data=True):
                    for p in edata.get("provenance", []):
                        if p.get("filename"):
                            remaining_docs.add(str(p["filename"]))
                for _, _, edata in self._graph.in_edges(node_id, data=True):
                    for p in edata.get("provenance", []):
                        if p.get("filename"):
                            remaining_docs.add(str(p["filename"]))

                if not remaining_docs and self._graph.degree(node_id) == 0:
                    orphan_nodes.append(node_id)
                else:
                    data["documents"] = sorted(remaining_docs)

            for node_id in orphan_nodes:
                self._graph.remove_node(node_id)

            self.save()
            return {
                "edges_removed": len(edges_to_remove),
                "edges_updated": edges_updated,
                "nodes_removed": len(orphan_nodes),
            }

    def clear(self) -> None:
        with self._lock:
            self._graph.clear()
            self.save()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            type_counts: dict[str, int] = {}
            docs: set[str] = set()
            for _, data in self._graph.nodes(data=True):
                ntype = str(data.get("type", EntityType.OTHER.value))
                type_counts[ntype] = type_counts.get(ntype, 0) + 1
                for doc in data.get("documents", []):
                    docs.add(str(doc))
            return {
                "nodes": self._graph.number_of_nodes(),
                "edges": self._graph.number_of_edges(),
                "entity_types": type_counts,
                "documents": sorted(docs),
            }

    def list_entities(self) -> list[Entity]:
        with self._lock:
            result: list[Entity] = []
            for node_id, data in self._graph.nodes(data=True):
                result.append(
                    Entity(
                        id=str(node_id),
                        name=str(data.get("name", node_id)),
                        type=coerce_entity_type(str(data.get("type", "OTHER"))),
                        aliases=[str(a) for a in data.get("aliases", [])],
                        documents=[str(d) for d in data.get("documents", [])],
                    )
                )
            return result

    def _serialize_edge(self, u: str, v: str, key: str, data: dict[str, Any]) -> dict[str, Any]:
        u_name = str(self._graph.nodes[u].get("name", u)) if self._graph.has_node(u) else u
        v_name = str(self._graph.nodes[v].get("name", v)) if self._graph.has_node(v) else v
        provs = list(data.get("provenance", []))
        primary = provs[0] if provs else {}
        return {
            "id": data.get("id", f"{u}|{key}|{v}"),
            "source": u,
            "target": v,
            "subject": u_name,
            "predicate": str(data.get("predicate", key)),
            "object": v_name,
            "confidence": float(data.get("confidence", 0.85)),
            "provenance": provs,
            "filename": primary.get("filename", ""),
            "page": int(primary.get("page", 1)),
            "chunk_id": primary.get("chunk_id", ""),
            "snippet": primary.get("snippet", ""),
        }

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        with self._lock:
            if not self._graph.has_node(entity_id):
                return None
            data = dict(self._graph.nodes[entity_id])
            outgoing = [
                self._serialize_edge(u, v, key, edata)
                for u, v, key, edata in self._graph.out_edges(entity_id, keys=True, data=True)
            ]
            incoming = [
                self._serialize_edge(u, v, key, edata)
                for u, v, key, edata in self._graph.in_edges(entity_id, keys=True, data=True)
            ]
            sources: list[dict[str, Any]] = []
            seen_src: set[tuple[str, int, str]] = set()
            for rel in outgoing + incoming:
                for p in rel["provenance"]:
                    key = (str(p.get("filename", "")), int(p.get("page", 1)), str(p.get("chunk_id", "")))
                    if key not in seen_src:
                        seen_src.add(key)
                        sources.append(p)
            return {
                "id": entity_id,
                "name": data.get("name", entity_id),
                "type": data.get("type", EntityType.OTHER.value),
                "aliases": list(data.get("aliases", [])),
                "documents": list(data.get("documents", [])),
                "outgoing": outgoing,
                "incoming": incoming,
                "sources": sources,
            }

    def neighbors(self, entity_id: str, hops: int = 2, max_nodes: int = 40) -> dict[str, Any]:
        """BFS traversal treating edges as undirected for multi-hop discovery."""
        with self._lock:
            if not self._graph.has_node(entity_id):
                return {"nodes": [], "facts": [], "hop_map": {}}
            max_hops = max(1, min(3, hops))
            visited: dict[str, int] = {entity_id: 0}
            queue: deque[tuple[str, int]] = deque([(entity_id, 0)])
            collected_edges: dict[tuple[str, str, str], dict[str, Any]] = {}

            while queue and len(visited) < max_nodes:
                current, depth = queue.popleft()
                if depth >= max_hops:
                    continue

                incident = list(self._graph.out_edges(current, keys=True, data=True)) + list(
                    self._graph.in_edges(current, keys=True, data=True)
                )
                for u, v, key, edata in incident:
                    other = v if u == current else u
                    if other not in visited and len(visited) >= max_nodes:
                        continue
                    fact = self._serialize_edge(u, v, key, edata)
                    fact["hop"] = depth + 1
                    ekey = (u, v, key)
                    if ekey not in collected_edges or fact["hop"] < collected_edges[ekey]["hop"]:
                        collected_edges[ekey] = fact
                    if other not in visited:
                        visited[other] = depth + 1
                        queue.append((other, depth + 1))

            nodes = [
                {
                    "id": nid,
                    "name": self._graph.nodes[nid].get("name", nid),
                    "type": self._graph.nodes[nid].get("type", EntityType.OTHER.value),
                    "hop": dist,
                }
                for nid, dist in visited.items()
            ]
            return {"nodes": nodes, "facts": list(collected_edges.values()), "hop_map": visited}

    def shortest_paths(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 4,
    ) -> list[list[dict[str, Any]]]:
        """Return shortest undirected reasoning path edges between source_id and target_id."""
        with self._lock:
            if (
                source_id == target_id
                or not self._graph.has_node(source_id)
                or not self._graph.has_node(target_id)
            ):
                return []
            undirected = self._graph.to_undirected(as_view=True)
            try:
                node_paths = list(nx.all_shortest_paths(undirected, source_id, target_id))
            except nx.NetworkXNoPath:
                return []

            results: list[list[dict[str, Any]]] = []
            for path_nodes in node_paths[:3]:
                if len(path_nodes) - 1 > max_hops:
                    continue
                edge_steps: list[dict[str, Any]] = []
                for left, right in zip(path_nodes, path_nodes[1:], strict=False):
                    chosen = None
                    if self._graph.has_edge(left, right):
                        key, data = next(iter(self._graph.get_edge_data(left, right).items()))
                        chosen = self._serialize_edge(left, right, key, data)
                    elif self._graph.has_edge(right, left):
                        key, data = next(iter(self._graph.get_edge_data(right, left).items()))
                        chosen = self._serialize_edge(right, left, key, data)
                    if chosen:
                        edge_steps.append(chosen)
                if edge_steps:
                    results.append(edge_steps)
            return results

    def export_subgraph(
        self,
        doc_filter: str | None = None,
        entity_types: Sequence[str] | None = None,
        search: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        with self._lock:
            allowed_types = {t.strip().upper() for t in entity_types if t.strip()} if entity_types else None
            needle = search.strip().lower() if search else None

            kept_nodes: list[dict[str, Any]] = []
            kept_ids: set[str] = set()
            for node_id, data in self._graph.nodes(data=True):
                docs = [str(d) for d in data.get("documents", [])]
                ntype = str(data.get("type", EntityType.OTHER.value)).upper()
                name = str(data.get("name", node_id))
                aliases = [str(a) for a in data.get("aliases", [])]

                if doc_filter and doc_filter not in docs:
                    continue
                if allowed_types and ntype not in allowed_types:
                    continue
                if needle:
                    haystack = " ".join([name, *aliases]).lower()
                    if needle not in haystack:
                        continue
                kept_ids.add(node_id)
                kept_nodes.append(
                    {
                        "id": node_id,
                        "label": name,
                        "name": name,
                        "type": ntype,
                        "aliases": aliases,
                        "documents": docs,
                        "degree": self._graph.degree(node_id),
                    }
                )
                if len(kept_nodes) >= limit:
                    break

            kept_edges: list[dict[str, Any]] = []
            for u, v, key, data in self._graph.edges(keys=True, data=True):
                if u not in kept_ids or v not in kept_ids:
                    continue
                if doc_filter:
                    edge_docs = {str(p.get("filename", "")) for p in data.get("provenance", [])}
                    if doc_filter not in edge_docs:
                        continue
                edge = self._serialize_edge(u, v, key, data)
                edge["label"] = edge["predicate"]
                kept_edges.append(edge)

            return {"nodes": kept_nodes, "edges": kept_edges, "stats": self.stats()}

    def save(self) -> None:
        with self._lock:
            self.graph_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "nodes": [
                    {**dict(data), "id": str(node_id)}
                    for node_id, data in self._graph.nodes(data=True)
                ],
                "edges": [
                    {
                        "source": str(u),
                        "target": str(v),
                        "key": str(key),
                        **dict(data),
                    }
                    for u, v, key, data in self._graph.edges(keys=True, data=True)
                ],
            }
            tmp = self.graph_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.graph_path)

    def load(self) -> None:
        with self._lock:
            self._graph.clear()
            if not self.graph_path.exists():
                return
            try:
                payload = json.loads(self.graph_path.read_text(encoding="utf-8"))
                for node in payload.get("nodes", []):
                    nid = str(node["id"])
                    self._graph.add_node(nid, **node)
                for edge in payload.get("edges", []):
                    src = str(edge["source"])
                    dst = str(edge["target"])
                    key = str(edge.get("key") or edge.get("predicate", "related_to"))
                    attrs = {k: v for k, v in edge.items() if k not in {"source", "target", "key"}}
                    if self._graph.has_node(src) and self._graph.has_node(dst):
                        self._graph.add_edge(src, dst, key=key, **attrs)
                logger.info(
                    "Loaded knowledge graph (%d nodes, %d edges).",
                    self._graph.number_of_nodes(),
                    self._graph.number_of_edges(),
                )
            except Exception as exc:
                logger.warning("Failed to load knowledge graph from %s: %s", self.graph_path, exc)
                self._graph.clear()
