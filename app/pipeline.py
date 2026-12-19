"""Application pipeline orchestrating ingestion, graph extraction, hybrid retrieval, and streaming QA."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import Database
from app.generation.answer import (
    generate_suggested_questions,
    stream_answer,
)
from app.graph.entity_resolution import EntityResolver
from app.graph.extractor import deduplicate_triples, extract_triples_from_chunk
from app.graph.store import GraphStore, NetworkXGraphStore
from app.ingestion.chunking import TextChunk, chunk_pages
from app.ingestion.loaders import load_document, sanitize_filename
from app.ingestion.multimodal import (
    caption_extracted_images,
    extract_images_from_document,
    extract_table_triples,
)
from app.llm_client import LLMClient, LLMError
from app.retrieval.embeddings import Embedder, SentenceTransformerEmbedder
from app.retrieval.graph_retrieval import retrieve_graph_context
from app.retrieval.hybrid import fuse_retrieval_results
from app.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

_CONVERSATIONAL_RE = re.compile(
    r"^\s*(?:"
    r"hi|hello|hey|yo|hola|sup|hii+|heyy+|namaste|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you(?:\s+doing)?|what'?s\s+up|"
    r"who\s+are\s+you|what\s+are\s+you|introduce\s+yourself|"
    r"about(?:\s+you|\s+yourself|\s+graphlens|\s+this\s+app)?|"
    r"what\s+can\s+you\s+do|how\s+do\s+you\s+work|help|"
    r"thanks|thank\s+you|thx|ty|ok(?:ay)?|cool|nice|great|awesome|"
    r"bye|goodbye|see\s+you|cya"
    r")[\s!.?,]*$",
    re.IGNORECASE,
)

_CONVERSATIONAL_SYSTEM_PROMPT = (
    "You are GraphLens, a friendly, concise multi-document Knowledge-Graph RAG assistant. "
    "You help users upload documents, build a connected knowledge graph across files, "
    "visualize reasoning paths, and answer questions strictly from those uploaded documents. "
    "Reply naturally and briefly to greetings, thanks, farewells, or questions about who you are "
    "and what you can do. Do not invent facts about any uploaded documents."
)


def is_conversational_message(text: str) -> bool:
    """Return True for simple greetings, thanks, farewells, or assistant-identity prompts."""
    return bool(_CONVERSATIONAL_RE.match(text.strip()))


class GraphLensPipeline:
    """Orchestrates document ingestion, persistent knowledge graph building, and hybrid RAG."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMClient | None = None,
        embedder: Embedder | None = None,
        db: Database | None = None,
        vector_store: VectorStore | None = None,
        graph_store: GraphStore | None = None,
    ) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.llm_client = llm_client or LLMClient(settings)
        self.embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model)
        self.db = db or Database(settings.sqlite_path)
        self.vector_store = vector_store or VectorStore(
            index_path=settings.faiss_index_path,
            meta_path=settings.faiss_meta_path,
            embedder=self.embedder,
        )
        self.graph_store = graph_store or self._build_graph_store(settings)
        self.entity_resolver = EntityResolver(
            embedder=self.embedder,
            llm_client=self.llm_client,
            fuzzy_threshold=settings.entity_fuzzy_threshold,
            embed_threshold=settings.entity_embed_threshold,
            tiebreak_low=settings.entity_tiebreak_low,
            tiebreak_high=settings.entity_tiebreak_high,
            enable_llm_tiebreak=settings.enable_llm_entity_tiebreak,
        )
        self.vector_store.load()
        if self.settings.enable_graph:
            self.graph_store.load()

    @staticmethod
    def _build_graph_store(settings: Settings) -> GraphStore:
        if settings.graph_backend == "networkx":
            return NetworkXGraphStore(settings.graph_path)
        logger.warning(
            "Unsupported GRAPH_BACKEND='%s'; falling back to NetworkX.",
            settings.graph_backend,
        )
        return NetworkXGraphStore(settings.graph_path)

    def ingest_file(self, raw_filename: str, content: bytes) -> tuple[dict[str, Any], list[TextChunk]]:
        """Validate, save, parse, chunk, and vector-index an uploaded file."""
        safe_name = sanitize_filename(raw_filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in self.settings.allowed_extensions:
            allowed = ", ".join(sorted(self.settings.allowed_extensions))
            raise ValueError(f"File type '{ext}' is not allowed. Supported: {allowed}.")
        if len(content) == 0:
            raise ValueError("Uploaded file is empty.")
        if len(content) > self.settings.max_upload_bytes:
            raise ValueError(f"File exceeds the {self.settings.max_upload_mb} MB upload limit.")

        dest = (self.settings.uploads_dir / safe_name).resolve()
        if self.settings.uploads_dir.resolve() not in dest.parents:
            raise ValueError("Invalid upload path.")
        dest.write_bytes(content)

        pages = load_document(dest, display_name=safe_name)
        chunks = chunk_pages(
            pages,
            chunk_size_tokens=self.settings.chunk_size_tokens,
            chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        if not chunks:
            raise ValueError(f"No readable text could be extracted from '{safe_name}'.")

        # Replace previous version cleanly across vector store and graph store.
        self.vector_store.remove_document(safe_name)
        self.vector_store.add_chunks(chunks)
        if self.settings.enable_graph:
            self.graph_store.remove_document(safe_name)

        graph_status = "queued" if self.settings.enable_graph else "disabled"
        doc_record = self.db.upsert_document(
            filename=safe_name,
            file_type=ext.lstrip("."),
            size_bytes=len(content),
            chunk_count=len(chunks),
            status="indexed",
            graph_status=graph_status,
        )
        self.db.replace_chunks(safe_name, chunks)
        logger.info("Indexed document '%s' (%d chunks, %d bytes)", safe_name, len(chunks), len(content))
        return doc_record, chunks

    async def extract_graph_for_document(
        self,
        filename: str,
        chunks: Sequence[TextChunk] | None = None,
        provider: str | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Extract triples for a document's chunks and merge them into the knowledge graph."""
        if not self.settings.enable_graph:
            self.db.update_document_graph_status(filename, "disabled")
            return {"filename": filename, "graph_status": "disabled", "entities": 0, "relations": 0}

        doc_chunks = list(chunks) if chunks is not None else self.db.get_chunks(filename)
        if not doc_chunks:
            self.db.update_document_graph_status(filename, "done", entity_count=0, relation_count=0)
            return {"filename": filename, "graph_status": "done", "entities": 0, "relations": 0}

        total_chunks = len(doc_chunks)
        self.db.update_document_graph_status(
            filename,
            "extracting",
            done_chunks=0,
            total_chunks=total_chunks,
        )
        started_at = time.perf_counter()
        completed_chunks = 0
        try:
            all_triples = []
            resolved_provider = (provider or self.settings.default_llm_provider).strip().lower()

            async def _extract_one(idx: int, chunk: TextChunk):
                nonlocal completed_chunks
                if self.db.get_document(filename) is None:
                    return None
                logger.info(
                    "Extracting graph chunk %d/%d for '%s' (%s)",
                    idx,
                    total_chunks,
                    filename,
                    chunk.chunk_id,
                )
                triples = await extract_triples_from_chunk(
                    llm_client=self.llm_client,
                    chunk=chunk,
                    max_triples=self.settings.max_triples_per_chunk,
                    provider=resolved_provider,
                    model=model_name,
                    api_key=api_key,
                )
                completed_chunks += 1
                self.db.update_document_graph_status(
                    filename,
                    "extracting",
                    done_chunks=completed_chunks,
                    total_chunks=total_chunks,
                )
                return triples

            if resolved_provider == "gemini" and total_chunks > 1:
                # Cloud API handles bounded concurrency smoothly.
                sem = asyncio.Semaphore(max(1, self.settings.llm_max_concurrency))

                async def _bounded(idx: int, chunk: TextChunk):
                    async with sem:
                        return await _extract_one(idx, chunk)

                batch_results = await asyncio.gather(
                    *[_bounded(i, ch) for i, ch in enumerate(doc_chunks, start=1)]
                )
                for res in batch_results:
                    if res is None:
                        logger.info("Document '%s' was deleted mid-extraction; stopping.", filename)
                        return {"filename": filename, "graph_status": "cancelled", "entities": 0, "relations": 0}
                    all_triples.extend(res)
            else:
                # Local Ollama performs best sequentially without GPU queue contention.
                for idx, chunk in enumerate(doc_chunks, start=1):
                    res = await _extract_one(idx, chunk)
                    if res is None:
                        logger.info("Document '%s' was deleted mid-extraction; stopping.", filename)
                        return {"filename": filename, "graph_status": "cancelled", "entities": 0, "relations": 0}
                    all_triples.extend(res)

            if self.db.get_document(filename) is None:
                logger.info("Document '%s' was deleted before saving graph; skipping.", filename)
                return {"filename": filename, "graph_status": "cancelled", "entities": 0, "relations": 0}

            # Phase 7: multimodal table facts & embedded image captioning/metadata
            mm_summary: str | None = None
            file_path = (self.settings.uploads_dir / filename).resolve()
            if self.settings.enable_multimodal and file_path.exists():
                table_triples = extract_table_triples(file_path, display_name=filename)
                all_triples.extend(table_triples)
                images = extract_images_from_document(
                    file_path, display_name=filename, images_dir=self.settings.images_dir
                )
                if images:
                    image_pages = await caption_extracted_images(
                        images,
                        llm_client=self.llm_client,
                        provider=provider,
                        model=model_name,
                        api_key=api_key,
                    )
                    image_chunks = chunk_pages(
                        image_pages,
                        chunk_size_tokens=self.settings.chunk_size_tokens,
                        chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
                    )
                    if image_chunks:
                        self.vector_store.add_chunks(image_chunks)
                        existing_chunks = self.db.get_chunks(filename)
                        self.db.replace_chunks(filename, [*existing_chunks, *image_chunks])
                        # Skip LLM extraction on metadata-only placeholder image chunks.
                        captioned_texts = {
                            p.text.strip()
                            for p in image_pages
                            if p.metadata.get("caption_mode") == "vision"
                        }
                        for ic in image_chunks:
                            if not any(ic.text.strip() in ct or ct in ic.text.strip() for ct in captioned_texts):
                                continue
                            img_triples = await extract_triples_from_chunk(
                                llm_client=self.llm_client,
                                chunk=ic,
                                max_triples=8,
                                provider=resolved_provider,
                                model=model_name,
                                api_key=api_key,
                            )
                            all_triples.extend(img_triples)
                captioned = sum(1 for im in images if im.caption_mode == "vision")
                meta_only = len(images) - captioned
                mm_parts = []
                if table_triples:
                    mm_parts.append(f"{len(table_triples)} table facts")
                if images:
                    mm_parts.append(f"{len(images)} images ({captioned} captioned, {meta_only} metadata-only)")
                if mm_parts:
                    mm_summary = ", ".join(mm_parts)
                    logger.info("Multimodal summary for '%s': %s", filename, mm_summary)

            # Replace existing graph facts for this doc before inserting refreshed triples.
            if self.db.get_document(filename) is None:
                return {"filename": filename, "graph_status": "cancelled", "entities": 0, "relations": 0}
            all_triples = deduplicate_triples(all_triples)
            self.graph_store.remove_document(filename)
            entities_touched, relations_added = await self.graph_store.add_triples(
                all_triples,
                resolver=self.entity_resolver,
                provider=provider,
                model=model_name,
                api_key=api_key,
            )
            prov_rows = [
                {
                    "page": t.provenance.page,
                    "chunk_id": t.provenance.chunk_id,
                    "subject": t.subject_name,
                    "predicate": t.predicate,
                    "object": t.object_name,
                    "snippet": t.provenance.snippet,
                    "confidence": t.provenance.confidence,
                }
                for t in all_triples
            ]
            self.db.replace_provenance(filename, prov_rows)
            if mm_summary:
                doc_existing = self.db.get_document(filename)
                if doc_existing:
                    self.db.upsert_document(
                        filename=filename,
                        file_type=doc_existing["file_type"],
                        size_bytes=doc_existing["size_bytes"],
                        chunk_count=len(self.db.get_chunks(filename)),
                        status=doc_existing["status"],
                        graph_status="done",
                        multimodal_summary=mm_summary,
                    )
            self.db.update_document_graph_status(
                filename,
                "done",
                entity_count=entities_touched,
                relation_count=relations_added,
                done_chunks=total_chunks,
                total_chunks=total_chunks,
            )
            elapsed_s = time.perf_counter() - started_at
            logger.info(
                "Graph extraction done for '%s' in %.1fs: %d triples, %d entities touched, %d relations added",
                filename,
                elapsed_s,
                len(all_triples),
                entities_touched,
                relations_added,
            )
            return {
                "filename": filename,
                "graph_status": "done",
                "triples": len(all_triples),
                "entities": entities_touched,
                "relations": relations_added,
            }
        except Exception as exc:
            logger.exception("Graph extraction failed for '%s'", filename)
            self.db.update_document_graph_status(filename, "failed", error=str(exc))
            return {"filename": filename, "graph_status": "failed", "error": str(exc)}

    async def rebuild_graph(
        self,
        provider: str | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Clear and rebuild the entire knowledge graph from persisted document chunks."""
        if not self.settings.enable_graph:
            return {"status": "disabled", "documents_processed": 0}
        self.graph_store.clear()
        self.db.clear_all_provenance()
        docs = self.db.list_documents()
        results = []
        for doc in docs:
            fname = doc["filename"]
            res = await self.extract_graph_for_document(
                fname,
                provider=provider,
                model_name=model_name,
                api_key=api_key,
            )
            results.append(res)
        return {"status": "done", "documents_processed": len(results), "results": results, "stats": self.graph_store.stats()}

    def delete_document(self, filename: str) -> bool:
        """Delete a document from disk (plus extracted images), SQLite, FAISS, and GraphStore."""
        safe_name = sanitize_filename(filename)
        existed = self.db.delete_document(safe_name)
        removed_vectors = self.vector_store.remove_document(safe_name)
        if self.settings.enable_graph:
            self.graph_store.remove_document(safe_name)

        removed_file = False
        file_path = (self.settings.uploads_dir / safe_name).resolve()
        if file_path.exists() and self.settings.uploads_dir.resolve() in file_path.parents:
            try:
                file_path.unlink()
                removed_file = True
            except OSError as exc:
                logger.warning("Could not remove upload file '%s': %s", safe_name, exc)

        # Clean up any extracted multimodal images for this document.
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(safe_name).stem)[:60] or "doc"
        img_dir = (self.settings.images_dir / stem).resolve()
        if img_dir.exists() and self.settings.images_dir.resolve() in img_dir.parents:
            shutil.rmtree(img_dir, ignore_errors=True)

        return existed or removed_vectors > 0 or removed_file

    def reindex_vectors(self) -> dict[str, Any]:
        """Rebuild the FAISS index from persisted SQLite chunks."""
        chunks: list[TextChunk] = self.db.get_chunks()
        metadata = [
            {
                "chunk_id": c.chunk_id,
                "filename": c.filename,
                "page": c.page,
                "page_label": c.page_label,
                "text": c.text,
                "token_count": c.token_count,
                "source_kind": c.source_kind,
            }
            for c in chunks
        ]
        self.vector_store.rebuild_from_metadata(metadata)
        return {"reindexed_chunks": len(chunks), "document_count": self.db.document_count()}

    def _chunk_lookup(self) -> dict[str, dict[str, Any]]:
        return {
            c.chunk_id: {
                "chunk_id": c.chunk_id,
                "filename": c.filename,
                "page": c.page,
                "page_label": c.page_label,
                "text": c.text,
                "source_kind": c.source_kind,
            }
            for c in self.db.get_chunks()
        }

    def _ensure_conversation(self, conversation_id: str | None, question: str) -> tuple[str, list[dict[str, Any]]]:
        if conversation_id:
            existing = self.db.get_conversation(conversation_id)
            if existing:
                return conversation_id, existing.get("messages", [])
        title = question.strip()[:60] or "New conversation"
        created = self.db.create_conversation(title=title, conversation_id=conversation_id)
        return str(created["id"]), []

    async def ask_stream(
        self,
        question: str,
        provider: str | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
        retrieval_mode: str | None = None,
        conversation_id: str | None = None,
        k: int | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield SSE (event_name, payload) tuples for a hybrid GraphRAG answer."""
        clean_q = question.strip()
        if not clean_q:
            yield "error", {"message": "Question cannot be empty."}
            return

        requested_mode = (retrieval_mode or self.settings.default_retrieval_mode).lower()
        if requested_mode not in {"vector", "graph", "hybrid"}:
            requested_mode = "hybrid"
        effective_mode = requested_mode if self.settings.enable_graph else "vector"

        resolved_provider = (provider or self.settings.default_llm_provider).lower()
        resolved_model = model_name or (
            self.settings.gemini_model
            if resolved_provider == "gemini"
            else self.settings.ollama_model
        )

        # Let the model answer simple greetings / identity / about prompts naturally.
        if is_conversational_message(clean_q):
            conv_id, _ = self._ensure_conversation(conversation_id, clean_q)
            doc_count = self.db.document_count()
            yield "conversation_meta", {
                "conversation_id": conv_id,
                "retrieval_mode": "chat",
                "requested_mode": requested_mode,
                "enable_graph": self.settings.enable_graph,
                "provider": resolved_provider,
                "model": resolved_model,
            }
            yield "sources", {"sources": []}
            yield "graph_evidence", {"facts": [], "paths": [], "entities": [], "fallback_note": None}
            self.db.add_message(
                conversation_id=conv_id,
                role="user",
                content=clean_q,
                retrieval_mode="chat",
            )
            prompt = (
                f"Currently indexed documents: {doc_count}.\n"
                f"User message: {clean_q}"
            )
            collected: list[str] = []
            try:
                async for token in self.llm_client.stream(
                    prompt=prompt,
                    system=_CONVERSATIONAL_SYSTEM_PROMPT,
                    provider=resolved_provider,
                    model=model_name,
                    api_key=api_key,
                    temperature=0.4,
                ):
                    collected.append(token)
                    yield "token", {"token": token}
            except LLMError as exc:
                yield "error", {"message": str(exc)}
                return
            full_answer = "".join(collected).strip()
            self.db.add_message(
                conversation_id=conv_id,
                role="assistant",
                content=full_answer,
                sources=[],
                graph_evidence={},
                retrieval_mode="chat",
                provider=resolved_provider,
                model=resolved_model,
            )
            yield "complete", {
                "conversation_id": conv_id,
                "answer": full_answer,
                "retrieval_mode": "chat",
                "source_count": 0,
                "fact_count": 0,
                "fallback_note": None,
            }
            return

        # Zero-document guard: never call any LLM if no documents are indexed.
        if self.db.document_count() == 0 or self.vector_store.count == 0:
            yield "no_documents", {
                "message": "Please upload a document first before asking questions."
            }
            return

        conv_id, history = self._ensure_conversation(conversation_id, clean_q)

        yield "conversation_meta", {
            "conversation_id": conv_id,
            "retrieval_mode": effective_mode,
            "requested_mode": requested_mode,
            "enable_graph": self.settings.enable_graph,
            "provider": resolved_provider,
            "model": resolved_model,
        }

        top_k = k or self.settings.vector_top_k
        vector_hits = self.vector_store.search(clean_q, k=top_k) if effective_mode in {"vector", "hybrid"} else []

        graph_ctx: dict[str, Any] = {
            "seed_entities": [],
            "entities": [],
            "highlight_node_ids": [],
            "highlight_edge_ids": [],
            "facts": [],
            "paths": [],
            "fallback_note": None,
        }

        fallback_note: str | None = None
        if not self.settings.enable_graph:
            fallback_note = "Graph retrieval is disabled (ENABLE_GRAPH=false); using vector retrieval."
        elif effective_mode in {"graph", "hybrid"}:
            graph_ctx = await retrieve_graph_context(
                question=clean_q,
                graph_store=self.graph_store,
                llm_client=self.llm_client,
                embedder=self.embedder,
                max_hops=self.settings.graph_max_hops,
                max_nodes=self.settings.graph_max_nodes,
                provider=resolved_provider,
                model=model_name,
                api_key=api_key,
            )
            if not graph_ctx["facts"]:
                fallback_note = graph_ctx.get("fallback_note") or "No relevant graph facts found; fell back to vector retrieval."
                if effective_mode == "graph":
                    vector_hits = self.vector_store.search(clean_q, k=top_k)
                    effective_mode = "vector"

        chunk_lookup = self._chunk_lookup()
        sources, selected_facts = fuse_retrieval_results(
            vector_hits=vector_hits,
            graph_facts=graph_ctx.get("facts", []),
            chunk_lookup=chunk_lookup,
            mode="hybrid" if (effective_mode == "hybrid" or fallback_note) else effective_mode,
            rrf_k=self.settings.rrf_k,
            token_budget=self.settings.context_token_budget,
        )

        graph_evidence = {
            "seed_entities": graph_ctx.get("seed_entities", []),
            "entities": graph_ctx.get("entities", []),
            "highlight_node_ids": graph_ctx.get("highlight_node_ids", []),
            "highlight_edge_ids": graph_ctx.get("highlight_edge_ids", []),
            "facts": selected_facts,
            "paths": graph_ctx.get("paths", []),
            "fallback_note": fallback_note,
        }

        yield "sources", {"sources": sources}
        yield "graph_evidence", graph_evidence

        self.db.add_message(
            conversation_id=conv_id,
            role="user",
            content=clean_q,
            retrieval_mode=effective_mode,
        )

        # Strict grounding guard: if neither graph traversal nor vector search cleared the
        # relevance threshold, refuse cleanly without calling the LLM or leaking prior turns.
        # Exception: broad summary prompts ("summarize", "overview", "explain this document").
        if not sources and not selected_facts:
            q_low = clean_q.lower()
            is_summary_request = any(
                cue in q_low
                for cue in (
                    "summarize",
                    "summary",
                    "overview",
                    "explain this document",
                    "explain the document",
                    "explain the project",
                    "what is in these",
                    "what are these documents",
                )
            )
            if is_summary_request and vector_hits:
                sources, selected_facts = fuse_retrieval_results(
                    vector_hits=vector_hits[:3],
                    graph_facts=[],
                    chunk_lookup=chunk_lookup,
                    mode="vector",
                    rrf_k=self.settings.rrf_k,
                    token_budget=self.settings.context_token_budget,
                    min_vector_score=0.0,
                )
            else:
                refusal = "This is not mentioned in your uploaded documents."
                yield "token", {"token": refusal}
                self.db.add_message(
                    conversation_id=conv_id,
                    role="assistant",
                    content=refusal,
                    sources=[],
                    graph_evidence=graph_evidence,
                    retrieval_mode=effective_mode,
                    provider=resolved_provider,
                    model=resolved_model,
                )
                yield "complete", {
                    "conversation_id": conv_id,
                    "answer": refusal,
                    "retrieval_mode": effective_mode,
                    "source_count": 0,
                    "fact_count": 0,
                    "fallback_note": fallback_note,
                }
                return

        collected: list[str] = []
        try:
            async for token in stream_answer(
                llm_client=self.llm_client,
                question=clean_q,
                sources=sources,
                graph_facts=selected_facts,
                reasoning_paths=graph_ctx.get("paths", []),
                history=history,
                provider=resolved_provider,
                model=model_name,
                api_key=api_key,
            ):
                collected.append(token)
                yield "token", {"token": token}
        except LLMError as exc:
            yield "error", {"message": str(exc)}
            return

        full_answer = "".join(collected).strip()
        self.db.add_message(
            conversation_id=conv_id,
            role="assistant",
            content=full_answer,
            sources=sources,
            graph_evidence=graph_evidence,
            retrieval_mode=effective_mode,
            provider=resolved_provider,
            model=resolved_model,
        )
        yield "complete", {
            "conversation_id": conv_id,
            "answer": full_answer,
            "retrieval_mode": effective_mode,
            "source_count": len(sources),
            "fact_count": len(selected_facts),
            "fallback_note": fallback_note,
        }

    async def refresh_suggested_questions(
        self,
        provider: str | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate and store document-aware suggested questions."""
        chunks = self.db.get_chunks()
        if not chunks:
            self.db.save_suggested_questions([])
            return []
        snippets = [{"filename": c.filename, "text": c.text} for c in chunks[:8]]
        entity_names = [e.name for e in self.graph_store.list_entities()[:20]] if self.settings.enable_graph else []
        items = await generate_suggested_questions(
            llm_client=self.llm_client,
            doc_snippets=snippets,
            entity_names=entity_names,
            provider=provider,
            model=model_name,
            api_key=api_key,
        )
        self.db.save_suggested_questions(items)
        return self.db.get_suggested_questions()
