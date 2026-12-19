"""FastAPI application entrypoint for GraphLens."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import BASE_DIR, Settings, load_settings
from app.llm_client import LLMClient
from app.pipeline import GraphLensPipeline

settings = load_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """Request body for streaming question answering."""

    question: str = Field(..., min_length=1)
    provider: str | None = None
    model_name: str | None = None
    api_key: str | None = None
    retrieval_mode: str | None = None
    conversation_id: str | None = None
    k: int | None = Field(default=None, ge=1, le=20)


class ProviderOverrides(BaseModel):
    """Optional provider/model/BYOK overrides for background or helper actions."""

    provider: str | None = None
    model_name: str | None = None
    api_key: str | None = None


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    app_settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    pipeline: GraphLensPipeline | None = None,
) -> FastAPI:
    """Create and configure the GraphLens FastAPI application."""
    cfg = app_settings or load_settings()
    cfg.ensure_directories()
    client = llm_client or (pipeline.llm_client if pipeline else LLMClient(cfg))
    app_pipeline = pipeline or GraphLensPipeline(settings=cfg, llm_client=client)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        stale = app_pipeline.db.reset_stale_graph_statuses()
        if stale:
            logger.info("Reset %d stale extracting/queued document status(es) after restart.", stale)
        gstats = app_pipeline.graph_store.stats() if cfg.enable_graph else {"nodes": 0, "edges": 0}
        logger.info(
            "GraphLens starting (graph_enabled=%s, backend=%s, docs=%d, chunks=%d, nodes=%d, edges=%d)",
            cfg.enable_graph,
            cfg.graph_backend,
            app_pipeline.db.document_count(),
            app_pipeline.vector_store.count,
            gstats["nodes"],
            gstats["edges"],
        )
        preload_fn = getattr(app_pipeline.embedder, "preload", None)
        if callable(preload_fn):
            asyncio.create_task(asyncio.to_thread(preload_fn))
        yield
        logger.info("GraphLens shutting down")

    application = FastAPI(
        title="GraphLens",
        description="Multi-document Knowledge-Graph RAG (GraphRAG) application",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.llm_client = client
    application.state.pipeline = app_pipeline

    @application.get("/health")
    async def health(x_gemini_api_key: str | None = Header(default=None)) -> JSONResponse:
        ollama_status = await client.check_ollama_health()
        gstats = app_pipeline.graph_store.stats() if cfg.enable_graph else {"nodes": 0, "edges": 0}
        return JSONResponse(
            {
                "status": "ok",
                "enable_graph": cfg.enable_graph,
                "graph_backend": cfg.graph_backend,
                "enable_multimodal": cfg.enable_multimodal,
                "documents_indexed": app_pipeline.db.document_count(),
                "chunks_indexed": app_pipeline.vector_store.count,
                "graph_nodes": gstats["nodes"],
                "graph_edges": gstats["edges"],
                "ollama": {
                    "reachable": ollama_status.reachable,
                    "base_url": ollama_status.base_url,
                    "model": ollama_status.configured_model,
                    "model_available": ollama_status.model_available,
                    "vision_model": ollama_status.vision_model,
                },
                "gemini": {
                    "key_configured": client.has_gemini_key(x_gemini_api_key),
                    "default_model": cfg.gemini_model,
                    "fallback_models": cfg.gemini_fallback_models,
                },
            }
        )

    @application.get("/ai-engine")
    async def ai_engine(x_gemini_api_key: str | None = Header(default=None)) -> JSONResponse:
        ollama_status = await client.check_ollama_health()
        return JSONResponse(
            {
                "default_provider": cfg.default_llm_provider,
                "default_retrieval_mode": cfg.default_retrieval_mode if cfg.enable_graph else "vector",
                "enable_graph": cfg.enable_graph,
                "embedding_model": cfg.embedding_model,
                "providers": {
                    "ollama": {
                        "label": "Ollama (Local)",
                        "reachable": ollama_status.reachable,
                        "default_model": cfg.ollama_model,
                        "installed_models": ollama_status.installed_models,
                        "vision_model": ollama_status.vision_model,
                        "requires_key": False,
                    },
                    "gemini": {
                        "label": "Google Gemini (Cloud BYOK)",
                        "key_configured": client.has_gemini_key(x_gemini_api_key),
                        "default_model": cfg.gemini_model,
                        "fallback_models": cfg.gemini_fallback_models,
                        "requires_key": True,
                    },
                },
            }
        )

    @application.post("/upload")
    async def upload_document(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        provider: str | None = Form(default=None),
        model_name: str | None = Form(default=None),
        api_key: str | None = Form(default=None),
    ) -> JSONResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename.")
        content = await file.read()
        try:
            doc, chunks = await asyncio.to_thread(app_pipeline.ingest_file, file.filename, content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error ingesting uploaded file")
            raise HTTPException(status_code=500, detail=f"Failed to index file: {exc}") from exc

        if cfg.enable_graph:
            background_tasks.add_task(
                app_pipeline.extract_graph_for_document,
                doc["filename"],
                chunks,
                provider,
                model_name,
                api_key,
            )

        return JSONResponse(
            {
                "document": doc,
                "message": f"Indexed '{doc['filename']}'.",
                "graph_extraction": "queued" if cfg.enable_graph else "disabled",
            }
        )

    @application.post("/upload/batch")
    async def upload_documents_batch(
        background_tasks: BackgroundTasks,
        files: list[UploadFile] = File(...),
        provider: str | None = Form(default=None),
        model_name: str | None = Form(default=None),
        api_key: str | None = Form(default=None),
    ) -> JSONResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")

        indexed_docs: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for upload in files:
            fname = upload.filename or "unnamed"
            if not upload.filename:
                errors.append({"filename": fname, "error": "Missing filename."})
                continue
            content = await upload.read()
            try:
                doc, chunks = await asyncio.to_thread(app_pipeline.ingest_file, upload.filename, content)
                indexed_docs.append(doc)
                if cfg.enable_graph:
                    # BackgroundTasks execute sequentially so local Ollama isn't overloaded.
                    background_tasks.add_task(
                        app_pipeline.extract_graph_for_document,
                        doc["filename"],
                        chunks,
                        provider,
                        model_name,
                        api_key,
                    )
            except ValueError as exc:
                errors.append({"filename": fname, "error": str(exc)})
            except Exception as exc:
                logger.exception("Unexpected error ingesting '%s'", fname)
                errors.append({"filename": fname, "error": f"Failed to index file: {exc}"})

        if not indexed_docs and errors:
            raise HTTPException(
                status_code=400,
                detail="; ".join(f"{e['filename']}: {e['error']}" for e in errors),
            )

        return JSONResponse(
            {
                "documents": indexed_docs,
                "errors": errors,
                "message": f"Indexed {len(indexed_docs)} of {len(files)} file(s).",
                "graph_extraction": "queued" if cfg.enable_graph else "disabled",
            }
        )

    @application.get("/documents")
    async def list_documents() -> JSONResponse:
        return JSONResponse({"documents": app_pipeline.db.list_documents()})

    @application.delete("/documents/{filename}")
    async def delete_document(filename: str) -> JSONResponse:
        try:
            deleted = await asyncio.to_thread(app_pipeline.delete_document, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
        return JSONResponse({"deleted": filename})

    @application.post("/reindex")
    async def reindex() -> JSONResponse:
        result = await asyncio.to_thread(app_pipeline.reindex_vectors)
        return JSONResponse(result)

    @application.post("/ask")
    async def ask(payload: AskRequest) -> StreamingResponse:
        async def event_generator():
            async for event_name, data in app_pipeline.ask_stream(
                question=payload.question,
                provider=payload.provider,
                model_name=payload.model_name,
                api_key=payload.api_key,
                retrieval_mode=payload.retrieval_mode,
                conversation_id=payload.conversation_id,
                k=payload.k,
            ):
                yield _format_sse(event_name, data)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ── Knowledge Graph endpoints ────────────────────────────────────────

    @application.get("/graph")
    async def get_graph(
        document: str | None = Query(default=None),
        types: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> JSONResponse:
        if not cfg.enable_graph:
            return JSONResponse({"nodes": [], "edges": [], "stats": {"nodes": 0, "edges": 0, "enabled": False}})
        type_list = [t.strip() for t in types.split(",") if t.strip()] if types else None
        payload = app_pipeline.graph_store.export_subgraph(
            doc_filter=document or None,
            entity_types=type_list,
            search=search or None,
            limit=limit,
        )
        return JSONResponse(payload)

    @application.get("/graph/entity/{entity_id:path}")
    async def get_graph_entity(entity_id: str) -> JSONResponse:
        if not cfg.enable_graph:
            raise HTTPException(status_code=404, detail="Knowledge graph is disabled.")
        entity = app_pipeline.graph_store.get_entity(entity_id)
        if not entity:
            raise HTTPException(status_code=404, detail=f"Entity '{entity_id}' not found.")
        return JSONResponse(entity)

    @application.get("/graph/status")
    async def get_graph_status() -> JSONResponse:
        docs = app_pipeline.db.list_documents()
        statuses: dict[str, int] = {}
        for d in docs:
            gs = str(d.get("graph_status", "queued"))
            statuses[gs] = statuses.get(gs, 0) + 1
        stats = app_pipeline.graph_store.stats() if cfg.enable_graph else {"nodes": 0, "edges": 0, "entity_types": {}, "documents": []}
        return JSONResponse(
            {
                "enable_graph": cfg.enable_graph,
                "backend": cfg.graph_backend,
                "document_statuses": statuses,
                "stats": stats,
            }
        )

    @application.post("/graph/rebuild")
    async def rebuild_graph(payload: ProviderOverrides | None = None) -> JSONResponse:
        req = payload or ProviderOverrides()
        result = await app_pipeline.rebuild_graph(
            provider=req.provider,
            model_name=req.model_name,
            api_key=req.api_key,
        )
        return JSONResponse(result)

    # ── Conversations & Suggestions ──────────────────────────────────────

    @application.get("/conversations")
    async def list_conversations() -> JSONResponse:
        return JSONResponse({"conversations": app_pipeline.db.list_conversations()})

    @application.get("/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str) -> JSONResponse:
        conv = app_pipeline.db.get_conversation(conversation_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return JSONResponse(conv)

    @application.delete("/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str) -> JSONResponse:
        deleted = app_pipeline.db.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return JSONResponse({"deleted": conversation_id})

    @application.get("/suggested-questions")
    async def get_suggested_questions() -> JSONResponse:
        return JSONResponse({"questions": app_pipeline.db.get_suggested_questions()})

    @application.post("/suggested-questions")
    async def regenerate_suggested_questions(
        payload: ProviderOverrides | None = None,
    ) -> JSONResponse:
        req = payload or ProviderOverrides()
        questions = await app_pipeline.refresh_suggested_questions(
            provider=req.provider,
            model_name=req.model_name,
            api_key=req.api_key,
        )
        return JSONResponse({"questions": questions})

    frontend_dir = Path(BASE_DIR) / "frontend"
    if frontend_dir.exists():
        application.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @application.get("/")
        async def serve_index():
            return FileResponse(
                str(frontend_dir / "index.html"),
                headers={"Cache-Control": "no-store"},
            )

    return application


app = create_app()
