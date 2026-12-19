"""Environment-based configuration for GraphLens."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_list(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return list(default)
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or list(default)


def _resolve_path(raw: str, default: Path) -> Path:
    path = Path(raw) if raw else default
    if not path.is_absolute():
        return (BASE_DIR / path).resolve()
    return path.resolve()


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    # Server
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")
    max_upload_mb: int = Field(default=25)

    # Storage paths
    data_dir: Path = Field(default_factory=lambda: BASE_DIR / "data")
    sqlite_path: Path = Field(default_factory=lambda: BASE_DIR / "data" / "graphlens.db")
    faiss_index_path: Path = Field(default_factory=lambda: BASE_DIR / "data" / "faiss.index")
    faiss_meta_path: Path = Field(default_factory=lambda: BASE_DIR / "data" / "faiss_meta.json")
    graph_path: Path = Field(default_factory=lambda: BASE_DIR / "data" / "graph.json")
    uploads_dir: Path = Field(default_factory=lambda: BASE_DIR / "data" / "uploads")
    images_dir: Path = Field(default_factory=lambda: BASE_DIR / "data" / "images")

    # Feature flags
    enable_graph: bool = Field(default=True)
    graph_backend: str = Field(default="networkx")
    enable_multimodal: bool = Field(default=True)
    enable_vision_captioning: bool = Field(default=True)
    enable_llm_entity_tiebreak: bool = Field(default=False)

    # Embeddings & chunking
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    chunk_size_tokens: int = Field(default=500)
    chunk_overlap_tokens: int = Field(default=80)

    # Retrieval
    default_retrieval_mode: str = Field(default="hybrid")
    vector_top_k: int = Field(default=6)
    graph_max_hops: int = Field(default=2)
    graph_max_nodes: int = Field(default=40)
    context_token_budget: int = Field(default=2200)
    rrf_k: int = Field(default=60)

    # Entity resolution
    entity_fuzzy_threshold: float = Field(default=88.0)
    entity_embed_threshold: float = Field(default=0.86)
    entity_tiebreak_low: float = Field(default=0.72)
    entity_tiebreak_high: float = Field(default=0.86)

    # Extraction & LLM runtime
    max_triples_per_chunk: int = Field(default=15)
    llm_max_concurrency: int = Field(default=3)
    llm_request_timeout: float = Field(default=60.0)
    llm_max_retries: int = Field(default=3)

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.2")
    ollama_vision_model: str = Field(default="")

    # Gemini (BYOK via UI; env key optional for CLI/eval)
    gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_fallback_models: list[str] = Field(
        default_factory=lambda: [
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-1.5-flash",
        ]
    )
    default_llm_provider: str = Field(default="ollama")

    # Allowed upload extensions
    allowed_extensions: frozenset[str] = Field(
        default_factory=lambda: frozenset(
            {".pdf", ".docx", ".pptx", ".txt", ".md", ".csv", ".xlsx", ".html", ".htm", ".json"}
        )
    )

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required runtime directories if missing."""
        for directory in (
            self.data_dir,
            self.sqlite_path.parent,
            self.faiss_index_path.parent,
            self.faiss_meta_path.parent,
            self.graph_path.parent,
            self.uploads_dir,
            self.images_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """Build Settings from the current environment."""
    data_dir = _resolve_path(os.getenv("DATA_DIR", ""), BASE_DIR / "data")
    return Settings(
        app_host=os.getenv("APP_HOST", "0.0.0.0"),
        app_port=int(os.getenv("APP_PORT", "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "25")),
        data_dir=data_dir,
        sqlite_path=_resolve_path(os.getenv("SQLITE_PATH", ""), data_dir / "graphlens.db"),
        faiss_index_path=_resolve_path(os.getenv("FAISS_INDEX_PATH", ""), data_dir / "faiss.index"),
        faiss_meta_path=_resolve_path(
            os.getenv("FAISS_META_PATH", ""), data_dir / "faiss_meta.json"
        ),
        graph_path=_resolve_path(os.getenv("GRAPH_PATH", ""), data_dir / "graph.json"),
        uploads_dir=_resolve_path(os.getenv("UPLOADS_DIR", ""), data_dir / "uploads"),
        images_dir=_resolve_path(os.getenv("IMAGES_DIR", ""), data_dir / "images"),
        enable_graph=_parse_bool(os.getenv("ENABLE_GRAPH"), True),
        graph_backend=os.getenv("GRAPH_BACKEND", "networkx").strip().lower(),
        enable_multimodal=_parse_bool(os.getenv("ENABLE_MULTIMODAL"), True),
        enable_vision_captioning=_parse_bool(os.getenv("ENABLE_VISION_CAPTIONING"), True),
        enable_llm_entity_tiebreak=_parse_bool(os.getenv("ENABLE_LLM_ENTITY_TIEBREAK"), False),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        chunk_size_tokens=int(os.getenv("CHUNK_SIZE_TOKENS", "500")),
        chunk_overlap_tokens=int(os.getenv("CHUNK_OVERLAP_TOKENS", "80")),
        default_retrieval_mode=os.getenv("DEFAULT_RETRIEVAL_MODE", "hybrid").strip().lower(),
        vector_top_k=int(os.getenv("VECTOR_TOP_K", "6")),
        graph_max_hops=int(os.getenv("GRAPH_MAX_HOPS", "2")),
        graph_max_nodes=int(os.getenv("GRAPH_MAX_NODES", "40")),
        context_token_budget=int(os.getenv("CONTEXT_TOKEN_BUDGET", "2200")),
        rrf_k=int(os.getenv("RRF_K", "60")),
        entity_fuzzy_threshold=float(os.getenv("ENTITY_FUZZY_THRESHOLD", "88.0")),
        entity_embed_threshold=float(os.getenv("ENTITY_EMBED_THRESHOLD", "0.86")),
        entity_tiebreak_low=float(os.getenv("ENTITY_TIEBREAK_LOW", "0.72")),
        entity_tiebreak_high=float(os.getenv("ENTITY_TIEBREAK_HIGH", "0.86")),
        max_triples_per_chunk=int(os.getenv("MAX_TRIPLES_PER_CHUNK", "15")),
        llm_max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY", "3")),
        llm_request_timeout=float(os.getenv("LLM_REQUEST_TIMEOUT", "60.0")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
        ollama_vision_model=os.getenv("OLLAMA_VISION_MODEL", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        gemini_fallback_models=_parse_list(
            os.getenv("GEMINI_FALLBACK_MODELS"),
            ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash"],
        ),
        default_llm_provider=os.getenv("DEFAULT_LLM_PROVIDER", "ollama").strip().lower(),
    )
