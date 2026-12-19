"""SQLite persistence for documents, chunks, conversations, messages, and graph provenance."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.ingestion.chunking import TextChunk


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """Thread-safe SQLite repository for GraphLens metadata and chat history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    filename TEXT PRIMARY KEY,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'queued',
                    graph_status TEXT NOT NULL DEFAULT 'queued',
                    graph_error TEXT,
                    graph_done_chunks INTEGER NOT NULL DEFAULT 0,
                    graph_total_chunks INTEGER NOT NULL DEFAULT 0,
                    entity_count INTEGER NOT NULL DEFAULT 0,
                    relation_count INTEGER NOT NULL DEFAULT 0,
                    multimodal_summary TEXT,
                    uploaded_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    page_label TEXT NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    source_kind TEXT NOT NULL DEFAULT 'text',
                    FOREIGN KEY (filename) REFERENCES documents(filename) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_filename ON chunks(filename);

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    graph_evidence_json TEXT NOT NULL DEFAULT '{}',
                    retrieval_mode TEXT,
                    provider TEXT,
                    model TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);

                CREATE TABLE IF NOT EXISTS graph_provenance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    chunk_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    snippet TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (filename) REFERENCES documents(filename) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_prov_filename ON graph_provenance(filename);

                CREATE TABLE IF NOT EXISTS suggested_questions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    source_docs_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe migration for existing SQLite databases created before progress columns existed.
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "graph_done_chunks" not in existing_cols:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN graph_done_chunks INTEGER NOT NULL DEFAULT 0"
                )
            if "graph_total_chunks" not in existing_cols:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN graph_total_chunks INTEGER NOT NULL DEFAULT 0"
                )

    # ── Documents & Chunks ───────────────────────────────────────────────

    def upsert_document(
        self,
        filename: str,
        file_type: str,
        size_bytes: int,
        chunk_count: int = 0,
        status: str = "indexed",
        graph_status: str = "queued",
        multimodal_summary: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    filename, file_type, size_bytes, chunk_count, status,
                    graph_status, graph_error, entity_count, relation_count,
                    multimodal_summary, uploaded_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, 0, 0, ?, ?, ?)
                ON CONFLICT(filename) DO UPDATE SET
                    file_type=excluded.file_type,
                    size_bytes=excluded.size_bytes,
                    chunk_count=excluded.chunk_count,
                    status=excluded.status,
                    graph_status=excluded.graph_status,
                    graph_error=NULL,
                    entity_count=0,
                    relation_count=0,
                    multimodal_summary=excluded.multimodal_summary,
                    updated_at=excluded.updated_at
                """,
                (
                    filename,
                    file_type,
                    size_bytes,
                    chunk_count,
                    status,
                    graph_status,
                    multimodal_summary,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM documents WHERE filename = ?", (filename,)).fetchone()
            return dict(row) if row else {}

    def update_document_graph_status(
        self,
        filename: str,
        graph_status: str,
        entity_count: int | None = None,
        relation_count: int | None = None,
        error: str | None = None,
        done_chunks: int | None = None,
        total_chunks: int | None = None,
    ) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            fields = ["graph_status = ?", "graph_error = ?", "updated_at = ?"]
            params: list[Any] = [graph_status, error, now]
            if entity_count is not None:
                fields.append("entity_count = ?")
                params.append(entity_count)
            if relation_count is not None:
                fields.append("relation_count = ?")
                params.append(relation_count)
            if done_chunks is not None:
                fields.append("graph_done_chunks = ?")
                params.append(done_chunks)
            if total_chunks is not None:
                fields.append("graph_total_chunks = ?")
                params.append(total_chunks)
            params.append(filename)
            conn.execute(f"UPDATE documents SET {', '.join(fields)} WHERE filename = ?", params)

    def replace_chunks(self, filename: str, chunks: Sequence[TextChunk]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE filename = ?", (filename,))
            conn.executemany(
                """
                INSERT INTO chunks (chunk_id, filename, page, page_label, text, token_count, source_kind)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (c.chunk_id, c.filename, c.page, c.page_label, c.text, c.token_count, c.source_kind)
                    for c in chunks
                ],
            )
            conn.execute(
                "UPDATE documents SET chunk_count = ?, updated_at = ? WHERE filename = ?",
                (len(chunks), _utc_now(), filename),
            )

    def get_chunks(self, filename: str | None = None) -> list[TextChunk]:
        with self._lock, self._connect() as conn:
            if filename:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE filename = ? ORDER BY page, rowid", (filename,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM chunks ORDER BY filename, page, rowid").fetchall()
        return [
            TextChunk(
                chunk_id=r["chunk_id"],
                filename=r["filename"],
                page=int(r["page"]),
                page_label=r["page_label"],
                text=r["text"],
                token_count=int(r["token_count"]),
                source_kind=r["source_kind"],
            )
            for r in rows
        ]

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_document(self, filename: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE filename = ?", (filename,)).fetchone()
            return dict(row) if row else None

    def delete_document(self, filename: str) -> bool:
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
            return cursor.rowcount > 0

    def document_count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
            return int(row["cnt"]) if row else 0

    def reset_stale_graph_statuses(self) -> int:
        """Mark documents left in 'extracting' or 'queued' after a restart as 'failed'."""
        now = _utc_now()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET graph_status = 'failed',
                    graph_error = 'Interrupted by server restart. Click Rebuild Graph to retry.',
                    updated_at = ?
                WHERE graph_status IN ('extracting', 'queued')
                """,
                (now,),
            )
            return cursor.rowcount

    # ── Graph Provenance ─────────────────────────────────────────────────

    def replace_provenance(self, filename: str, rows: Sequence[dict[str, Any]]) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM graph_provenance WHERE filename = ?", (filename,))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO graph_provenance (
                        filename, page, chunk_id, subject, predicate, object,
                        snippet, confidence, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            filename,
                            int(r.get("page", 1)),
                            str(r.get("chunk_id", "")),
                            str(r.get("subject", "")),
                            str(r.get("predicate", "")),
                            str(r.get("object", "")),
                            str(r.get("snippet", "")),
                            float(r.get("confidence", 1.0)),
                            now,
                        )
                        for r in rows
                    ],
                )

    def clear_all_provenance(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM graph_provenance")

    # ── Conversations & Messages ─────────────────────────────────────────

    def create_conversation(self, title: str, conversation_id: str | None = None) -> dict[str, Any]:
        cid = conversation_id or str(uuid.uuid4())
        now = _utc_now()
        clean_title = (title.strip() or "New conversation")[:80]
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (cid, clean_title, now, now),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
            return dict(row) if row else {}

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            conv = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not conv:
                return None
            msgs = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
        messages = []
        for m in msgs:
            messages.append(
                {
                    "id": m["id"],
                    "conversation_id": m["conversation_id"],
                    "role": m["role"],
                    "content": m["content"],
                    "sources": json.loads(m["sources_json"] or "[]"),
                    "graph_evidence": json.loads(m["graph_evidence_json"] or "{}"),
                    "retrieval_mode": m["retrieval_mode"],
                    "provider": m["provider"],
                    "model": m["model"],
                    "created_at": m["created_at"],
                }
            )
        result = dict(conv)
        result["messages"] = messages
        return result

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        graph_evidence: dict[str, Any] | None = None,
        retrieval_mode: str | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (
                    conversation_id, role, content, sources_json, graph_evidence_json,
                    retrieval_mode, provider, model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    json.dumps(sources or [], ensure_ascii=False),
                    json.dumps(graph_evidence or {}, ensure_ascii=False),
                    retrieval_mode,
                    provider,
                    model,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            return {"id": cursor.lastrowid, "conversation_id": conversation_id, "created_at": now}

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cursor.rowcount > 0

    # ── Suggested Questions ──────────────────────────────────────────────

    def save_suggested_questions(self, items: Sequence[dict[str, Any]]) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM suggested_questions")
            conn.executemany(
                """
                INSERT INTO suggested_questions (question, category, source_docs_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        str(item["question"]).strip(),
                        str(item.get("category", "general")),
                        json.dumps(item.get("source_docs", []), ensure_ascii=False),
                        now,
                    )
                    for item in items
                    if str(item.get("question", "")).strip()
                ],
            )

    def get_suggested_questions(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM suggested_questions ORDER BY id ASC").fetchall()
        return [
            {
                "id": r["id"],
                "question": r["question"],
                "category": r["category"],
                "source_docs": json.loads(r["source_docs_json"] or "[]"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
