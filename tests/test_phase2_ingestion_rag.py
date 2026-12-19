"""Phase 2 tests: loaders, chunking, FAISS vector store, zero-doc guard, and SSE streaming."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from pptx import Presentation

from app.config import Settings
from app.ingestion.chunking import chunk_text, estimate_tokens
from app.ingestion.loaders import load_document, sanitize_filename
from app.llm_client import LLMClient
from app.main import create_app
from app.pipeline import GraphLensPipeline
from tests.conftest import DeterministicEmbedder, parse_sse_events


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        sqlite_path=data_dir / "graphlens.db",
        faiss_index_path=data_dir / "faiss.index",
        faiss_meta_path=data_dir / "faiss_meta.json",
        graph_path=data_dir / "graph.json",
        uploads_dir=data_dir / "uploads",
        images_dir=data_dir / "images",
        **overrides,
    )


def test_sanitize_filename_blocks_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename(r"C:\secret\my report (1).pdf") == "my_report_1.pdf"
    with pytest.raises(ValueError):
        sanitize_filename("..")


def test_chunk_text_respects_overlap_and_boundaries() -> None:
    paragraphs = [
        f"Paragraph {i} explains how system component {i} connects to service {i + 1}."
        for i in range(1, 25)
    ]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, chunk_size_tokens=90, chunk_overlap_tokens=20)
    assert len(chunks) >= 3
    for ch in chunks:
        assert estimate_tokens(ch) <= 120
    # Overlap should preserve at least one sentence/paragraph between adjacent chunks.
    assert any(p in chunks[1] for p in paragraphs if p in chunks[0])


def test_loaders_multiple_formats(tmp_path: Path) -> None:
    # TXT
    txt = tmp_path / "notes.txt"
    txt.write_text("Ravi worked at Infosys.", encoding="utf-8")
    assert "Infosys" in load_document(txt)[0].text

    # MD
    md = tmp_path / "readme.md"
    md.write_text("# PayFlow\nBuilt with Python.", encoding="utf-8")
    assert "PayFlow" in load_document(md)[0].text

    # HTML
    html = tmp_path / "page.html"
    html.write_text("<html><body><script>bad()</script><p>AWS cloud</p></body></html>", encoding="utf-8")
    loaded_html = load_document(html)[0].text
    assert "AWS cloud" in loaded_html and "bad()" not in loaded_html

    # JSON
    js = tmp_path / "data.json"
    js.write_text(json.dumps({"project": "PayFlow", "stack": ["Python", "AWS"]}), encoding="utf-8")
    assert "PayFlow" in load_document(js)[0].text

    # CSV
    csv = tmp_path / "teams.csv"
    pd.DataFrame([{"Person": "Ravi", "Company": "Infosys"}]).to_csv(csv, index=False)
    assert "Ravi" in load_document(csv)[0].text

    # XLSX
    xlsx = tmp_path / "teams.xlsx"
    pd.DataFrame([{"Project": "PayFlow", "Tech": "AWS"}]).to_excel(xlsx, index=False)
    assert "PayFlow" in load_document(xlsx)[0].text

    # DOCX
    docx = tmp_path / "doc.docx"
    d = DocxDocument()
    d.add_paragraph("Infosys built the PayFlow app.")
    d.save(str(docx))
    assert "PayFlow" in load_document(docx)[0].text

    # PPTX
    pptx = tmp_path / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Architecture"
    slide.placeholders[1].text = "PayFlow uses Python and AWS."
    prs.save(str(pptx))
    loaded_pptx = load_document(pptx)
    assert loaded_pptx[0].page_label == "slide 1"
    assert "Python" in loaded_pptx[0].text


def test_zero_document_guard_skips_llm(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    llm = LLMClient(settings)
    llm.stream = AsyncMock()
    pipeline = GraphLensPipeline(settings=settings, llm_client=llm, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, llm_client=llm, pipeline=pipeline))

    resp = client.post("/ask", json={"question": "What is PayFlow?"})
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert events[0][0] == "no_documents"
    assert "upload a document" in events[0][1]["message"].lower()
    llm.stream.assert_not_called()


def test_upload_ask_stream_and_conversation_persistence(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, enable_graph=False)
    llm = LLMClient(settings)

    async def fake_stream(**kwargs):
        for tok in ["PayFlow ", "uses ", "Python and AWS [doc3.txt, p.1]."]:
            yield tok

    llm.stream = fake_stream
    pipeline = GraphLensPipeline(settings=settings, llm_client=llm, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, llm_client=llm, pipeline=pipeline))

    up = client.post(
        "/upload",
        files={"file": ("doc3.txt", b"PayFlow uses Python and AWS technologies.", "text/plain")},
    )
    assert up.status_code == 200
    assert up.json()["document"]["filename"] == "doc3.txt"

    docs = client.get("/documents").json()["documents"]
    assert len(docs) == 1
    assert docs[0]["graph_status"] == "disabled"

    ask_resp = client.post("/ask", json={"question": "What technologies does PayFlow use?", "provider": "ollama"})
    assert ask_resp.status_code == 200
    events = parse_sse_events(ask_resp.text)
    names = [e[0] for e in events]
    assert "conversation_meta" in names
    assert "sources" in names
    assert "token" in names
    assert "complete" in names
    complete = dict(events)["complete"]
    conv_id = complete["conversation_id"]
    assert "Python and AWS" in complete["answer"]

    # Loading saved conversation returns stored messages without invoking LLM
    saved = client.get(f"/conversations/{conv_id}").json()
    assert len(saved["messages"]) == 2
    assert saved["messages"][1]["sources"][0]["filename"] == "doc3.txt"

    # Deleting document removes it from DB and FAISS
    del_resp = client.delete("/documents/doc3.txt")
    assert del_resp.status_code == 200
    assert pipeline.vector_store.count == 0
    assert client.get("/documents").json()["documents"] == []


def test_upload_rejects_unsupported_extension(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    pipeline = GraphLensPipeline(settings=settings, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, pipeline=pipeline))
    resp = client.post("/upload", files={"file": ("virus.exe", b"mz", "application/octet-stream")})
    assert resp.status_code == 400


def test_batch_upload_indexes_valid_and_reports_errors(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, enable_graph=False)
    pipeline = GraphLensPipeline(settings=settings, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, pipeline=pipeline))

    resp = client.post(
        "/upload/batch",
        files=[
            ("files", ("doc1.txt", b"Ravi worked at Infosys.", "text/plain")),
            ("files", ("doc2.txt", b"Infosys built the PayFlow app.", "text/plain")),
            ("files", ("bad.exe", b"mz", "application/octet-stream")),
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["documents"]) == 2
    assert len(body["errors"]) == 1
    assert body["errors"][0]["filename"] == "bad.exe"
    assert client.get("/documents").json()["documents"]
    assert len(client.get("/documents").json()["documents"]) == 2


def test_vector_store_delete_skips_reembedding(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, enable_graph=False)
    embedder = DeterministicEmbedder()
    pipeline = GraphLensPipeline(settings=settings, embedder=embedder)
    client = TestClient(create_app(app_settings=settings, pipeline=pipeline))

    client.post("/upload", files={"file": ("a.txt", b"Alpha node connects to Beta.", "text/plain")})
    client.post("/upload", files={"file": ("b.txt", b"Gamma node connects to Delta.", "text/plain")})

    calls = 0
    orig_embed = embedder.embed_texts

    def counting_embed(texts):
        nonlocal calls
        calls += 1
        return orig_embed(texts)

    embedder.embed_texts = counting_embed
    resp = client.delete("/documents/a.txt")
    assert resp.status_code == 200
    assert calls == 0
    assert pipeline.vector_store.count == 1
    assert pipeline.vector_store.get_all_metadata()[0]["filename"] == "b.txt"
