"""Phase 7 tests: multimodal table row triples and image extraction/caption fallback."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from unittest.mock import AsyncMock

import pandas as pd
from docx import Document as DocxDocument
from PIL import Image

from app.config import Settings
from app.ingestion.multimodal import (
    caption_extracted_images,
    extract_images_from_document,
    extract_table_triples,
)
from app.llm_client import LLMClient


def test_extract_table_triples_from_csv_and_docx(tmp_path: Path) -> None:
    csv_path = tmp_path / "projects.csv"
    pd.DataFrame(
        [
            {"Project": "PayFlow", "Owner": "Infosys", "Tech": "Python"},
            {"Project": "RiskCore", "Owner": "Infosys", "Tech": "Scala"},
        ]
    ).to_csv(csv_path, index=False)

    triples = extract_table_triples(csv_path, display_name="projects.csv")
    assert len(triples) == 4
    preds = {t.predicate for t in triples}
    assert "table_owner" in preds and "table_tech" in preds
    assert all(t.provenance.source_kind == "table" for t in triples)

    docx_path = tmp_path / "table.docx"
    doc = DocxDocument()
    tbl = doc.add_table(rows=2, cols=2)
    tbl.rows[0].cells[0].text = "Service"
    tbl.rows[0].cells[1].text = "Cloud"
    tbl.rows[1].cells[0].text = "PayFlow"
    tbl.rows[1].cells[1].text = "AWS"
    doc.save(str(docx_path))

    docx_triples = extract_table_triples(docx_path, display_name="table.docx")
    assert len(docx_triples) == 1
    assert docx_triples[0].subject_name == "PayFlow"
    assert docx_triples[0].object_name == "AWS"


def test_extract_and_caption_docx_image_with_fallback(tmp_path: Path) -> None:
    img_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(30, 144, 255)).save(img_buf, format="PNG")
    img_buf.seek(0)

    docx_path = tmp_path / "diagram.docx"
    doc = DocxDocument()
    doc.add_paragraph("PayFlow architecture diagram")
    doc.add_picture(img_buf)
    doc.save(str(docx_path))

    images = extract_images_from_document(docx_path, "diagram.docx", tmp_path / "images")
    assert len(images) == 1
    assert images[0].width == 64 and images[0].height == 64

    # No vision model available -> honest metadata-only fallback
    llm_none = LLMClient(Settings(enable_vision_captioning=False))
    pages_meta = asyncio.run(caption_extracted_images(images, llm_client=llm_none))
    assert len(pages_meta) == 1
    assert pages_meta[0].metadata["caption_mode"] == "metadata_only"
    assert "metadata only" in pages_meta[0].text.lower()

    # Vision model available -> caption populated
    llm_vis = LLMClient(Settings(enable_vision_captioning=True))
    llm_vis.caption_image = AsyncMock(return_value="Architecture box linking PayFlow to AWS.")
    pages_cap = asyncio.run(caption_extracted_images(images, llm_client=llm_vis))
    assert pages_cap[0].metadata["caption_mode"] == "vision"
    assert "PayFlow to AWS" in pages_cap[0].text
