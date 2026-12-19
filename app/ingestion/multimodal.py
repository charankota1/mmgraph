"""Multimodal extraction for embedded images and structured tables.

- Images are extracted from PDF, PPTX, and DOCX files. When a vision model is available
  (Gemini BYOK or a local Ollama vision model), images are captioned via LLMClient.
  Otherwise, honest metadata-only records are produced (no fabricated captions).
- Tables from DOCX, PPTX, CSV, and XLSX files are converted into row-level factual
  statements and structured ResolvedTriples linked to the entities they mention.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from docx import Document as DocxDocument
from PIL import Image
from pptx import Presentation
from pypdf import PdfReader

from app.graph.schema import EntityType, Provenance, ResolvedTriple
from app.ingestion.loaders import LoadedPage
from app.llm_client import LLMClient

logger = logging.getLogger(__name__)

_HEADER_CLEAN_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class ExtractedImage:
    """An image extracted from a document with optional vision caption."""

    filename: str
    page: int
    page_label: str
    saved_path: Path
    image_bytes: bytes
    mime_type: str
    width: int
    height: int
    format_name: str
    caption: str = ""
    caption_mode: str = "metadata_only"


@dataclass
class MultimodalResult:
    """Summary of extracted multimodal pages, table triples, and images."""

    pages: list[LoadedPage] = field(default_factory=list)
    table_triples: list[ResolvedTriple] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)

    def summary_text(self) -> str:
        if not self.images and not self.table_triples:
            return "none"
        captioned = sum(1 for img in self.images if img.caption_mode == "vision")
        meta_only = len(self.images) - captioned
        parts = []
        if self.table_triples:
            parts.append(f"{len(self.table_triples)} table facts")
        if self.images:
            parts.append(f"{len(self.images)} images ({captioned} captioned, {meta_only} metadata-only)")
        return ", ".join(parts)


def _guess_mime(fmt: str) -> str:
    lower = fmt.lower()
    if lower in {"jpg", "jpeg"}:
        return "image/jpeg"
    if lower == "webp":
        return "image/webp"
    if lower == "gif":
        return "image/gif"
    return "image/png"


def _persist_image(
    raw_bytes: bytes,
    images_dir: Path,
    doc_name: str,
    page: int,
    page_label: str,
    index: int,
) -> ExtractedImage | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            fmt = (img.format or "PNG").upper()
    except Exception:
        return None

    # Ignore tiny spacer/icon artifacts (< 32px)
    if width < 32 or height < 32:
        return None

    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(doc_name).stem)[:60] or "doc"
    doc_img_dir = images_dir / stem
    doc_img_dir.mkdir(parents=True, exist_ok=True)
    ext = "jpg" if fmt == "JPEG" else fmt.lower()
    img_hash = hashlib.sha1(raw_bytes).hexdigest()[:8]
    out_path = doc_img_dir / f"p{page}_img{index}_{img_hash}.{ext}"
    out_path.write_bytes(raw_bytes)

    return ExtractedImage(
        filename=doc_name,
        page=page,
        page_label=page_label,
        saved_path=out_path,
        image_bytes=raw_bytes,
        mime_type=_guess_mime(fmt),
        width=width,
        height=height,
        format_name=fmt,
    )


def extract_images_from_document(
    path: Path,
    display_name: str,
    images_dir: Path,
    max_images: int = 12,
) -> list[ExtractedImage]:
    """Extract embedded images from PDF, PPTX, or DOCX files."""
    ext = path.suffix.lower()
    extracted: list[ExtractedImage] = []

    try:
        if ext == ".pdf":
            reader = PdfReader(str(path))
            for page_idx, page in enumerate(reader.pages, start=1):
                for img_obj in getattr(page, "images", []):
                    if len(extracted) >= max_images:
                        break
                    item = _persist_image(
                        img_obj.data,
                        images_dir,
                        display_name,
                        page_idx,
                        f"p.{page_idx}",
                        len(extracted) + 1,
                    )
                    if item:
                        extracted.append(item)
        elif ext == ".pptx":
            prs = Presentation(str(path))
            for slide_idx, slide in enumerate(prs.slides, start=1):
                for shape in slide.shapes:
                    if len(extracted) >= max_images:
                        break
                    if shape.shape_type == 13 and hasattr(shape, "image"):  # PICTURE
                        item = _persist_image(
                            shape.image.blob,
                            images_dir,
                            display_name,
                            slide_idx,
                            f"slide {slide_idx}",
                            len(extracted) + 1,
                        )
                        if item:
                            extracted.append(item)
        elif ext == ".docx":
            doc = DocxDocument(str(path))
            for rel in doc.part.rels.values():
                if len(extracted) >= max_images:
                    break
                if "image" in str(rel.reltype):
                    item = _persist_image(
                        rel.target_part.blob,
                        images_dir,
                        display_name,
                        1,
                        "p.1",
                        len(extracted) + 1,
                    )
                    if item:
                        extracted.append(item)
    except Exception as exc:
        logger.warning("Image extraction failed for '%s': %s", display_name, exc)

    return extracted


async def caption_extracted_images(
    images: list[ExtractedImage],
    llm_client: LLMClient | None = None,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> list[LoadedPage]:
    """Caption extracted images if a vision model is available; else produce metadata-only pages."""
    pages: list[LoadedPage] = []
    prompt = (
        "Describe this document image concisely, focusing on any visible text, labels, "
        "diagrams, charts, entities, and relationships."
    )
    for idx, img in enumerate(images, start=1):
        caption = None
        if llm_client is not None:
            caption = await llm_client.caption_image(
                image_bytes=img.image_bytes,
                mime_type=img.mime_type,
                prompt=prompt,
                provider=provider,
                model=model,
                api_key=api_key,
            )
        if caption:
            img.caption = caption
            img.caption_mode = "vision"
            text = (
                f"[Image {idx} in {img.filename}, {img.page_label}, "
                f"{img.width}x{img.height} {img.format_name}]\nCaption: {caption}"
            )
        else:
            img.caption_mode = "metadata_only"
            img.caption = (
                f"Embedded {img.format_name} image ({img.width}x{img.height} px) "
                f"on {img.page_label}; metadata only (no vision model available)."
            )
            text = f"[Image {idx} in {img.filename}, {img.page_label}] {img.caption}"

        pages.append(
            LoadedPage(
                filename=img.filename,
                page=img.page,
                page_label=img.page_label,
                text=text,
                metadata={
                    "source_kind": "image",
                    "caption_mode": img.caption_mode,
                    "image_path": str(img.saved_path),
                    "width": img.width,
                    "height": img.height,
                },
            )
        )
    return pages


def _table_rows_to_triples(
    headers: list[str],
    rows: list[list[str]],
    filename: str,
    page: int,
    page_label: str,
    max_triples: int = 40,
) -> list[ResolvedTriple]:
    """Convert a structured table into row-level ResolvedTriples anchored on the first column."""
    if len(headers) < 2 or not rows:
        return []
    triples: list[ResolvedTriple] = []
    clean_headers = [_HEADER_CLEAN_RE.sub("_", h.strip().lower()).strip("_") for h in headers]

    for row_idx, row in enumerate(rows, start=1):
        if not row:
            continue
        subject = row[0].strip()
        if len(subject) < 2:
            continue
        snippet = " | ".join(f"{h}: {v}" for h, v in zip(headers, row, strict=False) if v.strip())[:240]
        chunk_id = f"tbl_{hashlib.sha1(f'{filename}:{page}:{row_idx}'.encode()).hexdigest()[:10]}"
        for col_idx in range(1, min(len(headers), len(row))):
            val = row[col_idx].strip()
            pred = clean_headers[col_idx]
            if not val or len(val) < 2 or not pred or val.lower() == subject.lower():
                continue
            triples.append(
                ResolvedTriple(
                    subject_name=subject,
                    subject_type=EntityType.OTHER,
                    predicate=f"table_{pred}"[:60],
                    object_name=val,
                    object_type=EntityType.OTHER,
                    provenance=Provenance(
                        filename=filename,
                        page=page,
                        page_label=page_label,
                        chunk_id=chunk_id,
                        snippet=snippet,
                        confidence=0.9,
                        source_kind="table",
                    ),
                )
            )
            if len(triples) >= max_triples:
                return triples
    return triples


def extract_table_triples(path: Path, display_name: str, max_triples: int = 40) -> list[ResolvedTriple]:
    """Extract row-level factual triples from tables inside CSV, XLSX, DOCX, or PPTX."""
    ext = path.suffix.lower()
    triples: list[ResolvedTriple] = []

    try:
        if ext == ".csv":
            df = pd.read_csv(path).fillna("")
            headers = [str(c) for c in df.columns]
            rows = [[str(v) for v in row] for row in df.values.tolist()]
            triples.extend(_table_rows_to_triples(headers, rows, display_name, 1, "table 1", max_triples))
        elif ext == ".xlsx":
            wb = pd.read_excel(path, sheet_name=None, engine="openpyxl")
            for idx, (sheet_name, df) in enumerate(wb.items(), start=1):
                filled = df.fillna("")
                headers = [str(c) for c in filled.columns]
                rows = [[str(v) for v in row] for row in filled.values.tolist()]
                remaining = max_triples - len(triples)
                if remaining <= 0:
                    break
                triples.extend(
                    _table_rows_to_triples(headers, rows, display_name, idx, f"sheet {sheet_name}", remaining)
                )
        elif ext == ".docx":
            doc = DocxDocument(str(path))
            for t_idx, table in enumerate(doc.tables, start=1):
                if len(table.rows) < 2:
                    continue
                headers = [c.text.strip().replace("\n", " ") for c in table.rows[0].cells]
                rows = [
                    [c.text.strip().replace("\n", " ") for c in r.cells]
                    for r in table.rows[1:]
                ]
                remaining = max_triples - len(triples)
                if remaining <= 0:
                    break
                triples.extend(
                    _table_rows_to_triples(headers, rows, display_name, 1, f"table {t_idx}", remaining)
                )
        elif ext == ".pptx":
            prs = Presentation(str(path))
            for s_idx, slide in enumerate(prs.slides, start=1):
                for shape in slide.shapes:
                    if not shape.has_table:
                        continue
                    tbl = shape.table
                    if len(tbl.rows) < 2:
                        continue
                    headers = [c.text.strip().replace("\n", " ") for c in tbl.rows[0].cells]
                    rows = [
                        [c.text.strip().replace("\n", " ") for c in r.cells]
                        for r in tbl.rows[1:]
                    ]
                    remaining = max_triples - len(triples)
                    if remaining <= 0:
                        break
                    triples.extend(
                        _table_rows_to_triples(headers, rows, display_name, s_idx, f"slide {s_idx}", remaining)
                    )
    except Exception as exc:
        logger.warning("Table triple extraction failed for '%s': %s", display_name, exc)

    return triples
