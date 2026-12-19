"""Document loader factory supporting PDF, DOCX, PPTX, TXT, MD, CSV, XLSX, HTML, and JSON."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pptx import Presentation
from pypdf import PdfReader

logger = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class LoadedPage:
    """Extracted text content for a single logical page, slide, sheet, or file."""

    filename: str
    page: int
    text: str
    page_label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def sanitize_filename(raw_name: str) -> str:
    """Strip directory traversal segments and unsafe characters from an uploaded filename."""
    basename = Path(raw_name.replace("\\", "/")).name.strip()
    if not basename or basename in {".", ".."}:
        raise ValueError("Invalid filename.")
    stem = Path(basename).stem
    suffix = Path(basename).suffix.lower()
    safe_stem = _SAFE_NAME_RE.sub("_", stem).strip("._") or "document"
    safe_stem = safe_stem[:120]
    return f"{safe_stem}{suffix}"


def _load_pdf(path: Path, filename: str) -> list[LoadedPage]:
    reader = PdfReader(str(path))
    pages: list[LoadedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(LoadedPage(filename=filename, page=idx, text=text, page_label=f"p.{idx}"))
    return pages


def _load_docx(path: Path, filename: str) -> list[LoadedPage]:
    doc = DocxDocument(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    full_text = "\n\n".join(parts).strip()
    if not full_text:
        return []
    return [LoadedPage(filename=filename, page=1, text=full_text, page_label="p.1")]


def _load_pptx(path: Path, filename: str) -> list[LoadedPage]:
    prs = Presentation(str(path))
    pages: list[LoadedPage] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Notes: {notes}")
        slide_text = "\n".join(parts).strip()
        if slide_text:
            pages.append(
                LoadedPage(filename=filename, page=idx, text=slide_text, page_label=f"slide {idx}")
            )
    return pages


def _load_text(path: Path, filename: str) -> list[LoadedPage]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [LoadedPage(filename=filename, page=1, text=text, page_label="p.1")]


def _dataframe_to_text(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    columns = [str(c).strip() for c in df.columns]
    lines: list[str] = []
    for row_idx, row in df.iterrows():
        pairs = []
        for col in columns:
            val = row[col]
            if pd.notna(val) and str(val).strip():
                pairs.append(f"{col}: {str(val).strip()}")
        if pairs:
            lines.append(f"Row {int(row_idx) + 1}: " + "; ".join(pairs))
    return "\n".join(lines)


def _load_csv(path: Path, filename: str) -> list[LoadedPage]:
    df = pd.read_csv(path)
    text = _dataframe_to_text(df)
    if not text:
        return []
    return [
        LoadedPage(
            filename=filename,
            page=1,
            text=text,
            page_label="table 1",
            metadata={"rows": len(df), "columns": [str(c) for c in df.columns]},
        )
    ]


def _load_xlsx(path: Path, filename: str) -> list[LoadedPage]:
    workbook = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    pages: list[LoadedPage] = []
    for idx, (sheet_name, df) in enumerate(workbook.items(), start=1):
        text = _dataframe_to_text(df)
        if text:
            pages.append(
                LoadedPage(
                    filename=filename,
                    page=idx,
                    text=f"Sheet: {sheet_name}\n{text}",
                    page_label=f"sheet {sheet_name}",
                    metadata={
                        "sheet": str(sheet_name),
                        "rows": len(df),
                        "columns": [str(c) for c in df.columns],
                    },
                )
            )
    return pages


def _load_html(path: Path, filename: str) -> list[LoadedPage]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    if not text:
        return []
    return [LoadedPage(filename=filename, page=1, text=text, page_label="p.1")]


def _flatten_json(obj: Any, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(_flatten_json(value, full_key))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            full_key = f"{prefix}[{idx}]"
            lines.extend(_flatten_json(item, full_key))
    else:
        if obj is not None and str(obj).strip():
            lines.append(f"{prefix}: {obj}" if prefix else str(obj))
    return lines


def _load_json(path: Path, filename: str) -> list[LoadedPage]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        payload = json.loads(raw)
        lines = _flatten_json(payload)
        text = "\n".join(lines).strip() or raw.strip()
    except json.JSONDecodeError:
        text = raw.strip()
    if not text:
        return []
    return [LoadedPage(filename=filename, page=1, text=text, page_label="p.1")]


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".pptx": _load_pptx,
    ".txt": _load_text,
    ".md": _load_text,
    ".csv": _load_csv,
    ".xlsx": _load_xlsx,
    ".html": _load_html,
    ".htm": _load_html,
    ".json": _load_json,
}


def load_document(path: Path, display_name: str | None = None) -> list[LoadedPage]:
    """Load a supported document file into a list of LoadedPage objects."""
    filename = display_name or path.name
    ext = path.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        supported = ", ".join(sorted(_LOADERS))
        raise ValueError(f"Unsupported file type '{ext}'. Supported types: {supported}.")
    logger.debug("Loading document %s using %s", filename, loader.__name__)
    return loader(path, filename)
