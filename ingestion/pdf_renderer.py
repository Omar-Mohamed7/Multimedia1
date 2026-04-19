"""
pdf_renderer.py
───────────────
Converts PDF pages to PIL Images using pymupdf (fast, no poppler dep).
Falls back to pdf2image if pymupdf is unavailable.

Usage:
    from ingestion.pdf_renderer import render_pdf_pages
    pages = render_pdf_pages("data/esa_2023.pdf", dpi=150)
    # pages → list of (page_number: int, image: PIL.Image)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator

from PIL import Image

logger = logging.getLogger(__name__)


def render_pdf_pages(
    pdf_path: str | Path,
    dpi: int = 150,
    max_pages: int = 200,
    start_page: int = 0,
) -> Generator[tuple[int, Image.Image], None, None]:
    """
    Yields (page_number, PIL.Image) for every page in the PDF.
    page_number is 1-indexed to match human-readable citations.

    Tries pymupdf first (fast, no system dep), then pdf2image (needs poppler).
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    try:
        yield from _render_pymupdf(pdf_path, dpi, max_pages, start_page)
    except ImportError:
        logger.warning("pymupdf not available, falling back to pdf2image")
        yield from _render_pdf2image(pdf_path, dpi, max_pages, start_page)


def _render_pymupdf(
    pdf_path: Path, dpi: int, max_pages: int, start_page: int
) -> Generator[tuple[int, Image.Image], None, None]:
    """Render via pymupdf (fitz). Very fast, no external deps."""
    import fitz  # pymupdf

    doc = fitz.open(str(pdf_path))
    n_pages = min(len(doc), start_page + max_pages)
    matrix = fitz.Matrix(dpi / 72, dpi / 72)  # 72 dpi is PDF default

    logger.info(f"Rendering {n_pages - start_page} pages from {pdf_path.name} at {dpi} DPI (pymupdf)")

    for page_idx in range(start_page, n_pages):
        page = doc[page_idx]
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        yield page_idx + 1, img  # 1-indexed

    doc.close()


def _render_pdf2image(
    pdf_path: Path, dpi: int, max_pages: int, start_page: int
) -> Generator[tuple[int, Image.Image], None, None]:
    """Render via pdf2image (needs poppler installed)."""
    from pdf2image import convert_from_path

    logger.info(f"Rendering pages from {pdf_path.name} at {dpi} DPI (pdf2image)")

    pages = convert_from_path(
        str(pdf_path),
        dpi=dpi,
        first_page=start_page + 1,
        last_page=start_page + max_pages,
    )
    for idx, img in enumerate(pages):
        yield start_page + idx + 1, img


def get_page_count(pdf_path: str | Path) -> int:
    """Return total number of pages without rendering."""
    pdf_path = Path(pdf_path)
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        n = len(doc)
        doc.close()
        return n
    except ImportError:
        from pdf2image.exceptions import PDFInfoNotInstalledError
        from pdf2image import pdfinfo_from_path
        info = pdfinfo_from_path(str(pdf_path))
        return info["Pages"]
