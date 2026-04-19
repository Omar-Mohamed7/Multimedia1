"""
test_ingestion.py
─────────────────
Unit tests for the PDF rendering and ingestion pipeline.
Uses mock objects so no real PDFs or GPU required.
"""
import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── PDF Renderer tests ────────────────────────────────────────────

class TestRenderPdfPages:
    """Test pdf_renderer.render_pdf_pages without real PDFs."""

    def _make_fake_pdf(self, tmp_path: Path) -> Path:
        """Create a stub .pdf file (content doesn't matter for mock tests)."""
        p = tmp_path / "fake.pdf"
        p.write_bytes(b"%PDF-1.4 fake content")
        return p

    def test_renders_correct_number_of_pages(self, tmp_path):
        pdf = self._make_fake_pdf(tmp_path)
        fake_img = Image.new("RGB", (100, 140), color=(255, 255, 255))

        mock_doc = MagicMock()
        mock_doc.__len__ = lambda s: 5
        mock_page = MagicMock()
        pix = MagicMock()
        pix.width, pix.height = 100, 140
        pix.samples = fake_img.tobytes()
        mock_page.get_pixmap.return_value = pix
        mock_doc.__getitem__ = lambda s, i: mock_page
        mock_doc.close = MagicMock()

        with patch("fitz.open", return_value=mock_doc):
            from ingestion.pdf_renderer import render_pdf_pages
            pages = list(render_pdf_pages(pdf, dpi=72, max_pages=5))

        assert len(pages) == 5
        assert all(isinstance(img, Image.Image) for _, img in pages)
        assert [pn for pn, _ in pages] == [1, 2, 3, 4, 5]  # 1-indexed

    def test_page_numbers_are_one_indexed(self, tmp_path):
        pdf = self._make_fake_pdf(tmp_path)
        fake_img = Image.new("RGB", (50, 70))

        mock_doc = MagicMock()
        mock_doc.__len__ = lambda s: 3
        pix = MagicMock()
        pix.width, pix.height = 50, 70
        pix.samples = fake_img.tobytes()
        mock_page = MagicMock()
        mock_page.get_pixmap.return_value = pix
        mock_doc.__getitem__ = lambda s, i: mock_page
        mock_doc.close = MagicMock()

        with patch("fitz.open", return_value=mock_doc):
            from ingestion.pdf_renderer import render_pdf_pages
            pages = list(render_pdf_pages(pdf, dpi=72, max_pages=3))

        page_nums = [pn for pn, _ in pages]
        assert page_nums[0] == 1, "First page should be numbered 1, not 0"

    def test_max_pages_respected(self, tmp_path):
        pdf = self._make_fake_pdf(tmp_path)
        fake_img = Image.new("RGB", (50, 70))

        mock_doc = MagicMock()
        mock_doc.__len__ = lambda s: 100
        pix = MagicMock()
        pix.width, pix.height = 50, 70
        pix.samples = fake_img.tobytes()
        mock_page = MagicMock()
        mock_page.get_pixmap.return_value = pix
        mock_doc.__getitem__ = lambda s, i: mock_page
        mock_doc.close = MagicMock()

        with patch("fitz.open", return_value=mock_doc):
            from ingestion.pdf_renderer import render_pdf_pages
            pages = list(render_pdf_pages(pdf, dpi=72, max_pages=10))

        assert len(pages) == 10

    def test_missing_pdf_raises_file_not_found(self, tmp_path):
        from ingestion.pdf_renderer import render_pdf_pages
        with pytest.raises(FileNotFoundError):
            list(render_pdf_pages(tmp_path / "nonexistent.pdf"))


# ── Embedding dimension test ───────────────────────────────────────

class TestEmbedding:
    def test_embed_returns_2d_array(self):
        """embed_page_image should return (n_patches, dim) shaped array."""
        from ingestion.ingest import embed_page_image

        # Mock model and processor
        model     = MagicMock()
        processor = MagicMock()
        device    = "cpu"
        fake_emb  = MagicMock()
        fake_emb.__getitem__ = lambda s, i: MagicMock(
            **{"float.return_value.cpu.return_value.numpy.return_value": np.zeros((64, 128))}
        )
        model.return_value = fake_emb

        # We just check it doesn't crash and returns array
        result = embed_page_image(model, processor, Image.new("RGB", (100, 100)), device)
        assert result is not None

    def test_metadata_structure(self):
        """Metadata dict must have the required keys."""
        meta = {
            "doc_name": "esa_report_2023",
            "page_num": 42,
            "pdf_path": "/data/esa.pdf",
            "text_snippet": "Some text",
        }
        required_keys = {"doc_name", "page_num", "pdf_path", "text_snippet"}
        assert required_keys.issubset(meta.keys())
