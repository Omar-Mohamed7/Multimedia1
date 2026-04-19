"""
test_generation.py
──────────────────
Unit tests for the VLM answer generation module.
Mocks API calls so no real API key is required.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))


def make_fake_result(doc="esa_2023", page=1, score=0.9, has_image=True):
    from retrieval.retriever import PageResult
    r = PageResult(
        point_id=0,
        doc_name=doc,
        page_num=page,
        image_path="fake.jpg",
        text_snippet="Some text snippet here.",
        colpali_score=score,
        hybrid_score=score,
    )
    if has_image:
        r.get_image = lambda: Image.new("RGB", (100, 140), color=(200, 200, 200))
    else:
        r.get_image = lambda: None
    return r


class TestAnswer:
    def test_citation_format(self):
        from generation.vlm_answerer import Answer
        a = Answer(
            text="The budget was 2.3 billion euros.",
            citations=["esa_2023, page 14", "esa_2023, page 15"],
        )
        formatted = a.format_with_citations()
        assert "Sources:" in formatted
        assert "esa_2023, page 14" in formatted

    def test_format_no_citations(self):
        from generation.vlm_answerer import Answer
        a = Answer(text="Some answer.", citations=[])
        assert a.format_with_citations() == "Some answer."


class TestVLMAnswererGemini:
    def test_answer_calls_gemini_with_images(self):
        with patch("config.GEMINI_API_KEY", "fake_key"), \
             patch("config.VLM_PROVIDER", "gemini"), \
             patch("config.VLM_MODEL", "gemini-1.5-flash"):

            from generation.vlm_answerer import VLMAnswerer

            answerer = VLMAnswerer(provider="gemini", model="gemini-1.5-flash")

            # Mock Gemini client
            mock_response = MagicMock()
            mock_response.text = "The ESA budget was 7.8 billion euros in 2023. Sources: [esa_2023, Page 14]"
            mock_client = MagicMock()
            mock_client.generate_content.return_value = mock_response
            answerer._client = mock_client

            results = [make_fake_result(doc="esa_2023", page=14)]
            answer = answerer.answer("What was the ESA budget?", results)

            assert "7.8 billion" in answer.text
            assert answer.citations == ["esa_2023, page 14"]
            assert answer.input_pages == 1
            mock_client.generate_content.assert_called_once()

    def test_answer_handles_api_error_gracefully(self):
        from generation.vlm_answerer import VLMAnswerer

        answerer = VLMAnswerer(provider="gemini", model="gemini-1.5-flash")
        mock_client = MagicMock()
        mock_client.generate_content.side_effect = Exception("API quota exceeded")
        answerer._client = mock_client

        results = [make_fake_result()]
        answer = answerer.answer("Any question?", results)

        assert "Error" in answer.text or "error" in answer.text.lower()

    def test_max_pages_limit_respected(self):
        from generation.vlm_answerer import VLMAnswerer

        answerer = VLMAnswerer(provider="gemini", model="gemini-1.5-flash")
        mock_response = MagicMock()
        mock_response.text = "Answer."
        mock_client = MagicMock()
        mock_client.generate_content.return_value = mock_response
        answerer._client = mock_client

        # Pass 10 results but max_pages=3
        results = [make_fake_result(page=i) for i in range(1, 11)]
        answer = answerer.answer("Test question?", results, max_pages=3)

        assert answer.input_pages == 3

    def test_missing_images_handled(self):
        from generation.vlm_answerer import VLMAnswerer

        answerer = VLMAnswerer(provider="gemini", model="gemini-1.5-flash")
        mock_response = MagicMock()
        mock_response.text = "Partial answer."
        mock_client = MagicMock()
        mock_client.generate_content.return_value = mock_response
        answerer._client = mock_client

        results = [make_fake_result(has_image=False)]
        answer = answerer.answer("Test?", results)
        # Should not crash even when image is None
        assert answer is not None


class TestImageToBase64:
    def test_rgb_image_encodes(self):
        from generation.vlm_answerer import VLMAnswerer
        img = Image.new("RGB", (200, 300), color=(100, 150, 200))
        b64 = VLMAnswerer._image_to_base64(img)
        import base64
        decoded = base64.b64decode(b64)
        assert decoded[:2] == b'\xff\xd8'  # JPEG magic bytes

    def test_large_image_is_resized(self):
        from generation.vlm_answerer import VLMAnswerer
        img = Image.new("RGB", (3000, 4000))
        b64 = VLMAnswerer._image_to_base64(img, max_width=1024)
        import base64
        from io import BytesIO
        data = base64.b64decode(b64)
        resized = Image.open(BytesIO(data))
        assert resized.width <= 1024

    def test_rgba_converted_to_rgb(self):
        from generation.vlm_answerer import VLMAnswerer
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        b64 = VLMAnswerer._image_to_base64(img)
        assert b64  # Should not raise


class TestSystemPrompt:
    def test_system_prompt_contains_key_instructions(self):
        from generation.vlm_answerer import SYSTEM_PROMPT
        assert "Sources:" in SYSTEM_PROMPT
        assert "ONLY" in SYSTEM_PROMPT or "only" in SYSTEM_PROMPT
        assert "page" in SYSTEM_PROMPT.lower()
