"""
vlm_answerer.py
───────────────
Generates grounded, citation-backed answers from retrieved page images
using Google GenAI (Gemini).

Key fixes:
- Uses google-genai (new SDK)
- Avoids v1beta routing issues
- Uses explicit model naming: models/gemini-1.5-flash
"""

from __future__ import annotations

import logging
import os
import textwrap
from dataclasses import dataclass, field

from google import genai

import config
from retrieval.retriever import PageResult

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Global client (IMPORTANT: do not recreate per request)
# ─────────────────────────────────────────────────────────────
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

SYSTEM_PROMPT = textwrap.dedent("""
You are a precise document analyst. You are given one or more pages from a PDF document
as images, followed by a user question. Your job is to:

1. Answer ONLY using visible information in the images.
2. Synthesize across pages if needed.
3. Be precise with numbers, names, and facts.
4. At the end include a "Sources:" section listing page references.
5. If insufficient info exists, explicitly say so.
6. Do not hallucinate or infer missing data.
7. Be concise and factual.
""").strip()


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    model: str = ""
    input_pages: int = 0
    raw_response: str = ""

    def format_with_citations(self) -> str:
        if self.citations:
            cites = "\n".join(f"  • {c}" for c in self.citations)
            return f"{self.text}\n\nSources:\n{cites}"
        return self.text


class VLMAnswerer:
    def __init__(self, model: str = "models/gemini-2.5-flash"):
        self.model = model

    @staticmethod
    def _build_page_label(result: PageResult) -> str:
        return f"[{result.doc_name}, Page {result.page_num}]"

    def answer(self, question: str, results: list[PageResult], max_pages: int = 5) -> Answer:
        pages = results[:max_pages]
        citations = [self._build_page_label(r) for r in pages]
        return self._answer_gemini(question, pages, citations)

    def _answer_gemini(
        self,
        question: str,
        pages: list[PageResult],
        citations: list[str],
    ) -> Answer:

        # Build multimodal request
        contents = [SYSTEM_PROMPT, "\n"]

        for r in pages:
            img = r.get_image()
            if img is None:
                continue

            contents.append(f"--- {self._build_page_label(r)} ---")

            # IMPORTANT: Gemini expects PIL image directly (ok in google-genai)
            contents.append(img)

        contents.append(f"\nQuestion: {question}")

        try:
            response = client.models.generate_content(
                model="models/gemini-2.5-flash",
                contents=contents,
)
            raw = response.text

        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            raw = f"Error generating answer: {e}"

        return Answer(
            text=_extract_answer_text(raw),
            citations=citations,
            model=self.model,
            input_pages=len(pages),
            raw_response=raw,
        )


def _extract_answer_text(raw: str) -> str:
    return raw.strip()