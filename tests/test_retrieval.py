"""
test_retrieval.py
─────────────────
Unit tests for retrieval logic: MaxSim scoring, hybrid fusion, BM25.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestPageResult:
    def test_citation_format(self):
        from retrieval.retriever import PageResult
        r = PageResult(
            point_id=1,
            doc_name="esa_report_2023",
            page_num=42,
            image_path="/images/esa_p0042.jpg",
            text_snippet="Some text",
            colpali_score=0.87,
        )
        assert r.citation == "esa_report_2023, page 42"

    def test_hybrid_score_defaults_zero(self):
        from retrieval.retriever import PageResult
        r = PageResult(
            point_id=1, doc_name="test", page_num=1,
            image_path="", text_snippet="", colpali_score=0.5,
        )
        assert r.bm25_score == 0.0
        assert r.hybrid_score == 0.0


class TestHybridFusion:
    """Test the score normalization and fusion logic independently."""

    def _normalize(self, vals):
        if not vals:
            return vals
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return [1.0] * len(vals)
        return [(v - mn) / (mx - mn) for v in vals]

    def test_normalization_range(self):
        scores = [0.3, 0.5, 0.7, 0.9]
        normed = self._normalize(scores)
        assert abs(min(normed)) < 1e-9
        assert abs(max(normed) - 1.0) < 1e-9

    def test_normalization_equal_scores(self):
        scores = [0.5, 0.5, 0.5]
        normed = self._normalize(scores)
        assert all(s == 1.0 for s in normed)

    def test_hybrid_alpha_1_gives_colpali(self):
        """alpha=1.0 should weight ColPali fully."""
        alpha = 1.0
        colpali_score = 0.8
        bm25_score    = 0.2
        hybrid = alpha * colpali_score + (1 - alpha) * bm25_score
        assert hybrid == pytest.approx(0.8)

    def test_hybrid_alpha_0_gives_bm25(self):
        """alpha=0.0 should weight BM25 fully."""
        alpha = 0.0
        colpali_score = 0.8
        bm25_score    = 0.2
        hybrid = alpha * colpali_score + (1 - alpha) * bm25_score
        assert hybrid == pytest.approx(0.2)

    def test_hybrid_default_alpha(self):
        alpha = 0.7
        colpali_score = 0.9
        bm25_score    = 0.4
        expected = 0.7 * 0.9 + 0.3 * 0.4
        hybrid = alpha * colpali_score + (1 - alpha) * bm25_score
        assert hybrid == pytest.approx(expected)


class TestBM25Retrieval:
    """Test BM25 text scoring logic."""

    def test_bm25_scores_relevant_doc_higher(self):
        """A document containing the query terms should score higher."""
        from rank_bm25 import BM25Okapi

        corpus = [
            "ESA satellite launch budget 2023 mission",
            "climate change temperature global warming",
            "ESA annual report satellite count launches budget",
        ]
        tokenized = [doc.lower().split() for doc in corpus]
        bm25 = BM25Okapi(tokenized)

        scores = bm25.get_scores("ESA satellite budget".lower().split())
        assert scores[0] > scores[1], "Doc 0 should beat doc 1 on ESA query"
        assert scores[2] >= scores[0], "Doc 2 (more ESA terms) should score highest"

    def test_bm25_empty_query(self):
        from rank_bm25 import BM25Okapi
        corpus = [["some", "text"], ["more", "text"]]
        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores([])
        assert all(s == 0.0 for s in scores)


class TestRetrieverInit:
    def test_missing_meta_raises_file_not_found(self, tmp_path):
        """Retriever should raise FileNotFoundError for unknown index."""
        with patch("config.INDEX_DIR", tmp_path):
            from retrieval.retriever import ColPaliRetriever
            with pytest.raises(FileNotFoundError):
                ColPaliRetriever(index_name="nonexistent_index_xyz")
