"""
retriever.py
────────────
Multi-modal retriever combining:
  • ColPali late-interaction MaxSim  (primary)
  • BM25 text search                 (optional hybrid mode)

Usage:
    from retrieval.retriever import ColPaliRetriever

    retriever = ColPaliRetriever(index_name="esa_who")
    results   = retriever.search("What was the ESA budget in 2023?", top_k=5)
    # → list[PageResult]
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from retrieval._compat import check_colpali_compatibility

logger = logging.getLogger(__name__)


@dataclass
class PageResult:
    point_id:      int
    doc_name:      str
    page_num:      int
    image_path:    str
    text_snippet:  str
    colpali_score: float
    bm25_score:    float = 0.0
    hybrid_score:  float = 0.0

    @property
    def citation(self) -> str:
        return f"{self.doc_name}, page {self.page_num}"

    def get_image(self) -> Optional[Image.Image]:
        try:
            return Image.open(self.image_path)
        except Exception:
            return None


class ColPaliRetriever:
    """
    Retriever wrapping Qdrant multi-vector search (ColPali MaxSim)
    with optional BM25 hybrid fusion.
    """

    def __init__(
        self,
        index_name: str,
        hybrid_alpha: float = config.HYBRID_ALPHA,
        model_name: str | None = None,
    ):
        self.index_name   = index_name
        self.hybrid_alpha = hybrid_alpha

        meta_path = config.INDEX_DIR / f"{index_name}_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Index metadata not found: {meta_path}\n"
                f"Run: python ingestion/ingest.py --index_name {index_name}"
            )
        with open(meta_path) as f:
            self.meta = json.load(f)

        self.model_name = model_name or self.meta.get("model_name", config.COLPALI_MODEL)
        self._model     = None
        self._processor = None
        self._device    = None
        self._qdrant    = None
        self._bm25      = None
        self._manifest  = None

        logger.info(
            f"ColPaliRetriever ready — index='{index_name}' "
            f"({self.meta.get('n_pages', '?')} pages)"
        )

    # ── Lazy properties ───────────────────────────────────────────

    @property
    def model(self):
        if self._model is None:
            self._model, self._processor, self._device = self._load_model()
        return self._model

    @property
    def processor(self):
        _ = self.model
        return self._processor

    @property
    def device(self):
        _ = self.model
        return self._device

    @property
    def qdrant(self):
        if self._qdrant is None:
            self._qdrant = self._load_qdrant()
        return self._qdrant

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = self._load_bm25()
        return self._bm25

    @property
    def manifest(self) -> list[dict]:
        if self._manifest is None:
            mpath = config.INDEX_DIR / f"{self.index_name}_manifest.json"
            with open(mpath) as f:
                self._manifest = json.load(f)
        return self._manifest

    # ── Loaders ───────────────────────────────────────────────────

    def _load_model(self):
        check_colpali_compatibility()          # clear error before cryptic crash

        # Set Hub timeouts before importing transformers/colpali modules.
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = str(config.HF_HUB_DOWNLOAD_TIMEOUT)
        os.environ["HF_HUB_ETAG_TIMEOUT"] = str(config.HF_HUB_ETAG_TIMEOUT)

        # Also update already-imported hub constants in this process.
        try:
            import huggingface_hub.constants as hf_consts
            hf_consts.HF_HUB_DOWNLOAD_TIMEOUT = config.HF_HUB_DOWNLOAD_TIMEOUT
            hf_consts.HF_HUB_ETAG_TIMEOUT = config.HF_HUB_ETAG_TIMEOUT
        except Exception:
            pass

        import torch
        from colpali_engine.models import (
            ColPali,
            ColPaliProcessor,
            ColQwen2,
            ColQwen2Processor,
        )
        from transformers.utils.import_utils import is_flash_attn_2_available

        device = "cuda" if torch.cuda.is_available() else (
                  "mps"  if torch.backends.mps.is_available() else "cpu")
        logger.info(f"Loading {self.model_name} on {device}…")

        lower_name = self.model_name.lower()
        if "colqwen2" in lower_name:
            model_cls = ColQwen2
            processor_cls = ColQwen2Processor
        else:
            model_cls = ColPali
            processor_cls = ColPaliProcessor

        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model_kwargs = {
            "torch_dtype": dtype,
            "device_map": device,
        }
        if device == "cuda" and is_flash_attn_2_available():
            model_kwargs["attn_implementation"] = "flash_attention_2"

        try:
            model = model_cls.from_pretrained(
                self.model_name,
                **model_kwargs,
            ).eval()
            processor = processor_cls.from_pretrained(self.model_name)
        except Exception as e:
            raise RuntimeError(
                f"Model load failed: {e}\n\n"
                "Possible causes:\n"
                "  1. Version mismatch  — run: python check_env.py\n"
                "  2. Not enough RAM    — try COLPALI_MODEL=vidore/colpali-v1.2 in .env\n"
                "  3. HuggingFace auth  — run: huggingface-cli login\n"
                "  4. Mac + torch 2.6   — downgrade: pip install torch==2.5.1\n"
            ) from e

        logger.info(f"Model loaded on {device}")
        return model, processor, device

    def _load_qdrant(self):
        from qdrant_client import QdrantClient
        mode = self.meta.get("qdrant_mode", config.QDRANT_MODE)
        if mode == "memory":
            logger.warning(
                "Index was built with in-memory Qdrant — rebuilding from manifest. "
                "Set QDRANT_MODE=local in .env for persistence."
            )
            return self._rebuild_in_memory()
        elif mode == "local":
            return QdrantClient(path=self.meta.get("qdrant_path", config.QDRANT_PATH))
        else:
            return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)

    def _rebuild_in_memory(self):
        from qdrant_client import QdrantClient
        from qdrant_client.models import (
            Distance, VectorParams, MultiVectorConfig, MultiVectorComparator, PointStruct
        )
        import torch

        client = QdrantClient(path="./qdrant_db")
        dim    = self.meta["embedding_dim"]
        client.create_collection(
            collection_name=self.index_name,
            vectors_config=VectorParams(
                size=dim,
                distance=Distance.COSINE,
                multivector_config=MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM),
            ),
        )
        logger.info(f"Rebuilding in-memory index from {len(self.manifest)} pages…")
        for item in self.manifest:
            img = Image.open(item["image_path"])
            with torch.no_grad():
                batch = self.processor.process_images([img]).to(self.device)
                emb   = self.model(**batch)[0].float().cpu().numpy()
            client.upsert(
                collection_name=self.index_name,
                points=[PointStruct(
                    id=item["id"],
                    vector=emb.tolist(),
                    payload={k: v for k, v in item.items() if k != "id"},
                )],
            )
        return client

    def _load_bm25(self):
        bm25_path = config.INDEX_DIR / f"{self.index_name}_bm25.pkl"
        if not bm25_path.exists():
            logger.warning("BM25 corpus not found — hybrid will fall back to ColPali only")
            return None
        with open(bm25_path, "rb") as f:
            corpus: dict[int, str] = pickle.load(f)
        from rank_bm25 import BM25Okapi
        import nltk
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        sorted_ids = sorted(corpus.keys())
        bm25 = BM25Okapi([corpus[i].lower().split() for i in sorted_ids])
        return {"bm25": bm25, "ids": sorted_ids}

    # ── Search ────────────────────────────────────────────────────

    def embed_query(self, query: str) -> np.ndarray:
        import torch
        with torch.no_grad():
            batch = self.processor.process_queries([query]).to(self.device)
            return self.model(**batch)[0].float().cpu().numpy()

    def search(
        self,
        query: str,
        top_k: int  = config.TOP_K,
        mode: str   = "colpali",
    ) -> list[PageResult]:
        if mode == "bm25":
            return self._bm25_search(query, top_k)
        elif mode == "hybrid":
            return self._hybrid_search(query, top_k)
        else:
            return self._colpali_search(query, top_k)

    def _colpali_search(self, query: str, top_k: int) -> list[PageResult]:
        q_emb = self.embed_query(query)
        hits  = self.qdrant.query_points(
            collection_name=self.index_name,
            query=q_emb.tolist(),
            limit=top_k,
        ).points
        return [
            PageResult(
                point_id=h.id,
                doc_name=h.payload.get("doc_name", ""),
                page_num=h.payload.get("page_num", 0),
                image_path=h.payload.get("image_path", ""),
                text_snippet=h.payload.get("text_snippet", ""),
                colpali_score=float(h.score),
                hybrid_score=float(h.score),
            )
            for h in hits
        ]

    def _bm25_search(self, query: str, top_k: int) -> list[PageResult]:
        if not self.bm25:
            return self._colpali_search(query, top_k)
        tokens  = query.lower().split()
        scores  = self.bm25["bm25"].get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:top_k]
        by_id   = {m["id"]: m for m in self.manifest}
        return [
            PageResult(
                point_id=self.bm25["ids"][i],
                doc_name=by_id.get(self.bm25["ids"][i], {}).get("doc_name", ""),
                page_num=by_id.get(self.bm25["ids"][i], {}).get("page_num", 0),
                image_path=by_id.get(self.bm25["ids"][i], {}).get("image_path", ""),
                text_snippet=by_id.get(self.bm25["ids"][i], {}).get("text_snippet", ""),
                colpali_score=0.0,
                bm25_score=float(scores[i]),
                hybrid_score=float(scores[i]),
            )
            for i in top_idx
        ]

    def _hybrid_search(self, query: str, top_k: int) -> list[PageResult]:
        fetch_k = top_k * 2
        cp_res  = self._colpali_search(query, fetch_k)
        if not self.bm25:
            return cp_res[:top_k]
        bm_res = self._bm25_search(query, fetch_k)

        def norm(vals):
            mn, mx = min(vals), max(vals)
            return [1.0] * len(vals) if mx == mn else [(v - mn) / (mx - mn) for v in vals]

        cp_norm = norm([r.colpali_score for r in cp_res])
        bm_norm = norm([r.bm25_score    for r in bm_res])

        fused: dict[int, PageResult] = {}
        for r, s in zip(cp_res, cp_norm):
            r.colpali_score = s
            fused[r.point_id] = r
        for r, s in zip(bm_res, bm_norm):
            r.bm25_score = s
            if r.point_id in fused:
                fused[r.point_id].bm25_score = s
            else:
                fused[r.point_id] = r

        a = self.hybrid_alpha
        for r in fused.values():
            r.hybrid_score = a * r.colpali_score + (1 - a) * r.bm25_score

        return sorted(fused.values(), key=lambda x: x.hybrid_score, reverse=True)[:top_k]

    def list_documents(self) -> list[str]:
        return sorted({m["doc_name"] for m in self.manifest})


# Backward-compatible alias used by older scripts/imports.
Retriever = ColPaliRetriever