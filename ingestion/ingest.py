"""
ingest.py
─────────
Indexes a directory of PDFs using ColPali multi-vector embeddings into Qdrant.

Pipeline:
  PDF → page images → ColPali patch embeddings → Qdrant multi-vector index
  + Optional text extraction for hybrid BM25 retrieval

Usage:
    python ingestion/ingest.py --pdf_dir data/ --index_name esa_who
    python ingestion/ingest.py --pdf_dir data/ --index_name esa_who --resume
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from ingestion.pdf_renderer import render_pdf_pages, get_page_count

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── ColPali model loader ───────────────────────────────────────────

def load_colpali_model(model_name: str):
    """Load ColPali or ColQwen2 model via colpali-engine."""
    logger.info(f"Loading ColPali model: {model_name}")
    try:
        # Try colpali-engine direct (preferred)
        from colpali_engine.models import (
            ColPali,
            ColPaliProcessor,
            ColQwen2,
            ColQwen2Processor,
        )
        import torch

        device = "cpu"
        logger.info(f"Using device: {device}")

        lower_name = model_name.lower()
        if "colqwen2" in lower_name:
            model_cls = ColQwen2
            processor_cls = ColQwen2Processor
        else:
            model_cls = ColPali
            processor_cls = ColPaliProcessor

        model = model_cls.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu",
        ).eval()
        processor = processor_cls.from_pretrained(model_name)
        return model, processor, device

    except ImportError as e:
        logger.warning(f"colpali-engine import failed: {e}. Trying byaldi wrapper...")
        try:
            from byaldi import RAGMultiModalModel
            import torch
        except ImportError as byaldi_err:
            raise RuntimeError(
                "Neither 'colpali_engine' nor 'byaldi' is installed. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from byaldi_err

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = RAGMultiModalModel.from_pretrained(model_name, device=device)
        return model, None, device
    except Exception as e:
        raise RuntimeError(
            f"Failed to load ColPali model '{model_name}'. "
            "If this is a Hugging Face access issue, run: hf auth login"
        ) from e


def embed_page_image(model, processor, image: Image.Image, device: str) -> np.ndarray:
    """
    Embed a single page image → (n_patches, embed_dim) numpy array.
    These multi-vector embeddings are what makes ColPali special:
    each patch independently attends to query patches via MaxSim.
    """
    if processor is None:
        raise RuntimeError(
            "byaldi fallback mode is not compatible with this custom embedding pipeline. "
            "Use colpali-engine backend for ingestion."
        )

    import torch

    with torch.no_grad():
        batch = processor.process_images([image]).to(device)
        embeddings = model(**batch)  # (1, n_patches, dim)
        # Return as float32 numpy for storage
        return embeddings[0].float().cpu().numpy()


def embed_query(model, processor, query: str, device: str) -> np.ndarray:
    """Embed a text query → (n_query_tokens, embed_dim) numpy array."""
    if processor is None:
        raise RuntimeError(
            "byaldi fallback mode is not compatible with this custom embedding pipeline. "
            "Use colpali-engine backend for ingestion."
        )

    import torch

    with torch.no_grad():
        batch = processor.process_queries([query]).to(device)
        embeddings = model(**batch)
        return embeddings[0].float().cpu().numpy()


# ── Text extraction for hybrid retrieval ──────────────────────────

def extract_page_text(pdf_path: Path, page_num: int) -> str:
    """Extract raw text from a page for BM25 indexing."""
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        page = doc[page_num - 1]  # 0-indexed
        text = page.get_text("text")
        doc.close()
        return text.strip()
    except Exception:
        return ""


# ── Qdrant client ─────────────────────────────────────────────────

def get_qdrant_client():
    """Return a Qdrant client based on config."""
    from qdrant_client import QdrantClient

    if config.QDRANT_MODE == "memory":
        logger.info("Using in-memory Qdrant (data not persisted between runs)")
        return QdrantClient(":memory:")
    elif config.QDRANT_MODE == "local":
        logger.info(f"Using local Qdrant at: {config.QDRANT_PATH}")
        return QdrantClient(path=config.QDRANT_PATH)
    else:
        logger.info(f"Connecting to Qdrant Cloud: {config.QDRANT_URL}")
        return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)


def create_collection(client, collection_name: str, embedding_dim: int):
    """Create or recreate a Qdrant collection for multi-vector ColPali embeddings."""
    from qdrant_client.models import (
        Distance, VectorParams, MultiVectorConfig, MultiVectorComparator
    )

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    # Multi-vector config: each point stores a matrix of patch embeddings
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=embedding_dim,
            distance=Distance.COSINE,
            multivector_config=MultiVectorConfig(
                comparator=MultiVectorComparator.MAX_SIM  # ColPali's MaxSim
            ),
        ),
    )
    logger.info(f"Created Qdrant collection '{collection_name}' (dim={embedding_dim}, MaxSim)")


def upsert_page(
    client,
    collection_name: str,
    point_id: int,
    embedding: np.ndarray,      # (n_patches, dim)
    metadata: dict,
    image_path: str,
):
    """Insert a single page embedding with metadata into Qdrant."""
    from qdrant_client.models import PointStruct

    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=point_id,
                vector=embedding.tolist(),  # list of patch vectors
                payload={**metadata, "image_path": image_path},
            )
        ],
    )


# ── Main ingestion pipeline ───────────────────────────────────────

def ingest_pdfs(
    pdf_dir: Path,
    index_name: str,
    model_name: str = config.COLPALI_MODEL,
    dpi: int = config.PDF_DPI,
    max_pages: int = config.MAX_PAGES_PER_DOC,
    resume: bool = False,
):
    """
    Full ingestion pipeline:
    1. Render PDF pages as images
    2. Embed with ColPali
    3. Upsert into Qdrant
    4. Save metadata manifest + BM25 text corpus
    """
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise ValueError(f"No PDF files found in {pdf_dir}")
    logger.info(f"Found {len(pdf_paths)} PDFs: {[p.name for p in pdf_paths]}")

    # Load model
    model, processor, device = load_colpali_model(model_name)

    # Output dirs
    img_dir = config.IMAGES_DIR / index_name
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.INDEX_DIR / f"{index_name}_manifest.json"
    bm25_path = config.INDEX_DIR / f"{index_name}_bm25.pkl"

    # Load existing manifest if resuming
    manifest = []
    processed_keys = set()
    if resume and manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        processed_keys = {(m["doc_name"], m["page_num"]) for m in manifest}
        logger.info(f"Resuming: {len(manifest)} pages already indexed")

    # Qdrant client
    client = get_qdrant_client()
    embedding_dim = None
    bm25_corpus: dict[int, str] = {}  # point_id → text

    point_id = len(manifest)

    for pdf_path in pdf_paths:
        doc_name = pdf_path.stem
        n_pages = get_page_count(pdf_path)
        logger.info(f"\n── {doc_name}: {n_pages} pages ──")

        pages_iter = render_pdf_pages(pdf_path, dpi=dpi, max_pages=max_pages)

        for page_num, img in tqdm(pages_iter, total=min(n_pages, max_pages), desc=doc_name):
            if resume and (doc_name, page_num) in processed_keys:
                continue

            # Save page image
            img_filename = f"{doc_name}_p{page_num:04d}.jpg"
            img_path = img_dir / img_filename
            img.save(img_path, "JPEG", quality=85)

            # Embed page with ColPali
            emb = embed_page_image(model, processor, img, device)  # (n_patches, dim)

            if embedding_dim is None:
                embedding_dim = emb.shape[-1]
                if not collection_exists(client, index_name):
                    create_collection(client, index_name, embedding_dim)

            # Extract text for BM25
            page_text = extract_page_text(pdf_path, page_num)

            metadata = {
                "doc_name": doc_name,
                "page_num": page_num,
                "pdf_path": str(pdf_path),
                "text_snippet": page_text[:500],  # store first 500 chars
            }

            upsert_page(client, index_name, point_id, emb, metadata, str(img_path))
            bm25_corpus[point_id] = page_text
            manifest.append({"id": point_id, **metadata, "image_path": str(img_path)})
            point_id += 1

    # Persist manifest
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Manifest saved: {manifest_path} ({len(manifest)} pages)")

    # Persist BM25 corpus
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25_corpus, f)
    logger.info(f"BM25 corpus saved: {bm25_path}")

    # Save Qdrant client reference path for retriever
    meta = {
        "index_name": index_name,
        "embedding_dim": embedding_dim,
        "model_name": model_name,
        "n_pages": len(manifest),
        "qdrant_mode": config.QDRANT_MODE,
        "qdrant_path": config.QDRANT_PATH,
    }
    meta_path = config.INDEX_DIR / f"{index_name}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"\n✓ Ingestion complete. {len(manifest)} pages indexed into '{index_name}'")
    return manifest


def collection_exists(client, name: str) -> bool:
    try:
        client.get_collection(name)
        return True
    except Exception:
        return False


# ── CLI ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into ColPali RAG index")
    parser.add_argument("--pdf_dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--index_name", type=str, required=True)
    parser.add_argument("--model", type=str, default=config.COLPALI_MODEL)
    parser.add_argument("--dpi", type=int, default=config.PDF_DPI)
    parser.add_argument("--max_pages", type=int, default=config.MAX_PAGES_PER_DOC)
    parser.add_argument("--resume", action="store_true", help="Skip already-indexed pages")
    args = parser.parse_args()

    t0 = time.time()
    ingest_pdfs(
        pdf_dir=args.pdf_dir,
        index_name=args.index_name,
        model_name=args.model,
        dpi=args.dpi,
        max_pages=args.max_pages,
        resume=args.resume,
    )
    logger.info(f"Total time: {time.time() - t0:.1f}s")
