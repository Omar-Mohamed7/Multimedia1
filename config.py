"""
config.py – Central configuration loaded from .env
All modules import from here; no scattered os.getenv calls.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Configure HF Hub timeouts early so downstream imports pick these defaults.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "180")

# ── Paths ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR     = PROJECT_ROOT / "data"
IMAGES_DIR   = PROJECT_ROOT / "images"
INDEX_DIR    = PROJECT_ROOT / "qdrant_storage"

DATA_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

# ── Model ─────────────────────────────────────────────────────────
COLPALI_MODEL  = os.getenv("COLPALI_MODEL", "vidore/colqwen2-v1.5")
VLM_PROVIDER   = os.getenv("VLM_PROVIDER", "gemini")
VLM_MODEL      = os.getenv("VLM_MODEL", "gemini-1.5-pro")

# ── API keys ──────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ── Qdrant ────────────────────────────────────────────────────────
QDRANT_MODE    = os.getenv("QDRANT_MODE", "local")    # memory | local | cloud
QDRANT_PATH    = os.getenv("QDRANT_PATH", str(INDEX_DIR))
QDRANT_URL     = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

# ── Ingestion ─────────────────────────────────────────────────────
PDF_DPI            = int(os.getenv("PDF_DPI", "150"))
MAX_PAGES_PER_DOC  = int(os.getenv("MAX_PAGES_PER_DOC", "200"))

# ── Retrieval ─────────────────────────────────────────────────────
TOP_K          = int(os.getenv("TOP_K", "5"))
HYBRID_ALPHA   = float(os.getenv("HYBRID_ALPHA", "0.7"))  # ColPali weight

# ── Hugging Face networking ───────────────────────────────────────
HF_HUB_DOWNLOAD_TIMEOUT = int(os.getenv("HF_HUB_DOWNLOAD_TIMEOUT", "180"))
HF_HUB_ETAG_TIMEOUT     = int(os.getenv("HF_HUB_ETAG_TIMEOUT", "180"))
