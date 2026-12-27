"""All settings live here. Values can be overridden with environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

DATA_DIR = BACKEND_DIR / "data"
STORE_DIR = BACKEND_DIR / "vector_store"
FRONTEND_DIST = BACKEND_DIR.parent / "frontend" / "dist"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")  # hybrid | dense | bm25
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.55"))
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "900"))
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")

CATEGORIES = {
    "sample_1.pdf": "Fixed Deposits & Wealth",
    "sample_2.pdf": "Payments, UPI & Refunds",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings & Banking",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC, Compliance & Security",
}
