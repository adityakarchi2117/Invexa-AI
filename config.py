"""
Central configuration module for the Invoice Processing System.
Loads settings from environment variables with sensible defaults.
"""

import os
import shutil
import platform
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================
# Path Configuration
# ============================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLE_DIR = DATA_DIR / "sample_invoices"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, UPLOAD_DIR, SAMPLE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================
# Database Configuration
# ============================================
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'invoices.db'}")

# ============================================
# OCR Configuration
# ============================================
def _resolve_tesseract() -> str:
    """Find Tesseract binary: env var → well-known path → PATH lookup."""
    env_val = os.getenv("TESSERACT_CMD", "").strip()
    if env_val and os.path.isfile(env_val):
        return env_val
    # Well-known install locations
    if platform.system() == "Windows":
        for candidate in [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]:
            if os.path.isfile(candidate):
                return candidate
    # Fall back to PATH
    found = shutil.which("tesseract")
    return found or ""

TESSERACT_CMD = _resolve_tesseract()

# ============================================
# ML Model Configuration
# ============================================
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CLASSIFIER_MODEL_PATH = os.getenv(
    "CLASSIFIER_MODEL_PATH",
    str(MODELS_DIR / "expense_classifier.pkl")
)

# ============================================
# Vector Database Configuration
# ============================================
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", str(DATA_DIR / "faiss_index"))

# ============================================
# Server Configuration
# ============================================
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", "8501"))

# ============================================
# Fraud Detection Thresholds
# ============================================
DUPLICATE_SIMILARITY_THRESHOLD = 0.92
FRAUD_SCORE_HIGH_THRESHOLD = 0.7
FRAUD_SCORE_MEDIUM_THRESHOLD = 0.4
ANOMALY_CONTAMINATION = 0.1

# ============================================
# LLM Extraction Configuration
# ============================================
LLM_EXTRACTION_ENABLED = os.getenv("LLM_EXTRACTION_ENABLED", "true").lower() in ("true", "1", "yes")
LLM_CONFIDENCE_THRESHOLD = float(os.getenv("LLM_CONFIDENCE_THRESHOLD", "0.70"))
LLM_MAX_OCR_CHARS = int(os.getenv("LLM_MAX_OCR_CHARS", "8000"))

# ============================================
# Email Ingestion Configuration
# ============================================
EMAIL_IMAP_HOST = os.getenv("EMAIL_IMAP_HOST", "")
EMAIL_IMAP_USER = os.getenv("EMAIL_IMAP_USER", "")
EMAIL_IMAP_PASSWORD = os.getenv("EMAIL_IMAP_PASSWORD", "")
EMAIL_INBOX_DIR = DATA_DIR / "email_inbox"
EMAIL_INBOX_DIR.mkdir(parents=True, exist_ok=True)

# ============================================
# Expense Categories
# ============================================
EXPENSE_CATEGORIES = [
    "Travel",
    "Food & Dining",
    "Office Supplies",
    "Utilities",
    "Software & Subscriptions",
    "Professional Services",
    "Marketing",
    "Maintenance",
    "Telecommunications",
    "Miscellaneous",
]

# ============================================
# Logging Configuration
# ============================================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.getenv("LOG_FILE", str(LOGS_DIR / "app.log"))
