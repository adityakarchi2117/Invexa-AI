"""
Logging Configuration — structured, per-domain Loguru sinks with
sink-level secret redaction and diagnose=False for production safety.

Usage:
    from backend.logging_config import setup_logging
    setup_logging()                    # call once at app startup

All modules that already use `from loguru import logger` will
automatically pick up these sinks.
"""

import os
import re
import sys
from pathlib import Path
from loguru import logger

import config

# ============================================
# Secret Redaction Filter
# ============================================

# Patterns that look like API keys, passwords, tokens
_SECRET_PATTERNS = [
    re.compile(r"(gsk_)[A-Za-z0-9]{20,}", re.ASCII),          # Groq keys
    re.compile(r"(sk-)[A-Za-z0-9]{20,}", re.ASCII),            # OpenAI keys
    re.compile(r"(AIza)[A-Za-z0-9_-]{30,}", re.ASCII),         # Google API keys
    re.compile(r"(?i)(password|passwd|secret|token)[\s=:]+\S+"),
]


def _redact(message: str) -> str:
    """Replace anything that looks like a secret with ***REDACTED***."""
    for pattern in _SECRET_PATTERNS:
        message = pattern.sub(r"\1***REDACTED***", message)
    return message


class RedactingSink:
    """Wraps a Loguru sink to redact secrets before writing."""

    def __init__(self, sink):
        self._sink = sink

    def write(self, message):
        redacted = _redact(str(message))
        self._sink.write(redacted)

    def flush(self):
        if hasattr(self._sink, "flush"):
            self._sink.flush()


# ============================================
# Domain Log Sinks
# ============================================

# Each domain gets its own log file for easier debugging.
_DOMAIN_SINKS = {
    "extraction": "extraction.log",
    "ocr":        "ocr.log",
    "fraud":      "fraud.log",
    "database":   "database.log",
    "api":        "api.log",
    "ingestion":  "ingestion.log",
    "rag":        "rag.log",
}


def _domain_filter(domain: str):
    """Create a filter function that only passes records from the given domain."""
    prefix = f"backend.{domain}"

    def _filter(record):
        return record["name"].startswith(prefix)

    return _filter


# ============================================
# Setup
# ============================================

def setup_logging(level: str | None = None) -> None:
    """
    Configure Loguru with:
    - stderr console sink (all domains, coloured)
    - per-domain file sinks with rotation
    - main app.log catching everything
    - secret redaction on all file sinks
    - diagnose=False (no leaking of locals in tracebacks)
    """
    level = (level or config.LOG_LEVEL).upper()
    logs_dir = Path(config.LOGS_DIR)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Remove Loguru's default stderr handler
    logger.remove()

    # Console sink — human-readable, coloured, redacted
    logger.add(
        RedactingSink(sys.stderr),
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
        diagnose=False,
    )

    # Main catch-all file sink
    logger.add(
        RedactingSink(open(logs_dir / "app.log", "a", encoding="utf-8")),
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} — {message}",
        rotation="10 MB",
        retention="30 days",
        diagnose=False,
    )

    # Per-domain sinks
    for domain, filename in _DOMAIN_SINKS.items():
        log_path = logs_dir / filename
        logger.add(
            RedactingSink(open(log_path, "a", encoding="utf-8")),
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} — {message}",
            filter=_domain_filter(domain),
            rotation="5 MB",
            retention="14 days",
            diagnose=False,
        )

    logger.info(f"Logging initialised — level={level}, logs_dir={logs_dir}")
