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
    re.compile(r"(gsk_)[A-Za-z0-9]{16,}", re.ASCII),          # Groq keys
    re.compile(r"(sk-)[A-Za-z0-9]{16,}", re.ASCII),            # OpenAI keys
    re.compile(r"(AIza)[A-Za-z0-9_-]{24,}", re.ASCII),         # Google API keys
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"),        # Bearer tokens
    re.compile(r"(?i)(password|passwd|secret|token|api[_\-]?key)([\s=:]+)\S+"),
]


def _redact(message: str) -> str:
    """Replace anything that looks like a secret with ***REDACTED***."""
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            message = pattern.sub(r"\1\2***REDACTED***", message)
        else:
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

def _redact_record(record) -> None:
    """Loguru patcher that redacts secrets before writing to any sink."""
    record["message"] = _redact(str(record["message"]))


def setup_logging(level: str | None = None) -> None:
    """
    Configure Loguru with:
    - global patcher redacting secrets before any sink writes
    - stderr console sink (all domains, coloured)
    - per-domain rotating file sinks (UTF-8, managed handles)
    - main app.log catching everything
    - diagnose=False (no leaking of locals in tracebacks)
    """
    level = (level or config.LOG_LEVEL).upper()
    logs_dir = Path(config.LOGS_DIR)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Remove Loguru's default stderr handler and install secret-redacting patcher
    logger.remove()
    logger.configure(patcher=_redact_record)

    # Console sink — human-readable, coloured, redacted via patcher
    logger.add(
        sys.stderr,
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

    # Main catch-all rotating file sink (path string allows rotation/retention)
    logger.add(
        str(logs_dir / "app.log"),
        level=level,
        encoding="utf-8",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} — {message}",
        rotation="10 MB",
        retention="30 days",
        diagnose=False,
    )

    # Per-domain rotating file sinks
    for domain, filename in _DOMAIN_SINKS.items():
        log_path = logs_dir / filename
        logger.add(
            str(log_path),
            level=level,
            encoding="utf-8",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} — {message}",
            filter=_domain_filter(domain),
            rotation="5 MB",
            retention="14 days",
            diagnose=False,
        )

    logger.info(f"Logging initialised — level={level}, logs_dir={logs_dir}")
