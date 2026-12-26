"""
Application Security Utilities:
  - Sliding-window rate limiter
  - Secure file upload validation (extension, size cap, magic bytes, path traversal)
  - Symmetric field encryption helper (Fernet from `cryptography`)
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, Optional, Set, Tuple

from cryptography.fernet import Fernet, InvalidToken

ALLOWED_UPLOAD_EXTENSIONS: Set[str] = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))  # 15 MB default

# Magic-byte signatures for supported invoice file formats
_MAGIC_SIGNATURES: Dict[str, Tuple[bytes, ...]] = {
    ".pdf": (b"%PDF-",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".bmp": (b"BM",),
    ".tiff": (b"II*\x00", b"MM\x00*"),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".webp": (b"RIFF",),
}


def validate_upload_file(
    filename: str,
    content: bytes,
    allowed_extensions: Optional[Set[str]] = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Tuple[bool, Optional[str]]:
    """
    Validate an uploaded invoice file for:
      - safe filename (no path traversal / null bytes)
      - allowed extension
      - non-empty and within size limit
      - magic-byte header matches declared extension
    """
    allowed = allowed_extensions or ALLOWED_UPLOAD_EXTENSIONS
    if not filename or "\x00" in filename:
        return False, "invalid_filename"
    if ".." in filename or "/" in filename or "\\" in filename:
        # Check basename differs from raw filename to flag path traversal attempts
        if Path(filename).name != filename:
            return False, "path_traversal_detected"

    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        return False, f"unsupported_extension:{ext or 'none'}"

    if not content:
        return False, "empty_file"
    if len(content) > max_bytes:
        return False, f"file_too_large:{len(content)}"

    sigs = _MAGIC_SIGNATURES.get(ext)
    if sigs:
        header = content[:16]
        if not any(header.startswith(sig) for sig in sigs):
            return False, f"magic_byte_mismatch:{ext}"
        if ext == ".webp" and content[8:12] != b"WEBP":
            return False, "magic_byte_mismatch:.webp"

    # Reject obvious embedded scripts/executables inside PDF uploads heuristically
    if ext == ".pdf" and re.search(rb"/JavaScript|/JS\s|/Launch\b", content[:65536]):
        return False, "suspicious_pdf_active_content"

    return True, None


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter with bounded key eviction."""

    def __init__(self, max_requests: int = 120, window_seconds: int = 60, max_keys: int = 10000):
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self.max_keys = max(100, int(max_keys))
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._ops = 0

    def _evict_stale(self, cutoff: float) -> None:
        stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for k in stale:
            self._buckets.pop(k, None)
        # Hard cap if still oversized (e.g., spoofed IP flood)
        if len(self._buckets) >= self.max_keys:
            by_oldest = sorted(
                self._buckets.items(),
                key=lambda item: item[1][-1] if item[1] else 0.0,
            )
            drop_n = len(self._buckets) - self.max_keys + max(1, self.max_keys // 10)
            for k, _ in by_oldest[:drop_n]:
                self._buckets.pop(k, None)

    def allow(self, key: str, now: Optional[float] = None) -> Tuple[bool, int]:
        """
        Check if `key` may perform a request.
        Returns `(allowed, remaining_requests_in_window)`.
        """
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self.window_seconds
        with self._lock:
            self._ops += 1
            if self._ops % 256 == 0 or len(self._buckets) >= self.max_keys:
                self._evict_stale(cutoff)
            dq = self._buckets[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False, 0
            dq.append(ts)
            return True, self.max_requests - len(dq)

    def reset(self, key: Optional[str] = None) -> None:
        with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize CSV formula injection (CWE-1236) on untrusted string cells."""
    if not isinstance(value, str):
        return value
    if value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


class FieldEncryptor:
    """
    Authenticated symmetric encryption (Fernet: AES-128-CBC + HMAC-SHA256)
    for sensitive invoice fields / secrets at rest.
    """

    def __init__(self, key: Optional[bytes] = None):
        env_key = os.getenv("INVEXA_ENCRYPTION_KEY", "").strip()
        if key is not None:
            self._fernet = Fernet(key)
        elif env_key:
            self._fernet = Fernet(env_key.encode("utf-8"))
        else:
            # Generate ephemeral key for dev/testing; production MUST supply INVEXA_ENCRYPTION_KEY
            self._fernet = Fernet(Fernet.generate_key())

    @staticmethod
    def generate_key() -> str:
        return Fernet.generate_key().decode("ascii")

    def encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt(self, ciphertext: str) -> Optional[str]:
        try:
            return self._fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError, TypeError):
            return None
