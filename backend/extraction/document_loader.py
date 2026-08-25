"""
Document Loader — unified entry point for loading invoice documents.

Handles:
- Single-page images (PNG, JPG, JPEG, BMP, TIFF, WebP)
- Multi-page PDFs (rendered to images via PyMuPDF)
- Unicode file paths (cv2.imread workaround)

Returns a list of NumPy image arrays (one per page), ready for
the preprocessor + OCR pipeline.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image
from loguru import logger

# Supported image extensions (case-insensitive)
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
_PDF_EXTENSIONS = {".pdf"}


def _imread_unicode(path: str) -> np.ndarray:
    """
    Read an image from a possibly-Unicode file path.

    cv2.imread silently fails on non-ASCII paths on Windows.
    This workaround reads the file as raw bytes and decodes via imdecode.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    raw = path_obj.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def _load_pdf_pages(path: str) -> list[np.ndarray]:
    """
    Render each page of a PDF to a NumPy image array.

    Uses PyMuPDF (fitz) for fast, dependency-light rendering.
    Falls back to a helpful error if PyMuPDF is not installed.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError(
            "PyMuPDF (pymupdf) is required for PDF support. "
            "Install it with: pip install pymupdf"
        )

    if not os.path.isfile(path):
        raise FileNotFoundError(f"PDF file not found: {path}")

    doc = fitz.open(path)
    pages: list[np.ndarray] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        # Render at 2x resolution (300 DPI equivalent for letter-size)
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        # Convert to NumPy array (RGB)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        # Convert RGB → BGR for OpenCV compatibility
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        pages.append(img)

        logger.debug(
            f"PDF page {page_num + 1}/{len(doc)} rendered: "
            f"{pix.width}x{pix.height}"
        )

    doc.close()

    if not pages:
        raise ValueError(f"PDF has no pages: {path}")

    logger.info(f"Loaded PDF with {len(pages)} page(s): {path}")
    return pages


def _load_image(path: str) -> list[np.ndarray]:
    """Load a single image file and return as a one-element list."""
    img = _imread_unicode(path)
    logger.info(f"Loaded image: {path} ({img.shape[1]}x{img.shape[0]})")
    return [img]


def load_document(source: Union[str, Path, np.ndarray, Image.Image]) -> list[np.ndarray]:
    """
    Load a document from any supported source.

    Args:
        source: One of:
            - str / Path: file path to an image or PDF
            - np.ndarray: already-loaded image (returned as-is in a list)
            - PIL.Image: converted to BGR NumPy array

    Returns:
        List of NumPy arrays in BGR colour space, one per page.

    Raises:
        FileNotFoundError: if the file doesn't exist
        ValueError: if the file type is unsupported or decoding fails
        ImportError: if PDF support is requested but PyMuPDF is missing
    """
    # Already a NumPy array
    if isinstance(source, np.ndarray):
        return [source]

    # PIL Image
    if isinstance(source, Image.Image):
        arr = np.array(source)
        if len(arr.shape) == 3 and arr.shape[2] >= 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return [arr]

    # File path
    path = str(source)
    ext = Path(path).suffix.lower()

    if ext in _PDF_EXTENSIONS:
        return _load_pdf_pages(path)
    elif ext in _IMAGE_EXTENSIONS:
        return _load_image(path)
    else:
        # Try as image anyway — some invoices have odd extensions
        try:
            return _load_image(path)
        except (ValueError, FileNotFoundError):
            raise ValueError(
                f"Unsupported file type '{ext}' for: {path}. "
                f"Supported: {sorted(_IMAGE_EXTENSIONS | _PDF_EXTENSIONS)}"
            )


def load_document_batch(paths: list[Union[str, Path]]) -> list[tuple[str, list[np.ndarray]]]:
    """
    Load multiple documents, returning (path, pages) tuples.

    Skips files that fail to load (logs a warning instead of crashing).
    """
    results: list[tuple[str, list[np.ndarray]]] = []
    for path in paths:
        try:
            pages = load_document(path)
            results.append((str(path), pages))
        except Exception as e:
            logger.warning(f"Failed to load {path}: {e}")
    return results
