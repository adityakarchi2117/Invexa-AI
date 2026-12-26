"""
FastAPI Backend — RESTful API for the Invoice Processing System.

Endpoints:
  POST /api/upload          - Upload and process an invoice document
  POST /api/upload-bulk     - Bulk upload multiple invoices
  POST /api/upload-csv      - Import invoices from CSV dataset
  GET  /api/invoices        - List all invoices with filters
  GET  /api/invoices/{id}   - Get invoice by ID
  POST /api/fraud-check     - Run fraud analysis on invoice
  POST /api/query           - Natural language query (RAG)
  GET  /api/analytics       - Dashboard analytics data
  GET  /api/metrics         - System performance metrics
  GET  /api/export          - Export invoices to CSV/Excel
  GET  /api/vendor-clusters - Vendor clustering analysis
  GET  /api/invoices/review-queue     - Human review queue (low confidence)
  PATCH /api/invoices/{id}/correct    - Accept human corrections
  GET  /api/invoices/{id}/recurring   - Recurring invoice detection
  POST /api/ingest-email              - Trigger email ingestion
  DELETE /api/invoices/{id} - Delete invoice
  DELETE /api/invoices      - Clear all data
  GET  /api/health          - Health check
"""
import os
import io
import csv
import json
import time
import shutil
import asyncio
import threading
import uuid
from datetime import datetime
from typing import Optional, List
from pathlib import Path

from fastapi import Depends, FastAPI, UploadFile, File, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from loguru import logger
from PIL import Image

import config
from backend.logging_config import setup_logging
from backend.perf_monitor import perf_monitor
from backend.api.security_router import (
    event_writer as _event_writer,
    rag_gateway as _rag_gateway,
    require_permission,
    router as security_router,
    security_store as _security_store,
)
from backend.security.event_schema import EventSeverity, EventType, SecurityEvent
from backend.security.rate_limiter import (
    MAX_UPLOAD_BYTES,
    SlidingWindowRateLimiter,
    sanitize_csv_cell,
    validate_upload_file,
)
from backend.database.db_manager import DatabaseManager
from backend.extraction.preprocessor import ImagePreprocessor
from backend.extraction.ocr_engine import OCREngine
from backend.extraction.field_extractor import FieldExtractor
from backend.extraction.layoutlm_extractor import LayoutLMExtractor
from backend.extraction.llm_refiner import LLMRefiner
from backend.fraud_detection.fraud_scorer import FraudScorer
from backend.fraud_detection.vendor_clustering import VendorClusterAnalyzer
from backend.classification.classifier import ExpenseClassifier
from backend.embeddings.embedding_engine import EmbeddingEngine
from backend.rag.rag_pipeline import RAGPipeline


# ============================
# App Initialization
# ============================

app = FastAPI(
    title="Intelligent Invoice Processing System",
    description="AI-powered invoice OCR, fraud detection, and analytics",
    version="2.0.0",
)

_allowed_origins = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Correlation-ID", "X-API-Key"],
)

_rate_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.getenv("RATE_LIMIT_PER_MINUTE", "120")),
    window_seconds=60,
)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.include_router(security_router)


@app.middleware("http")
async def security_telemetry_middleware(request: Request, call_next):
    import re
    t_start = time.perf_counter()
    raw_corr = request.headers.get("X-Correlation-ID", "")
    corr_id = raw_corr if re.fullmatch(r"[A-Za-z0-9\-_]{1,64}", raw_corr) else uuid.uuid4().hex[:16]
    client_ip = request.client.host if request.client else "unknown"
    path = request.url.path

    # Rate limit API endpoints (skip lightweight health/docs checks)
    if path.startswith("/api/") and path not in ("/api/health", "/api"):
        allowed, remaining = _rate_limiter.allow(f"{client_ip}:{request.method}")
        if not allowed:
            _event_writer.enqueue(SecurityEvent(
                source="api_gateway",
                event_type=EventType.API_REQUEST.value,
                actor_id=client_ip,
                source_ip=client_ip,
                resource_id=path,
                correlation_id=corr_id,
                severity=EventSeverity.MEDIUM,
                outcome="denied",
                metadata={"method": request.method, "reason": "rate_limit_exceeded"},
            ))
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded."})
    else:
        remaining = -1

    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    response.headers["X-Correlation-ID"] = corr_id
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if remaining >= 0:
        response.headers["X-RateLimit-Remaining"] = str(remaining)

    if path.startswith("/api/"):
        perf_monitor.record(path, elapsed_ms, response.status_code)

    # Non-blocking buffered event ingestion (prevents synchronous SQLite write per request)
    if path.startswith("/api/") and path not in ("/api/health", "/api", "/api/security/events", "/api/perf"):
        sev = EventSeverity.INFO
        outcome = "success" if response.status_code < 400 else "failure"
        if response.status_code == 403:
            sev = EventSeverity.MEDIUM
            outcome = "denied"
        elif response.status_code >= 500:
            sev = EventSeverity.HIGH
        _event_writer.enqueue(SecurityEvent(
            source="fastapi",
            event_type=EventType.API_REQUEST.value,
            actor_id=client_ip,
            source_ip=client_ip,
            resource_id=path,
            correlation_id=corr_id,
            severity=sev,
            outcome=outcome,
            metadata={"method": request.method, "status_code": response.status_code},
        ))
    return response


@app.get("/")
async def root():
    """Basic landing endpoint for browser checks."""
    return {
        "status": "ok",
        "service": "Invoice Processing API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api")
async def api_root():
    """API landing endpoint for convenience and browser smoke checks."""
    return {
        "status": "ok",
        "message": "Invoice Processing API is running",
        "endpoints": {
            "health": "/api/health",
            "upload": "/api/upload",
            "analytics": "/api/analytics",
            "metrics": "/api/metrics",
            "query": "/api/query",
        },
    }

# Configure logging
logger.add(
    config.LOG_FILE,
    rotation="10 MB",
    retention="30 days",
    level=config.LOG_LEVEL,
)

# ============================
# Service Instances
# ============================

db = DatabaseManager()
db.init_db()

preprocessor = ImagePreprocessor()
ocr_engine = OCREngine(prefer="easyocr")
field_extractor = FieldExtractor()
layoutlm_extractor = LayoutLMExtractor()
llm_refiner = LLMRefiner()
fraud_scorer = FraudScorer()
classifier = ExpenseClassifier()
embedding_engine = EmbeddingEngine()
rag_pipeline = RAGPipeline(embedding_engine=embedding_engine, db_manager=db)
vendor_cluster = VendorClusterAnalyzer()

# Load classifier if model exists
classifier.load()
# Load autoencoder if model exists
fraud_scorer.autoencoder_detector.load()


# ============================
# Pydantic Models
# ============================

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class FraudCheckRequest(BaseModel):
    invoice_id: int


# ============================
# Helper Functions
# ============================

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}


def _safe_upload_name(file_name: str, file_ext: str) -> str:
    """Generate a collision-resistant filename under uploads directory."""
    stem = Path(file_name).stem
    safe_stem = "".join(ch for ch in stem if ch.isalnum() or ch in ("-", "_"))[:80] or "invoice"
    ts = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    return f"{safe_stem}_{ts}_{uuid.uuid4().hex[:8]}{file_ext}"


def _merge_extracted_fields(base: dict, overlay: dict) -> dict:
    """Merge two extraction outputs, keeping the stronger OCR/regex result as the default."""
    merged = dict(base or {})
    overlay = overlay or {}

    base_conf = dict(merged.get("field_confidences") or {})
    overlay_conf = dict(overlay.get("field_confidences") or {})

    for key, value in overlay.items():
        if key in {"field_confidences", "extraction_method"}:
            continue

        if value in (None, "", []):
            continue

        existing = merged.get(key)
        if existing in (None, "", []):
            merged[key] = value

    for key, value in overlay_conf.items():
        base_conf[key] = max(float(base_conf.get(key, 0.0)), float(value or 0.0))

    if base_conf or overlay_conf:
        merged["field_confidences"] = base_conf

    merged["extraction_method"] = "hybrid" if overlay else merged.get("extraction_method", "ocr")
    return merged


def _score_ocr_result(text: str, confidence: float, detections: list) -> float:
    """Score OCR output so we can choose the best of raw vs preprocessed images."""
    clean_text = (text or "").strip()
    if not clean_text:
        return 0.0

    token_count = len([token for token in clean_text.split() if token.strip()])
    line_count = clean_text.count("\n") + 1
    detection_count = len(detections or [])

    return (
        len(clean_text) * 0.25
        + token_count * 1.4
        + line_count * 2.0
        + detection_count * 0.5
        + float(confidence or 0.0) * 50.0
    )


def _run_best_ocr(image, ocr_backend: str) -> tuple:
    """Run OCR on the image. Avoids redundant second-pass OCR when raw image yields good text."""
    raw_text, raw_conf, raw_det = "", 0.0, []
    try:
        raw_result = ocr_engine.extract_text(image, backend=ocr_backend)
        raw_text, raw_conf, raw_det = _normalize_ocr_result(raw_result)

        # Fast path: if raw OCR has usable text (>= 60 chars and >= 0.50 conf, or >= 200 chars), return immediately!
        if raw_text and ((raw_conf >= 0.50 and len(raw_text) >= 60) or len(raw_text) >= 200):
            logger.info(
                f"Selected raw OCR via fast-path: confidence={raw_conf:.3f}, text_len={len(raw_text)}"
            )
            return raw_text, raw_conf, raw_det
    except Exception as exc:
        logger.warning(f"Raw OCR attempt failed: {exc}")

    # Fallback to preprocessed image only if raw OCR was poor
    try:
        processed_image = preprocessor.preprocess(image, do_denoise=False)
        processed_result = ocr_engine.extract_text(processed_image, backend=ocr_backend)
        proc_text, proc_conf, proc_det = _normalize_ocr_result(processed_result)
        if _score_ocr_result(proc_text, proc_conf, proc_det) > _score_ocr_result(raw_text, raw_conf, raw_det):
            logger.info("Selected processed OCR result after poor raw OCR.")
            return proc_text, proc_conf, proc_det
    except Exception as exc:
        logger.warning(f"Processed OCR attempt failed: {exc}")

    return raw_text, raw_conf, raw_det


def _normalize_ocr_result(result) -> tuple:
    """Ensure OCR results always look like (text, confidence, detections)."""
    if not isinstance(result, tuple):
        return "", 0.0, []
    text = result[0] if len(result) > 0 else ""
    confidence = result[1] if len(result) > 1 else 0.0
    detections = result[2] if len(result) > 2 and isinstance(result[2], list) else []
    return text or "", float(confidence or 0.0), detections


def _detect_invoice_segments(page_texts: list[str]) -> list[list[int]]:
    """
    Given per-page OCR texts, detect invoice boundaries and return
    groups of page indices that belong to the same invoice.

    Heuristic: a page starts a new invoice if it contains an
    'Invoice Number' / 'Invoice No' / 'Bill No' pattern.
    Pages without such a pattern are appended to the previous group.

    Returns:
        List of page-index groups, e.g. [[0], [1]] for two invoices
        on two pages, or [[0, 1]] for one invoice spanning two pages.
    """
    import re
    invoice_header_re = re.compile(
        r"(?:invoice|bill|memo)\s*(?:no\.?|number|#|num)[:\s]",
        re.IGNORECASE,
    )

    groups: list[list[int]] = []
    for idx, text in enumerate(page_texts):
        if invoice_header_re.search(text) or idx == 0:
            # This page starts a new invoice
            groups.append([idx])
        else:
            # Continuation of the previous invoice
            if groups:
                groups[-1].append(idx)
            else:
                groups.append([idx])

    return groups


def _process_invoice_segment(
    raw_text: str,
    ocr_confidence: float,
    upload_name: str,
    upload_path,
    page_count: int,
    start_time: float,
    use_layoutlm: bool,
    layoutlm_result,
    extraction_mode: str,
    page_img=None,
    file_sha256: Optional[str] = None,
) -> dict:
    """
    Run the full extraction → classification → fraud → embedding pipeline
    on a single invoice segment's OCR text.

    Returns the result dict for this invoice.
    """
    # Screen OCR text through RAG AI Security Gateway (local layer or external URL)
    gw_check = _rag_gateway.inspect_text(raw_text, context_type="ocr_text")
    if gw_check["detected"]:
        _security_store.ingest_event(SecurityEvent(
            source="rag_gateway",
            event_type=EventType.PROMPT_INJECTION.value,
            actor_id="ocr_pipeline",
            resource_id=upload_name,
            severity=EventSeverity.HIGH,
            outcome="flagged",
            metadata={"patterns": gw_check["patterns"], "gateway_mode": gw_check["gateway_mode"]},
        ), dedup_bucket_seconds=0)

    t_seg = time.perf_counter()
    extracted = field_extractor.extract(raw_text, extraction_mode=extraction_mode)

    # LayoutLM: run on the page image if provided and not already done
    if use_layoutlm and layoutlm_result is None and page_img is not None:
        try:
            pil_img = Image.fromarray(page_img)
            layoutlm_result = layoutlm_extractor.extract(pil_img)
        except Exception as e:
            logger.error(f"LayoutLM extract failed: {e}")

    if use_layoutlm and layoutlm_result:
        extracted = _merge_extracted_fields(extracted, layoutlm_result)

    # Hybrid refinement: skip redundant second LLM call when primary LLM already
    # extracted high-confidence fields or user requested regex-only mode.
    already_high_conf_llm = (
        extracted.get("extraction_method") == "llm"
        and float(extracted.get("extraction_confidence", 0.0) or 0.0) >= 0.8
    )
    if config.LLM_EXTRACTION_ENABLED and extraction_mode != "regex" and not already_high_conf_llm:
        extracted = llm_refiner.refine(raw_text, extracted)
    t_extract = time.perf_counter()

    # Classification
    category, cat_confidence = classifier.predict({
        **extracted,
        "raw_text": raw_text,
    })
    t_classify = time.perf_counter()

    if file_sha256:
        extracted["_file_sha256"] = file_sha256

    # Save to database
    invoice_data = {
        "invoice_number": extracted.get("invoice_number"),
        "vendor_name": extracted.get("vendor_name"),
        "gst_number": extracted.get("gst_number"),
        "invoice_date": extracted.get("invoice_date"),
        "subtotal": extracted.get("subtotal"),
        "tax_amount": extracted.get("tax_amount"),
        "cgst": extracted.get("cgst"),
        "sgst": extracted.get("sgst"),
        "igst": extracted.get("igst"),
        "total_amount": extracted.get("total_amount"),
        "expense_category": category,
        "category_confidence": cat_confidence,
        "file_name": upload_name,
        "file_path": str(upload_path),
        "raw_text": raw_text,
        "extracted_json": extracted,
        "ocr_confidence": round(ocr_confidence, 3),
        "confidence_score": extracted.get("extraction_confidence", 0.0),
        "processing_time_ms": int((time.time() - start_time) * 1000),
        "page_count": page_count,
    }

    invoice_dict = db.add_invoice(invoice_data)
    invoice_id = invoice_dict["id"]

    # Fraud Check
    existing_dicts = db.get_all_invoices()
    other_invoices = [inv for inv in existing_dicts if inv["id"] != invoice_id]
    fraud_scorer.duplicate_detector.load_existing_invoices(other_invoices)

    if len(other_invoices) >= 2:
        fraud_scorer.vendor_detector.fit(other_invoices)

    existing_file_hashes = {
        (inv.get("extracted_json") or {}).get("_file_sha256")
        for inv in other_invoices
        if isinstance(inv.get("extracted_json"), dict)
        and (inv.get("extracted_json") or {}).get("_file_sha256")
        and inv.get("file_name") != upload_name
    }

    fraud_result = fraud_scorer.score_invoice({
        **invoice_data,
        "id": invoice_id,
        "file_sha256": file_sha256,
        "existing_file_sha256": existing_file_hashes,
    })

    # Save fraud result
    fraud_db_data = {
        "invoice_id": invoice_id,
        "fraud_score": fraud_result["fraud_score"],
        "duplicate_score": fraud_result["duplicate_score"],
        "gst_validity_score": fraud_result["gst_validity_score"],
        "amount_mismatch_score": fraud_result["amount_mismatch_score"],
        "vendor_anomaly_score": fraud_result["vendor_anomaly_score"],
        "autoencoder_score": fraud_result.get("autoencoder_score", 0.0),
        "is_duplicate": fraud_result["is_duplicate"],
        "is_suspicious_vendor": fraud_result["is_suspicious_vendor"],
        "has_amount_mismatch": fraud_result["has_amount_mismatch"],
        "is_anomaly": fraud_result["is_anomaly"],
        "duplicate_of_invoice_id": fraud_result.get("duplicate_of_invoice_id"),
        "flags_detail": fraud_result["flags_detail"],
        "notes": fraud_result["notes"],
    }
    db.add_fraud_result(fraud_db_data)

    if fraud_result["fraud_score"] >= config.FRAUD_SCORE_MEDIUM_THRESHOLD:
        _security_store.ingest_event(SecurityEvent(
            source="fraud_engine",
            event_type=EventType.INVOICE_FRAUD_FLAG.value,
            actor_id=invoice_data.get("vendor_name") or "unknown_vendor",
            resource_id=str(invoice_id),
            severity=EventSeverity.HIGH if fraud_result["risk_level"] == "HIGH" else EventSeverity.MEDIUM,
            outcome="flagged",
            metadata={
                "fraud_score": fraud_result["fraud_score"],
                "fraud_classification": fraud_result.get("fraud_classification"),
                "flags": fraud_result["flags"],
            },
        ), dedup_bucket_seconds=0)

    t_fraud = time.perf_counter()
    # Add to embedding index
    try:
        embedding_engine.add_invoice(invoice_id, {
            **invoice_data,
            "id": invoice_id,
        })
        embedding_engine.save_index()
        db.update_invoice(invoice_id, {"embedding_id": str(invoice_id)})
    except Exception as e:
        logger.warning(f"Embedding indexing failed: {e}")
    t_embed = time.perf_counter()

    processing_time = int((time.time() - start_time) * 1000)
    logger.info(
        f"Invoice #{invoice_id} stage timing (ms): "
        f"extract={(t_extract - t_seg) * 1000:.0f}, "
        f"classify={(t_classify - t_extract) * 1000:.0f}, "
        f"fraud={(t_fraud - t_classify) * 1000:.0f}, "
        f"embed={(t_embed - t_fraud) * 1000:.0f}, "
        f"total={processing_time}"
    )

    # Log the processing
    db.add_log(
        action="invoice_processed",
        status="success",
        invoice_id=invoice_id,
        processing_time_ms=processing_time,
        details=f"OCR confidence: {ocr_confidence:.3f}, Category: {category}",
    )

    return {
        "status": "success",
        "invoice_id": invoice_id,
        "extracted_data": extracted,
        "expense_category": category,
        "category_confidence": cat_confidence,
        "fraud_result": {
            "fraud_score": fraud_result["fraud_score"],
            "risk_level": fraud_result["risk_level"],
            "flags": fraud_result["flags"],
        },
        "ocr_confidence": round(ocr_confidence, 3),
        "processing_time_ms": processing_time,
        "page_count": page_count,
    }


def process_single_file(
    file_name: str,
    file_content: bytes,
    file_ext: str,
    use_layoutlm: bool = False,
    ocr_backend: str = "easyocr",
    extraction_mode: str = "auto",
) -> dict:
    """
    Process a single invoice file through the full pipeline.

    For multi-page PDFs containing multiple invoices (e.g., Amazon order PDFs),
    each invoice is detected and processed independently.

    Args:
        extraction_mode: One of 'auto', 'groq', 'gemini', 'regex'.

    Returns:
        - Single invoice: the result dict (backward compatible).
        - Multiple invoices: {"status": "success", "invoice_count": N, "invoices": [...]}.
    """
    start_time = time.time()

    if not file_content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    import hashlib
    file_sha256 = hashlib.sha256(file_content).hexdigest()

    # Save file using a safe unique name
    upload_name = _safe_upload_name(file_name, file_ext)
    upload_path = config.UPLOAD_DIR / upload_name
    with open(upload_path, "wb") as f:
        f.write(file_content)

    page_count = 1

    # Handle PDF — extract per-page OCR text and images
    if file_ext == ".pdf":
        try:
            import fitz
            import numpy as np
            import cv2
            with fitz.open(str(upload_path)) as doc:
                page_count = len(doc)

                page_texts = []
                page_confidences = []
                page_images = []
                page_layoutlm_results = []

                # Process each page — extract embedded digital PDF text FIRST before rasterizing/OCR!
                for page_num in range(min(page_count, 10)):  # Max 10 pages
                    page = doc.load_page(page_num)
                    embedded_text = (page.get_text("text") or "").strip()
                    if len(embedded_text) >= 60 and not use_layoutlm:
                        # Fast path: digital PDF page skips 220-DPI render + CPU OCR
                        page_texts.append(embedded_text)
                        page_confidences.append(0.99)
                        page_images.append(None)
                        page_layoutlm_results.append(None)
                        logger.debug(f"PDF page {page_num + 1}: used embedded text fast-path ({len(embedded_text)} chars)")
                        continue

                    pix = page.get_pixmap(dpi=220)
                    img_array = np.frombuffer(
                        pix.samples, dtype=np.uint8
                    ).reshape(pix.h, pix.w, pix.n)

                    if pix.n == 4:
                        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
                    elif pix.n == 3:
                        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    else:
                        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

                    text, conf, _ = _run_best_ocr(img_array, ocr_backend)
                    page_texts.append(text)
                    page_confidences.append(conf)
                    page_images.append(img_array)

                    # LayoutLM per page
                    llm_res = None
                    if use_layoutlm and text.strip():
                        try:
                            pil_img = Image.fromarray(img_array)
                            llm_res = layoutlm_extractor.extract(pil_img)
                        except Exception as e:
                            logger.error(f"LayoutLM on PDF page {page_num} failed: {e}")
                    page_layoutlm_results.append(llm_res)

            # Detect invoice boundaries
            segments = _detect_invoice_segments(page_texts)

            if len(segments) <= 1:
                # Single invoice (or single page) — use existing behavior
                raw_text = "\n\n--- PAGE BREAK ---\n\n".join(page_texts)
                ocr_confidence = (
                    sum(page_confidences) / len(page_confidences)
                    if page_confidences else 0
                )
                # Use the first available LayoutLM result
                layoutlm_result = next(
                    (r for r in page_layoutlm_results if r is not None), None
                )
                return _process_invoice_segment(
                    raw_text=raw_text,
                    ocr_confidence=ocr_confidence,
                    upload_name=upload_name,
                    upload_path=upload_path,
                    page_count=page_count,
                    start_time=start_time,
                    use_layoutlm=use_layoutlm,
                    layoutlm_result=layoutlm_result,
                    extraction_mode=extraction_mode,
                    page_img=page_images[0] if page_images else None,
                    file_sha256=file_sha256,
                )
            else:
                # Multiple invoices detected — process each segment
                logger.info(
                    f"Multi-invoice PDF detected: {len(segments)} invoices "
                    f"across {page_count} pages"
                )
                results = []
                for seg_idx, page_indices in enumerate(segments):
                    seg_texts = [page_texts[i] for i in page_indices]
                    seg_confs = [page_confidences[i] for i in page_indices]
                    seg_raw = "\n\n--- PAGE BREAK ---\n\n".join(seg_texts)
                    seg_conf = (
                        sum(seg_confs) / len(seg_confs) if seg_confs else 0
                    )
                    seg_layoutlm = next(
                        (page_layoutlm_results[i] for i in page_indices
                         if page_layoutlm_results[i] is not None),
                        None,
                    )
                    seg_img = page_images[page_indices[0]] if page_indices else None

                    logger.info(
                        f"Processing invoice segment {seg_idx + 1}/{len(segments)} "
                        f"(pages: {[i+1 for i in page_indices]})"
                    )
                    result = _process_invoice_segment(
                        raw_text=seg_raw,
                        ocr_confidence=seg_conf,
                        upload_name=upload_name,
                        upload_path=upload_path,
                        page_count=len(page_indices),
                        start_time=start_time,
                        use_layoutlm=use_layoutlm,
                        layoutlm_result=seg_layoutlm,
                        extraction_mode=extraction_mode,
                        page_img=seg_img,
                        file_sha256=file_sha256,
                    )
                    results.append(result)

                total_time = int((time.time() - start_time) * 1000)
                return {
                    "status": "success",
                    "invoice_count": len(results),
                    "invoices": results,
                    "processing_time_ms": total_time,
                    "page_count": page_count,
                }

        except ImportError:
            raise HTTPException(
                status_code=500,
                detail="PyMuPDF not available for PDF processing.",
            )
    else:
        # Image processing — always a single invoice
        img_array = preprocessor.load_image(str(upload_path))
        raw_text, ocr_confidence, _ = _run_best_ocr(img_array, ocr_backend)
        layoutlm_result = None
        if use_layoutlm:
            try:
                pil_img = Image.fromarray(img_array)
                layoutlm_result = layoutlm_extractor.extract(pil_img)
            except Exception as e:
                logger.error(f"LayoutLM image extract failed: {e}")

        return _process_invoice_segment(
            raw_text=raw_text,
            ocr_confidence=ocr_confidence,
            upload_name=upload_name,
            upload_path=upload_path,
            page_count=page_count,
            start_time=start_time,
            use_layoutlm=use_layoutlm,
            layoutlm_result=layoutlm_result,
            extraction_mode=extraction_mode,
            page_img=img_array,
            file_sha256=file_sha256,
        )


# ============================
# API Endpoints
# ============================

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "database": "connected",
    }


@app.post("/api/upload")
async def upload_invoice(
    file: UploadFile = File(...),
    use_layoutlm: bool = Query(False, description="Enable LayoutLM spatial extraction"),
    ocr_backend: str = Query("easyocr", pattern="^(easyocr|tesseract)$", description="OCR backend"),
    extraction_mode: str = Query("auto", pattern="^(auto|groq|gemini|regex)$", description="LLM extraction mode"),
    _principal: dict = Depends(require_permission("invoices:write")),
):
    """
    Upload an invoice document, process it through the full pipeline:
    OCR → Field Extraction → Classification → Fraud Check → Embedding.

    Accepts: PDF, PNG, JPG, JPEG, TIFF, BMP

    extraction_mode:
      - auto   → Groq → Gemini → regex (default)
      - groq   → Groq LLM only
      - gemini → Google Gemini only
      - regex  → local regex, no LLM
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {ALLOWED_EXTENSIONS}",
        )

    try:
        content = await file.read()
        ok, reason = validate_upload_file(file.filename or "", content, allowed_extensions=ALLOWED_EXTENSIONS)
        if not ok:
            _security_store.ingest_event(SecurityEvent(
                source="upload_validator",
                event_type=EventType.DOC_UPLOAD_REJECTED.value,
                resource_id=Path(file.filename or "unknown").name,
                severity=EventSeverity.HIGH,
                outcome="denied",
                metadata={"reason": reason},
            ), dedup_bucket_seconds=0)
            raise HTTPException(status_code=400, detail=f"Upload rejected: {reason}")
        result = await asyncio.to_thread(
            process_single_file,
            file.filename, content, ext, use_layoutlm,
            ocr_backend, extraction_mode,
        )
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Processing failed")
        db.add_log(action="invoice_processed", status="error", details="internal_processing_error")
        raise HTTPException(status_code=500, detail="Internal invoice processing error.")


@app.post("/api/upload-bulk")
async def upload_bulk(
    files: List[UploadFile] = File(...),
    use_layoutlm: bool = Query(False, description="Enable LayoutLM spatial extraction"),
    ocr_backend: str = Query("easyocr", pattern="^(easyocr|tesseract)$", description="OCR backend"),
    extraction_mode: str = Query("auto", pattern="^(auto|groq|gemini|regex)$", description="LLM extraction mode"),
    _principal: dict = Depends(require_permission("invoices:write")),
):
    """
    Bulk upload multiple invoice files (every file passes magic-byte & size validation).
    """
    results = []
    errors = []

    for file in files:
        ext = Path(file.filename or "").suffix.lower()
        try:
            content = await file.read()
            ok, reason = validate_upload_file(file.filename or "", content, allowed_extensions=ALLOWED_EXTENSIONS)
            if not ok:
                _security_store.ingest_event(SecurityEvent(
                    source="upload_validator",
                    event_type=EventType.DOC_UPLOAD_REJECTED.value,
                    resource_id=Path(file.filename or "unknown").name,
                    severity=EventSeverity.HIGH,
                    outcome="denied",
                    metadata={"reason": reason, "endpoint": "/api/upload-bulk"},
                ), dedup_bucket_seconds=0)
                errors.append({"file": file.filename, "error": f"Upload rejected: {reason}"})
                continue
            result = await asyncio.to_thread(
                process_single_file,
                file.filename, content, ext, use_layoutlm,
                ocr_backend, extraction_mode,
            )
            result["file_name"] = file.filename
            results.append(result)
        except Exception:
            logger.exception(f"Bulk upload failed for {file.filename}")
            errors.append({"file": file.filename, "error": "internal_processing_error"})

    return {
        "status": "complete",
        "processed": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors,
    }


@app.post("/api/upload-csv")
async def upload_csv(
    file: UploadFile = File(...),
    _principal: dict = Depends(require_permission("invoices:write")),
):
    """
    Import invoices from a CSV dataset.
    Expected columns: vendor_name, invoice_number, invoice_date,
                      total_amount, subtotal, tax_amount, gst_number,
                      expense_category
    """
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="CSV file is empty")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="CSV file exceeds maximum size limit.")

        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("latin-1")

        reader = csv.DictReader(io.StringIO(text))

        imported = []
        for row in reader:
            # Parse numeric fields safely
            def safe_float(val):
                try:
                    return float(val) if val else None
                except (ValueError, TypeError):
                    return None

            is_fraud = str(row.get("is_fraud", "")).strip().lower() in {"true", "1", "yes", "y"}
            invoice_data = {
                "invoice_number": row.get("invoice_number", "").strip() or None,
                "vendor_name": row.get("vendor_name", "").strip() or None,
                "gst_number": row.get("gst_number", "").strip() or None,
                "invoice_date": row.get("invoice_date", row.get("date", "")).strip() or None,
                "total_amount": safe_float(row.get("total_amount", row.get("total"))),
                "subtotal": safe_float(row.get("subtotal")),
                "tax_amount": safe_float(row.get("tax_amount")),
                "cgst": safe_float(row.get("cgst")),
                "sgst": safe_float(row.get("sgst")),
                "igst": safe_float(row.get("igst")),
                "expense_category": row.get("expense_category", row.get("category", "")).strip() or None,
                # Guard: file_name has a NOT NULL constraint — fall back if filename is empty
                "file_name": file.filename or "csv_import",
                "raw_text": str(row),
                "source_type": "csv",
                "extracted_json": {
                    "ground_truth": {
                        "is_fraud": is_fraud,
                    }
                },
            }
            inv_dict = db.add_invoice(invoice_data)
            imported.append(inv_dict)

        # Run fraud scoring on imported invoices.
        # Load ALL existing invoices (not just the batch) so duplicate detection
        # compares against the full history, and exclude each invoice from its own
        # comparison set to avoid self-matches.
        all_existing = db.get_all_invoices(limit=5000)
        if len(imported) >= 5:
            fraud_scorer.vendor_detector.fit(all_existing)

        imported_ids = {inv["id"] for inv in imported}
        for inv in imported:
            other_invoices = [i for i in all_existing if i["id"] != inv["id"]]
            fraud_scorer.duplicate_detector.load_existing_invoices(other_invoices)
            fraud_result = fraud_scorer.score_invoice(inv)
            fraud_db_data = {
                "invoice_id": inv["id"],
                "fraud_score": fraud_result["fraud_score"],
                "duplicate_score": fraud_result["duplicate_score"],
                "gst_validity_score": fraud_result["gst_validity_score"],
                "amount_mismatch_score": fraud_result["amount_mismatch_score"],
                "vendor_anomaly_score": fraud_result["vendor_anomaly_score"],
                "autoencoder_score": fraud_result.get("autoencoder_score", 0.0),
                "is_duplicate": fraud_result["is_duplicate"],
                "is_suspicious_vendor": fraud_result["is_suspicious_vendor"],
                "has_amount_mismatch": fraud_result["has_amount_mismatch"],
                "is_anomaly": fraud_result["is_anomaly"],
                "duplicate_of_invoice_id": fraud_result.get("duplicate_of_invoice_id"),
                "flags_detail": fraud_result["flags_detail"],
                "notes": fraud_result["notes"],
            }
            db.add_fraud_result(fraud_db_data)

        db.add_log(
            action="csv_import",
            status="success",
            details=f"Imported {len(imported)} invoices from {file.filename}",
        )

        return {
            "status": "success",
            "imported": len(imported),
            "file_name": file.filename,
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("CSV import failed")
        raise HTTPException(status_code=500, detail="Internal CSV import error.")


@app.get("/api/invoices")
async def list_invoices(
    limit: int = Query(100, ge=1, le=500),
    vendor: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    category: Optional[str] = None,
    _principal: dict = Depends(require_permission("invoices:read")),
):
    """List invoices with optional filtering."""
    if vendor or min_amount or max_amount or category:
        invoices = db.search_invoices(
            vendor_name=vendor,
            min_amount=min_amount,
            max_amount=max_amount,
            category=category,
        )
    else:
        invoices = db.get_all_invoices(limit=limit)

    return {
        "count": len(invoices),
        "invoices": invoices,
    }


# ============================
# Human-in-the-Loop Review Queue
# ============================

@app.get("/api/invoices/review-queue")
async def get_review_queue(
    threshold: float = Query(0.7, description="Confidence threshold for review"),
    _principal: dict = Depends(require_permission("invoices:read")),
):
    """Return invoices with overall extraction confidence below threshold."""
    all_invoices = db.get_all_invoices(limit=1000)
    review_needed = [
        inv for inv in all_invoices
        if (inv.get("confidence_score") or 0) < threshold
        and not inv.get("human_reviewed", False)
    ]
    return {
        "count": len(review_needed),
        "threshold": threshold,
        "invoices": review_needed,
    }


@app.get("/api/invoices/{invoice_id}")
async def get_invoice(
    invoice_id: int,
    _principal: dict = Depends(require_permission("invoices:read")),
):
    """Get a specific invoice by ID."""
    invoice = db.get_invoice(invoice_id)
    if not invoice:
        raise HTTPException(status_code=404, detail="Invoice not found")
    return invoice


@app.post("/api/fraud-check")
async def fraud_check(
    request: FraudCheckRequest,
    _principal: dict = Depends(require_permission("invoices:read")),
):
    """Run fraud analysis on a specific invoice."""
    invoice_data = db.get_invoice(request.invoice_id)
    if not invoice_data:
        raise HTTPException(status_code=404, detail="Invoice not found")

    existing_dicts = db.get_all_invoices()
    other_invoices = [inv for inv in existing_dicts if inv["id"] != request.invoice_id]
    fraud_scorer.duplicate_detector.load_existing_invoices(other_invoices)

    if len(other_invoices) >= 5:
        fraud_scorer.vendor_detector.fit(other_invoices)

    result = fraud_scorer.score_invoice(invoice_data)
    return result


@app.post("/api/query")
async def query_rag(
    request: QueryRequest,
    _principal: dict = Depends(require_permission("invoices:read")),
):
    """Natural language query over invoice data (RAG)."""
    gw = _rag_gateway.inspect_text(request.query, context_type="rag_query")
    if gw["detected"]:
        _security_store.ingest_event(SecurityEvent(
            source="rag_gateway",
            event_type=EventType.PROMPT_INJECTION.value,
            actor_id="rag_user",
            resource_id="/api/query",
            severity=EventSeverity.HIGH,
            outcome="flagged",
            metadata={"patterns": gw["patterns"], "gateway_mode": gw["gateway_mode"]},
        ), dedup_bucket_seconds=0)
    result = rag_pipeline.query(request.query, top_k=request.top_k)
    return result


@app.get("/api/analytics")
async def get_analytics(_principal: dict = Depends(require_permission("invoices:read"))):
    """Get comprehensive analytics data for the dashboard."""
    return {
        "summary": db.get_summary_stats(),
        "by_category": db.get_spending_by_category(),
        "by_vendor": db.get_spending_by_vendor(top_n=10),
        "monthly": db.get_monthly_spending(),
        "flagged": db.get_flagged_invoices(),
    }


@app.get("/api/metrics")
async def get_metrics(_principal: dict = Depends(require_permission("invoices:read"))):
    """Get system performance metrics."""
    return db.get_performance_metrics()


def _load_benchmark_fraud_metrics() -> Optional[dict]:
    """Load offline synthetic fraud benchmark results when live DB lacks labels."""
    for filename in ("fraud_metrics_auc.json", "fraud_eval.json"):
        path = config.BASE_DIR / "results" / filename
        if not path.is_file():
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            meta = data.get("metadata") or {}
            med = data.get("overall_medium") or {}
            if med.get("precision") is None:
                continue
            return {
                "is_synthetic": bool(meta.get("is_synthetic", True)),
                "source_file": f"results/{filename}",
                "dataset_size": int(meta.get("dataset_size", 0)),
                "clean_count": int(meta.get("clean_count", 0)),
                "fraud_count": int(meta.get("fraud_count", 0)),
                "threshold": meta.get("medium_threshold", config.FRAUD_SCORE_MEDIUM_THRESHOLD),
                "precision": med.get("precision"),
                "recall": med.get("recall"),
                "f1": med.get("f1"),
                "fpr": med.get("fpr"),
                "pr_auc": data.get("pr_auc"),
                "roc_auc": data.get("roc_auc"),
                "true_positive": med.get("tp"),
                "false_positive": med.get("fp"),
                "false_negative": med.get("fn"),
                "true_negative": med.get("tn"),
            }
        except Exception as exc:
            logger.debug(f"Could not read benchmark file {path}: {exc}")
    return None


@app.get("/api/evaluation")
async def get_evaluation_metrics(_principal: dict = Depends(require_permission("invoices:read"))):
    """Evaluation metrics including extraction quality and fraud precision/recall when labels exist."""
    benchmark_fraud = _load_benchmark_fraud_metrics()
    invoices = db.get_all_invoices(limit=10000)
    if not invoices:
        return {
            "extraction": {"field_fill_rate": 0.0, "evaluated_invoices": 0},
            "fraud": {"labelled_samples": 0, "precision": None, "recall": None, "f1": None},
            "benchmark_fraud": benchmark_fraud,
        }

    key_fields = ["invoice_number", "vendor_name", "invoice_date", "gst_number", "total_amount"]
    fill_values = []
    for inv in invoices:
        present = sum(1 for f in key_fields if inv.get(f) not in (None, ""))
        fill_values.append(present / len(key_fields))
    field_fill_rate = round(sum(fill_values) / len(fill_values), 4)

    # Fraud metrics require labels in extracted_json.ground_truth.is_fraud
    tp = fp = fn = tn = 0
    labelled = 0
    for inv in invoices:
        gt = (((inv.get("extracted_json") or {}).get("ground_truth") or {}).get("is_fraud"))
        if gt is None:
            continue
        labelled += 1
        gt_bool = bool(gt)
        pred_bool = (inv.get("fraud_result") or {}).get("fraud_score", 0) >= config.FRAUD_SCORE_MEDIUM_THRESHOLD

        if gt_bool and pred_bool:
            tp += 1
        elif (not gt_bool) and pred_bool:
            fp += 1
        elif gt_bool and (not pred_bool):
            fn += 1
        else:
            tn += 1

    precision = (tp / (tp + fp)) if (tp + fp) else None
    recall = (tp / (tp + fn)) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if (precision is not None and recall is not None and (precision + recall) > 0) else None

    return {
        "extraction": {
            "field_fill_rate": field_fill_rate,
            "evaluated_invoices": len(invoices),
        },
        "fraud": {
            "labelled_samples": labelled,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
        },
        "benchmark_fraud": benchmark_fraud,
    }


@app.get("/api/export")
async def export_invoices(
    format: str = Query("csv", pattern="^(csv|excel)$"),
    principal: dict = Depends(require_permission("invoices:export")),
):
    """
    Export all invoices as CSV or Excel.
    """
    invoices = db.get_all_invoices(limit=5000)
    if not invoices:
        raise HTTPException(status_code=404, detail="No invoices to export")

    import pandas as pd

    # Build DataFrame (exclude raw_text for cleaner export)
    export_fields = [
        "id", "invoice_number", "vendor_name", "gst_number",
        "invoice_date", "subtotal", "tax_amount", "cgst", "sgst", "igst",
        "total_amount", "currency", "expense_category", "category_confidence",
        "file_name", "ocr_confidence", "processing_time_ms", "source_type",
        "created_at",
    ]

    rows = []
    for inv in invoices:
        row = {k: inv.get(k) for k in export_fields}
        # Add fraud data
        fr = inv.get("fraud_result")
        if fr:
            row["fraud_score"] = fr.get("fraud_score")
            row["risk_level"] = (
                "HIGH" if fr.get("fraud_score", 0) >= 0.7
                else "MEDIUM" if fr.get("fraud_score", 0) >= 0.4
                else "LOW"
            )
            row["is_duplicate"] = fr.get("is_duplicate")
            row["is_anomaly"] = fr.get("is_anomaly")
        rows.append(row)

    df = pd.DataFrame(rows)
    if format == "csv":
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].map(sanitize_csv_cell)

    _security_store.ingest_event(SecurityEvent(
        source="export_api",
        event_type=EventType.INVOICE_EXPORT.value,
        actor_id=principal["user_id"],
        actor_role=principal["role"],
        tenant_id=principal["tenant_id"],
        resource_id="/api/export",
        severity=EventSeverity.INFO if len(rows) < 100 else EventSeverity.MEDIUM,
        outcome="success",
        metadata={"format": format, "row_count": len(rows)},
    ), dedup_bucket_seconds=0)

    if format == "excel":
        output = io.BytesIO()
        df.to_excel(output, index=False, sheet_name="Invoices")
        output.seek(0)
        return StreamingResponse(
            output,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=invoices_export.xlsx"},
        )
    else:
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        return StreamingResponse(
            io.BytesIO(output.getvalue().encode()),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=invoices_export.csv"},
        )


@app.get("/api/vendor-clusters")
async def get_vendor_clusters(_principal: dict = Depends(require_permission("invoices:read"))):
    """Run vendor clustering analysis and return results."""
    invoices = db.get_all_invoices(limit=1000)
    if len(invoices) < 3:
        return {"error": "Need at least 3 invoices for clustering"}

    result = vendor_cluster.fit(invoices)
    if "error" in result:
        return result

    return {
        "summary": result,
        "clusters": vendor_cluster.get_cluster_summary(),
        "outliers": vendor_cluster.get_outlier_vendors(),
    }


@app.delete("/api/invoices")
async def delete_all_invoices(principal: dict = Depends(require_permission("admin:manage"))):
    """Clear all invoices and reset the embeddings index."""
    with db.get_session() as session:
        from backend.database.models import Invoice, FraudResult, ProcessingLog
        session.query(FraudResult).delete()
        session.query(Invoice).delete()
        session.query(ProcessingLog).delete()
        session.commit()

    # Reset FAISS index
    try:
        import faiss
        embedding_engine._index = faiss.IndexFlatIP(embedding_engine._dimension)
        embedding_engine._id_map = {}
        embedding_engine._invoice_texts = {}

        index_dir = config.FAISS_INDEX_PATH
        for f in ["index.faiss", "metadata.json"]:
            path = os.path.join(index_dir, f)
            if os.path.exists(path):
                os.remove(path)
    except Exception as e:
        logger.warning(f"FAISS cleanup failed: {e}")

    db.add_log(action="data_cleared", status="success", details="All data cleared")
    _security_store.ingest_event(SecurityEvent(
        source="admin_api",
        event_type=EventType.ADMIN_ACTION.value,
        actor_id=principal["user_id"],
        actor_role=principal["role"],
        tenant_id=principal["tenant_id"],
        resource_id="/api/invoices",
        severity=EventSeverity.HIGH,
        outcome="success",
        metadata={"action": "clear_all_data"},
    ), dedup_bucket_seconds=0)
    logger.info("Database and vector index cleared.")
    return {"status": "success", "message": "All data cleared"}


@app.delete("/api/invoices/{invoice_id}")
async def delete_invoice(
    invoice_id: int,
    principal: dict = Depends(require_permission("invoices:delete")),
):
    """Delete an invoice by ID."""
    success = db.delete_invoice(invoice_id)
    if not success:
        raise HTTPException(status_code=404, detail="Invoice not found")
    _security_store.ingest_event(SecurityEvent(
        source="invoices_api",
        event_type=EventType.DB_DELETE.value,
        actor_id=principal["user_id"],
        actor_role=principal["role"],
        tenant_id=principal["tenant_id"],
        resource_id=str(invoice_id),
        severity=EventSeverity.INFO,
        outcome="success",
    ), dedup_bucket_seconds=0)
    return {"status": "deleted", "invoice_id": invoice_id}


# ============================
# Human-in-the-Loop Corrections
# ============================


class InvoiceCorrectionRequest(BaseModel):
    corrections: dict


@app.patch("/api/invoices/{invoice_id}/correct")
async def correct_invoice(
    invoice_id: int,
    request: InvoiceCorrectionRequest,
    _principal: dict = Depends(require_permission("invoices:write")),
):
    """Accept human corrections to extracted fields."""
    invoice = db.get_invoice(invoice_id)
    if not invoice:
        raise HTTPException(status_code=404, detail="Invoice not found")

    update_data = {}
    allowed_fields = {
        "invoice_number", "vendor_name", "gst_number", "invoice_date",
        "due_date", "subtotal", "tax_amount", "cgst", "sgst", "igst",
        "total_amount", "expense_category",
    }
    for field, value in request.corrections.items():
        if field in allowed_fields:
            update_data[field] = value

    update_data["human_reviewed"] = True
    result = db.update_invoice(invoice_id, update_data)

    if result:
        db.add_log(
            action="human_correction",
            status="success",
            invoice_id=invoice_id,
            details=f"Corrected fields: {list(request.corrections.keys())}",
        )
        return {"status": "updated", "invoice_id": invoice_id, "corrected_fields": list(update_data.keys())}
    raise HTTPException(status_code=500, detail="Failed to update invoice")


class InvoiceFraudLabelRequest(BaseModel):
    is_fraud: bool
    notes: Optional[str] = None


@app.patch("/api/invoices/{invoice_id}/label")
async def label_invoice_fraud(
    invoice_id: int,
    request: InvoiceFraudLabelRequest,
    principal: dict = Depends(require_permission("invoices:write")),
):
    """Store a human ground-truth fraud label on an invoice for live evaluation."""
    invoice = db.get_invoice(invoice_id)
    if not invoice:
        raise HTTPException(status_code=404, detail="Invoice not found")

    extracted = dict(invoice.get("extracted_json") or {})
    extracted["ground_truth"] = {
        "is_fraud": bool(request.is_fraud),
        "labelled_by": principal.get("sub", "analyst"),
        "labelled_at": datetime.utcnow().isoformat() + "Z",
        "notes": (request.notes or "").strip()[:500] or None,
    }
    updated = db.update_invoice(invoice_id, {"extracted_json": extracted, "human_reviewed": True})
    if not updated:
        raise HTTPException(status_code=500, detail="Failed to save fraud label")

    db.add_log(
        action="human_fraud_label",
        status="success",
        invoice_id=invoice_id,
        details=f"is_fraud={bool(request.is_fraud)}",
    )
    return {
        "status": "labelled",
        "invoice_id": invoice_id,
        "is_fraud": bool(request.is_fraud),
        "ground_truth": extracted["ground_truth"],
    }


# ============================
# Recurring Invoice Detection
# ============================

@app.get("/api/invoices/{invoice_id}/recurring")
async def check_recurring(
    invoice_id: int,
    _principal: dict = Depends(require_permission("invoices:read")),
):
    """Check if an invoice appears to be a recurring subscription."""
    invoice = db.get_invoice(invoice_id)
    if not invoice:
        raise HTTPException(status_code=404, detail="Invoice not found")

    vendor = invoice.get("vendor_name")
    amount = invoice.get("total_amount")
    if not vendor or not amount:
        return {"is_recurring": False, "reason": "Missing vendor or amount"}

    all_invoices = db.get_all_invoices(limit=1000)
    from backend.fraud_detection.duplicate_detector import DuplicateDetector
    result = DuplicateDetector.detect_recurring(vendor, amount, all_invoices)
    return result


# ============================
# Email Ingestion Trigger
# ============================

@app.post("/api/ingest-email")
async def trigger_email_ingestion(_principal: dict = Depends(require_permission("admin:manage"))):
    """Manually trigger email ingestion to scan inbox for invoice attachments."""
    try:
        from backend.ingestion.email_ingestion import fetch_invoice_emails
        saved_files = list(fetch_invoice_emails())

        if not saved_files:
            return {"status": "success", "message": "No new invoice emails found", "files": []}

        # Process each saved attachment
        results = []
        for file_path in saved_files:
            try:
                ext = Path(file_path).suffix.lower()
                if ext not in ALLOWED_EXTENSIONS:
                    continue
                with open(file_path, "rb") as f:
                    content = f.read()
                ok, reason = validate_upload_file(Path(file_path).name, content, allowed_extensions=ALLOWED_EXTENSIONS)
                if not ok:
                    results.append({"file": Path(file_path).name, "status": "rejected", "error": reason})
                    continue
                result = process_single_file(Path(file_path).name, content, ext)
                results.append({"file": Path(file_path).name, "status": "processed", "invoice_id": result.get("invoice_id")})
            except Exception:
                logger.exception(f"Email attachment processing failed: {file_path}")
                results.append({"file": Path(file_path).name, "status": "failed", "error": "internal_processing_error"})

        return {"status": "success", "processed": len(results), "results": results}
    except Exception:
        logger.exception("Email ingestion failed")
        raise HTTPException(status_code=500, detail="Internal email ingestion error.")


# ============================
# System Diagnostics
# ============================

def _run_preflight_checks() -> dict:
    """Run pre-flight dependency and API-key diagnostics. Returns a status dict."""
    status = {
        "pdf_support": False,
        "tesseract_available": False,
        "easyocr_available": False,
        "groq_key_set": False,
        "openai_key_set": False,
        "gemini_key_set": False,
        "llm_extraction_mode": "local_regex",
        "faiss_available": False,
        "torch_available": False,
        "warnings": [],
    }

    # PDF support (PyMuPDF)
    try:
        import fitz  # noqa: F401
        status["pdf_support"] = True
    except ImportError:
        status["warnings"].append("PyMuPDF (fitz) is not installed — PDF uploads will fail.")

    # Tesseract
    tesseract_cmd = config.TESSERACT_CMD
    if os.path.exists(tesseract_cmd) or shutil.which("tesseract"):
        status["tesseract_available"] = True
    else:
        status["warnings"].append(f"Tesseract OCR not found at '{tesseract_cmd}' — Tesseract backend unavailable.")

    # EasyOCR
    try:
        import easyocr  # noqa: F401
        status["easyocr_available"] = True
    except ImportError:
        status["warnings"].append("EasyOCR is not installed — EasyOCR backend unavailable.")

    # LLM API Keys
    groq_key = os.environ.get("GROQ_API_KEY", "")
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    gemini_key = os.environ.get("GEMINI_API_KEY", "")

    if groq_key and groq_key != "your_key_here":
        status["groq_key_set"] = True
    if openai_key and openai_key != "your_key_here":
        status["openai_key_set"] = True
    if gemini_key and gemini_key != "your_key_here":
        status["gemini_key_set"] = True

    if status["groq_key_set"]:
        status["llm_extraction_mode"] = "groq_llm"
    elif status["openai_key_set"]:
        status["llm_extraction_mode"] = "openai_llm"
    elif status["gemini_key_set"]:
        status["llm_extraction_mode"] = "gemini_llm"
    else:
        status["warnings"].append(
            "No LLM API key configured (GROQ_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY). "
            "Extraction will use local regex-only fallback with lower accuracy."
        )

    # FAISS
    try:
        import faiss  # noqa: F401
        status["faiss_available"] = True
    except ImportError:
        status["warnings"].append("FAISS is not installed — vector search will use numpy fallback.")

    # PyTorch
    try:
        import torch  # noqa: F401
        status["torch_available"] = True
    except ImportError:
        status["warnings"].append("PyTorch is not installed — autoencoder anomaly detection disabled.")

    return status


# Cache the diagnostics result at module level (refreshed on restart)
_system_diagnostics: dict = {}


@app.get("/api/diagnostics")
async def get_diagnostics(_principal: dict = Depends(require_permission("admin:manage"))):
    """Return system dependency and configuration diagnostics."""
    return _system_diagnostics


@app.get("/api/perf")
async def get_perf_metrics(_principal: dict = Depends(require_permission("security:read"))):
    """Return lightweight in-process latency, cache hit-rate, and event-writer stats."""
    return {
        **perf_monitor.snapshot(),
        "embedding_cache": {
            "hits": embedding_engine.cache_hits,
            "misses": embedding_engine.cache_misses,
            "entries": len(embedding_engine._query_cache),
        },
        "event_writer": {
            "flushed": _event_writer.flushed,
            "dropped": _event_writer.dropped,
        },
    }


# ============================
# Startup / Shutdown
# ============================

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup with pre-flight checks."""
    global _system_diagnostics
    setup_logging()
    _event_writer.start()
    logger.info("🚀 Invoice Processing System API v2.0 starting up...")
    db.init_db()

    # Run pre-flight diagnostics
    _system_diagnostics.update(_run_preflight_checks())

    # Log diagnostics summary
    for warning in _system_diagnostics.get("warnings", []):
        logger.warning(f"⚠️  {warning}")

    mode = _system_diagnostics.get("llm_extraction_mode", "local_regex")
    logger.info(f"📋 Extraction mode: {mode}")
    logger.info(f"📄 PDF support: {'✅' if _system_diagnostics.get('pdf_support') else '❌'}")
    logger.info(f"🔍 Tesseract: {'✅' if _system_diagnostics.get('tesseract_available') else '❌'}")
    logger.info(f"🔍 EasyOCR: {'✅' if _system_diagnostics.get('easyocr_available') else '❌'}")
    logger.info(f"🧠 PyTorch: {'✅' if _system_diagnostics.get('torch_available') else '❌'}")
    logger.info(f"📊 FAISS: {'✅' if _system_diagnostics.get('faiss_available') else '❌'}")
    if (
        os.getenv("PREWARM_EMBEDDINGS", "true").lower() in ("true", "1", "yes")
        and not os.getenv("PYTEST_CURRENT_TEST")
    ):
        def _prewarm_embeddings():
            try:
                embedding_engine._get_model()
                embedding_engine._get_index()
            except Exception as exc:
                logger.debug(f"Embedding pre-warm skipped: {exc}")

        threading.Thread(target=_prewarm_embeddings, daemon=True, name="embed-prewarm").start()
    logger.info("✅ System ready.")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up on shutdown."""
    _event_writer.stop()
    try:
        embedding_engine.save_index()
    except Exception:
        pass
    logger.info("🛑 System shutting down.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.api.main:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True,
    )
