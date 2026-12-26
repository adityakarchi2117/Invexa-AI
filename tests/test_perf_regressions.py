"""Performance regression tests for Invexa-AI optimizations."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.embeddings.embedding_engine import EmbeddingEngine
from backend.fraud_detection.duplicate_detector import DuplicateDetector
from backend.perf_monitor import PerfMonitor
from backend.security.event_schema import SecurityEvent
from backend.security.event_store import BufferedEventWriter, SecurityStore
from backend.security.siem import load_sigma_rules


def test_duplicate_detector_skips_redundant_embeddings_and_keeps_accuracy():
    det = DuplicateDetector()
    history = [
        {
            "id": i,
            "invoice_number": f"INV-2024-{1000 + i}",
            "vendor_name": f"Vendor {i % 5}",
            "gst_number": "27AADCT1234F1Z5",
            "total_amount": 10000.0 + i * 250.0,
            "invoice_date": f"2024-05-{(i % 20) + 1:02d}",
        }
        for i in range(50)
    ]
    t0 = time.perf_counter()
    det.load_existing_invoices(history)  # default compute_embeddings=False
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert det._model is None, "Should not lazy-load SentenceTransformer for structured check"
    assert elapsed_ms < 50.0

    # Exact duplicate still caught in O(1)
    assert det.check_duplicate(history[5])["is_duplicate"] is True
    # Near duplicate still caught
    near = dict(history[5], id=999, invoice_number=history[5]["invoice_number"] + "R")
    assert det.check_duplicate(near)["is_duplicate"] is True
    # Distinct invoice NOT flagged
    distinct = {
        "id": 1000,
        "invoice_number": "INV-2025-9999",
        "vendor_name": "Vendor 0",
        "gst_number": "27AADCT1234F1Z5",
        "total_amount": 98765.43,
        "invoice_date": "2025-01-15",
    }
    assert det.check_duplicate(distinct)["is_duplicate"] is False


def test_embedding_engine_query_cache_hits(tmp_path):
    eng = EmbeddingEngine(index_path=str(tmp_path))
    eng._model = False  # force fast deterministic hash backend for unit test
    v1 = eng.embed_text("cloud hosting invoice")
    v2 = eng.embed_text("cloud hosting invoice")
    assert np.allclose(v1, v2)
    assert eng.cache_misses == 1
    assert eng.cache_hits == 1


def test_buffered_event_writer_batches_and_flushes(tmp_path):
    store = SecurityStore(database_url=f"sqlite:///{tmp_path / 'buf.db'}")
    writer = BufferedEventWriter(store, batch_size=20, flush_interval_s=0.1)
    writer.start()
    try:
        for i in range(45):
            assert writer.enqueue(SecurityEvent(source="t", event_type="api.request", actor_id=f"u{i}", resource_id=f"/r/{i}"))
        flushed = writer.flush()
        # Allow worker thread to finish any remaining batch
        time.sleep(0.2)
    finally:
        writer.stop()
    events = store.query_events(limit=100)
    assert len(events) == 45
    assert writer.dropped == 0
    assert (flushed + writer.flushed) >= 45
    store.engine.dispose()


def test_sigma_rules_cached_and_perf_endpoint():
    r1 = load_sigma_rules()
    r2 = load_sigma_rules()
    assert r1 is r2  # same cached list object when files unchanged

    pm = PerfMonitor()
    pm.record("/api/test", 10.0, 200)
    pm.record("/api/test", 30.0, 500)
    snap = pm.snapshot()["routes"]["/api/test"]
    assert snap["count"] == 2
    assert snap["errors_5xx"] == 1
    assert snap["mean_ms"] == 20.0

    from backend.api.main import app
    client = TestClient(app)
    resp = client.get("/api/health")
    assert "X-Response-Time-Ms" in resp.headers
    p_resp = client.get("/api/perf")
    assert p_resp.status_code == 200
    assert "embedding_cache" in p_resp.json()
    assert "event_writer" in p_resp.json()


def test_llm_refiner_respects_mock_and_cooldown(monkeypatch):
    from backend.extraction.llm_refiner import LLMRefiner

    refiner = LLMRefiner()
    base = {"invoice_number": "INV-1", "total_amount": 100.0}
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    monkeypatch.setenv("MOCK_LLM", "1")
    assert refiner._call_llm("invoice text", base) == {}

    monkeypatch.delenv("MOCK_LLM", raising=False)
    refiner.__class__._cooldown_until = time.monotonic() + 60.0
    try:
        assert refiner._call_llm("invoice text", base) == {}
    finally:
        refiner.__class__._cooldown_until = 0.0


def test_evaluation_endpoint_includes_synthetic_benchmark_fraud():
    from backend.api.main import app

    client = TestClient(app)
    resp = client.get("/api/evaluation")
    assert resp.status_code == 200
    body = resp.json()
    assert "fraud" in body
    bench = body.get("benchmark_fraud")
    assert bench is not None
    assert bench["is_synthetic"] is True
    assert bench["dataset_size"] >= 200
    assert bench["precision"] is not None
    assert bench["recall"] is not None
    assert bench["f1"] is not None
