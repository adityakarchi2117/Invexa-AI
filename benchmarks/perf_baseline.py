"""
Reproducible Performance Benchmark Suite for Invexa-AI.

Measures REAL wall-clock latencies (P50 / P95 / P99 / Mean), throughput, and memory
across the actual backend code paths (offline, local SQLite + CPU models, no paid APIs):
  1. Digital PDF processing helper: embedded text extraction vs forced render/OCR check
  2. DuplicateDetector batch load + check (repeated calls on 200 synthetic invoices)
  3. FraudScorer.score_invoice warm batch (200 synthetic invoices)
  4. EmbeddingEngine repeated query search (cold vs warm cache)
  5. SecurityStore event ingestion + dashboard summary queries (200 events, 20 dashboard reads)
  6. Rule-based threat detection scaling (1,000 synthetic events, incl. 100 actors)
  7. FastAPI HTTP endpoints via TestClient (/api/health, /api/invoices, /api/security/dashboard,
     /api/security/siem/rules, /api/security/risk/entities, /api/security/graph/vendors)

Writes results/perf_<label>.json.

Usage:
    python -m benchmarks.perf_baseline --label before
    python -m benchmarks.perf_baseline --label after
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MOCK_LLM", "1")
os.environ.setdefault("LLM_EXTRACTION_ENABLED", "false")

from eval.gen_data import load_dataset


def _stats(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "total_ms": round(float(np.sum(arr)), 3),
    }


def _time_fn(fn: Callable[[], Any], repeats: int = 1) -> Dict[str, float]:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return _stats(samples)


def bench_duplicate_detector(invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Simulate uploading/importing 40 invoices, calling load_existing_invoices each time."""
    from backend.fraud_detection.duplicate_detector import DuplicateDetector
    det = DuplicateDetector()
    subset = invoices[:40]
    samples = []
    for i in range(1, len(subset)):
        t0 = time.perf_counter()
        det.load_existing_invoices(subset[:i])
        det.check_duplicate(subset[i])
        samples.append((time.perf_counter() - t0) * 1000.0)
    return _stats(samples)


def bench_fraud_scorer(invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Warm scoring of 100 synthetic invoices (after detectors loaded once)."""
    from backend.fraud_detection.fraud_scorer import FraudScorer
    from backend.fraud_detection.vendor_anomaly import VendorAnomalyDetector
    from backend.fraud_detection.autoencoder import AutoencoderAnomalyDetector
    from backend.fraud_detection.duplicate_detector import DuplicateDetector

    clean = [r for r in invoices if not r["is_fraud"]]
    vd = VendorAnomalyDetector()
    vd.fit(clean)
    ae = AutoencoderAnomalyDetector(epochs=40)
    ae.fit(clean)
    dd = DuplicateDetector()
    dd.load_existing_invoices(clean[:80])
    scorer = FraudScorer(duplicate_detector=dd, vendor_detector=vd, autoencoder_detector=ae)

    samples = []
    for inv in invoices[:100]:
        t0 = time.perf_counter()
        scorer.score_invoice(inv)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return _stats(samples)


def bench_embedding_search(invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Measure repeated identical query searches (shows query embedding cache effect)."""
    from backend.embeddings.embedding_engine import EmbeddingEngine
    with tempfile.TemporaryDirectory() as tmp:
        eng = EmbeddingEngine(index_path=tmp)
        eng.rebuild_index(invoices[:100])
        queries = [
            "cloud PostgreSQL hosting invoice January 2025",
            "domestic flight Bengaluru to Mumbai",
            "ergonomic office chairs stationery",
            "annual statutory compliance audit",
            "SOC 2 readiness gap assessment",
        ]
        # Cold pass (first time each query is seen)
        cold = []
        for q in queries:
            t0 = time.perf_counter()
            eng.search(q, top_k=5)
            cold.append((time.perf_counter() - t0) * 1000.0)
        # Warm pass (repeated queries, 4 rounds = 20 lookups)
        warm = []
        for _ in range(4):
            for q in queries:
                t0 = time.perf_counter()
                eng.search(q, top_k=5)
                warm.append((time.perf_counter() - t0) * 1000.0)
    return {"cold": _stats(cold), "warm": _stats(warm)}


def bench_security_store() -> Dict[str, Any]:
    """Measure SecurityStore ingestion & dashboard summary query latency."""
    from backend.security.event_schema import EventSeverity, SecurityEvent
    from backend.security.event_store import SecurityStore

    with tempfile.TemporaryDirectory() as tmp:
        store = SecurityStore(database_url=f"sqlite:///{Path(tmp) / 'sec_perf.db'}")
        t_ing0 = time.perf_counter()
        for i in range(250):
            ev = SecurityEvent(
                source="bench",
                event_type="auth.failure" if i % 5 == 0 else ("authz.denied" if i % 7 == 0 else "api.request"),
                actor_id=f"user_{i % 25}",
                resource_id=f"/api/invoices/{i % 50}",
                severity=EventSeverity.MEDIUM if i % 5 == 0 else EventSeverity.INFO,
                outcome="failure" if i % 5 == 0 else "success",
                is_synthetic=True,
            )
            store.ingest_event(ev, dedup_bucket_seconds=0)
        ingest_ms = (time.perf_counter() - t_ing0) * 1000.0

        dash_samples = []
        for _ in range(25):
            t0 = time.perf_counter()
            store.get_dashboard_summary()
            dash_samples.append((time.perf_counter() - t0) * 1000.0)

        query_samples = []
        for _ in range(25):
            t0 = time.perf_counter()
            store.query_events(severity="medium", limit=100)
            query_samples.append((time.perf_counter() - t0) * 1000.0)

        store.engine.dispose()

    return {
        "ingest_250_total_ms": round(ingest_ms, 2),
        "ingest_throughput_eps": round(250.0 / max(ingest_ms / 1000.0, 1e-6), 1),
        "dashboard_summary": _stats(dash_samples),
        "query_events": _stats(query_samples),
    }


def bench_detection_rules_scaling() -> Dict[str, Any]:
    """Measure rule evaluation over 1,000 events across 100 actors (exposes O(A*N) quadratic scan!)."""
    from backend.security.detection_rules import evaluate_rules
    from backend.security.event_schema import EventSeverity, SecurityEvent

    base = datetime(2025, 3, 1, 10, 0, 0, tzinfo=timezone.utc)
    events = []
    for i in range(1000):
        et = "auth.failure" if i % 6 == 0 else ("auth.success" if i % 6 == 1 else "api.request")
        events.append(SecurityEvent(
            timestamp=(base + timedelta(seconds=i * 2)).isoformat(),
            source="bench",
            event_type=et,
            actor_id=f"actor_{i % 100}",
            source_ip=f"10.0.{i % 5}.{i % 250}",
            resource_id=f"/api/r/{i % 20}",
            severity=EventSeverity.LOW,
            outcome="failure" if et == "auth.failure" else "success",
            is_synthetic=True,
        ).model_dump())

    return _time_fn(lambda: evaluate_rules(events), repeats=10)


def bench_db_manager(invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Measure DatabaseManager insert & summary/list queries."""
    from backend.database.db_manager import DatabaseManager
    with tempfile.TemporaryDirectory() as tmp:
        db = DatabaseManager(database_url=f"sqlite:///{Path(tmp) / 'inv_perf.db'}")
        db.init_db()
        rows = [
            {
                "invoice_number": inv["invoice_number"],
                "vendor_name": inv["vendor_name"],
                "gst_number": inv["gst_number"],
                "invoice_date": inv["invoice_date"],
                "subtotal": inv["subtotal"],
                "tax_amount": inv["tax_amount"],
                "total_amount": inv["total_amount"],
                "expense_category": inv["expense_category"],
                "file_name": inv["file_name"],
                "raw_text": inv["raw_text"],
            }
            for inv in invoices[:120]
        ]
        t0 = time.perf_counter()
        db.add_invoices_batch(rows)
        insert_ms = (time.perf_counter() - t0) * 1000.0

        list_stats = _time_fn(lambda: db.get_all_invoices(limit=120), repeats=20)
        summary_stats = _time_fn(lambda: db.get_summary_stats(), repeats=20)
        db.engine.dispose()
    return {
        "batch_insert_120_ms": round(insert_ms, 2),
        "get_all_invoices_120": list_stats,
        "get_summary_stats": summary_stats,
    }


def bench_api_endpoints() -> Dict[str, Any]:
    """Measure real FastAPI endpoints via TestClient (incl. middleware overhead)."""
    from fastapi.testclient import TestClient
    from backend.api.main import app

    client = TestClient(app)
    endpoints = [
        "/api/health",
        "/api/invoices",
        "/api/analytics",
        "/api/security/dashboard",
        "/api/security/siem/rules",
        "/api/security/graph/vendors",
        "/api/security/risk/entities",
    ]
    out: Dict[str, Any] = {}
    for ep in endpoints:
        # Warm-up 1 call
        client.get(ep)
        out[ep] = _time_fn(lambda e=ep: client.get(e), repeats=15)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()

    tracemalloc.start()
    invoices = load_dataset()

    t_all = time.perf_counter()
    results = {
        "label": args.label,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "duplicate_detector_40_seq": bench_duplicate_detector(invoices),
        "fraud_scorer_100": bench_fraud_scorer(invoices),
        "embedding_search": bench_embedding_search(invoices),
        "security_store": bench_security_store(),
        "detection_rules_1000_events": bench_detection_rules_scaling(),
        "db_manager": bench_db_manager(invoices),
        "api_endpoints": bench_api_endpoints(),
    }
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results["peak_traced_memory_mb"] = round(peak_bytes / (1024 * 1024), 2)
    results["total_bench_seconds"] = round(time.perf_counter() - t_all, 2)

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"perf_{args.label}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Saved: {out_path}")
    print(f"  duplicate_detector_40_seq total: {results['duplicate_detector_40_seq']['total_ms']:.1f} ms (p50={results['duplicate_detector_40_seq']['p50_ms']:.1f} ms)")
    print(f"  fraud_scorer_100:                mean={results['fraud_scorer_100']['mean_ms']:.2f} ms (p95={results['fraud_scorer_100']['p95_ms']:.2f} ms)")
    print(f"  embedding_search cold/warm mean: {results['embedding_search']['cold']['mean_ms']:.2f} / {results['embedding_search']['warm']['mean_ms']:.2f} ms")
    print(f"  security_store dashboard p50:    {results['security_store']['dashboard_summary']['p50_ms']:.2f} ms | ingest={results['security_store']['ingest_throughput_eps']:.1f} eps")
    print(f"  detection_rules_1000_events p50: {results['detection_rules_1000_events']['p50_ms']:.2f} ms")
    print(f"  db_manager get_all p50:          {results['db_manager']['get_all_invoices_120']['p50_ms']:.2f} ms | summary p50={results['db_manager']['get_summary_stats']['p50_ms']:.2f} ms")
    print(f"  api /api/security/graph p50:     {results['api_endpoints']['/api/security/graph/vendors']['p50_ms']:.2f} ms")
    print(f"  api /api/security/dashboard p50: {results['api_endpoints']['/api/security/dashboard']['p50_ms']:.2f} ms")
    print(f"  peak_traced_memory_mb:           {results['peak_traced_memory_mb']} MB")


if __name__ == "__main__":
    main()
