"""Tests for extracted-field fraud checks, scoring calibration, tiny-DB guard, labelling API, and regex fallback."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.db_manager import DatabaseManager
from backend.extraction.field_extractor import FieldExtractor
from backend.fraud_detection.amount_checker import AmountChecker, parse_amount_in_words
from backend.fraud_detection.duplicate_detector import DuplicateDetector
from backend.fraud_detection.fraud_scorer import FraudScorer
from backend.fraud_detection.vendor_anomaly import VendorAnomalyDetector


def test_amount_in_words_parser_and_mismatch():
    assert parse_amount_in_words("Forty Nine Only") == 49.0
    assert parse_amount_in_words("Five Thousand Nine Hundred Ninety Nine Only") == 5999.0
    assert parse_amount_in_words("Rupees One Lakh Twenty Five Thousand Only") == 125000.0
    assert parse_amount_in_words("Ten and Fifty Paise Only") == 10.50

    checker = AmountChecker()
    clean = checker.check({
        "subtotal": 5083.90,
        "tax_amount": 915.10,
        "cgst": 457.55,
        "sgst": 457.55,
        "total_amount": 5999.0,
        "amount_in_words": "Five Thousand Nine Hundred Ninety Nine Only",
    })
    assert clean["has_mismatch"] is False

    bad = checker.check({
        "subtotal": 5083.90,
        "tax_amount": 915.10,
        "total_amount": 5999.0,
        "amount_in_words": "Nine Thousand Only",
    })
    assert bad["has_mismatch"] is True
    assert any("Amount in words" in i for i in bad["issues"])


def test_discount_cess_math_and_gst_slab_check():
    checker = AmountChecker()
    with_disc_cess = checker.check({
        "subtotal": 1000.0,
        "discount": 100.0,
        "tax_amount": 180.0,
        "cess": 20.0,
        "total_amount": 1100.0,
    })
    assert with_disc_cess["has_mismatch"] is False

    non_std_slab = checker.check({
        "subtotal": 1000.0,
        "tax_amount": 145.0,
        "total_amount": 1145.0,
    })
    assert non_std_slab["has_mismatch"] is True
    assert any("Non-standard GST rate" in i for i in non_std_slab["issues"])


def test_vendor_tiny_db_guard_and_payment_change():
    det = VendorAnomalyDetector()
    history = [
        {
            "id": 1,
            "vendor_name": "Acme Corp",
            "total_amount": 10000.0,
            "payment": {"account_number": "1234567890", "ifsc": "HDFC0001234", "upi_id": "acme@okhdfc"},
        },
        {
            "id": 2,
            "vendor_name": "Beta Supplies",
            "total_amount": 12000.0,
            "payment": {"account_number": "9999999999", "ifsc": "ICIC0000001"},
        },
    ]
    det.fit(history)
    # Tiny DB (<10 distinct vendors) skips Isolation Forest
    assert det._if_ready is False
    # Payment change STILL caught deterministically!
    res = det.check_vendor({
        "vendor_name": "Acme Corp",
        "total_amount": 10500.0,
        "payment": {"account_number": "5555555555", "ifsc": "SBIN0009999"},
    })
    assert res["is_anomaly"] is True
    assert res["payment_details_changed"] is True
    assert res["anomaly_score"] >= 0.75


def test_fraud_scorer_multi_signal_high_and_exact_file_hash():
    dup = DuplicateDetector()
    dup.load_existing_invoices([{
        "id": 1, "invoice_number": "INV-900", "vendor_name": "Vendor X",
        "gst_number": "27AADCT1234F1Z5", "total_amount": 11800.0, "invoice_date": "2024-06-01",
    }])
    scorer = FraudScorer(duplicate_detector=dup)

    # 2+ strong signals (duplicate + invalid GST) now escalate to HIGH
    multi = scorer.score_invoice({
        "id": 2, "invoice_number": "INV-900", "vendor_name": "Vendor X",
        "gst_number": "INVALIDGST", "subtotal": 10000.0, "tax_amount": 1800.0,
        "total_amount": 11800.0, "invoice_date": "2024-06-01",
    })
    assert multi["risk_level"] == "HIGH"
    assert multi["explainability"]["severity_floor_applied"] == "MULTI_SIGNAL_HIGH_FLOOR"

    # Exact file SHA-256 duplicate flag
    exact = scorer.score_invoice({
        "id": 3, "invoice_number": "INV-999", "vendor_name": "Other",
        "gst_number": "27AADCT1234F1Z5", "subtotal": 100.0, "tax_amount": 18.0,
        "total_amount": 118.0, "file_sha256": "abc123", "existing_file_sha256": {"abc123"},
    })
    assert "EXACT_FILE_DUPLICATE" in exact["flags"]
    assert exact["is_duplicate"] is True


def test_amazon_pdf_regex_total_fallback():
    pdf_path = PROJECT_ROOT / "data" / "uploads" / "invoicehadphones_20261226163208_fdad3391.pdf"
    if not pdf_path.is_file():
        return
    import pymupdf
    fe = FieldExtractor()
    with pymupdf.open(str(pdf_path)) as doc:
        totals = [fe.extract(pg.get_text("text") or "", extraction_mode="regex").get("total_amount") for pg in doc]
    assert totals == [49.0, 5999.0]


def test_invoice_label_api_switches_evaluation_live(tmp_path, monkeypatch):
    import backend.api.main as main_mod

    temp_db = DatabaseManager(database_url=f"sqlite:///{tmp_path / 'lbl.db'}")
    temp_db.init_db()
    inv = temp_db.add_invoice({
        "invoice_number": "LBL-1",
        "vendor_name": "Test Vendor",
        "total_amount": 1180.0,
        "file_name": "lbl.pdf",
        "extracted_json": {"invoice_number": "LBL-1"},
    })
    temp_db.add_fraud_result({
        "invoice_id": inv["id"],
        "fraud_score": 0.8,
        "duplicate_score": 0.0,
        "gst_validity_score": 0.0,
        "amount_mismatch_score": 0.5,
        "vendor_anomaly_score": 0.0,
        "autoencoder_score": 0.0,
        "is_duplicate": False,
        "is_suspicious_vendor": False,
        "has_amount_mismatch": True,
        "is_anomaly": True,
        "flags_detail": {},
        "notes": "test",
    })
    monkeypatch.setattr(main_mod, "db", temp_db)

    client = TestClient(main_mod.app)
    resp = client.patch(f"/api/invoices/{inv['id']}/label", json={"is_fraud": True, "notes": "confirmed tamper"})
    assert resp.status_code == 200
    assert resp.json()["is_fraud"] is True

    ev = client.get("/api/evaluation")
    assert ev.status_code == 200
    fraud = ev.json()["fraud"]
    assert fraud["labelled_samples"] == 1
    assert fraud["true_positive"] == 1
    assert fraud["precision"] == 1.0
    assert fraud["recall"] == 1.0
    temp_db.engine.dispose()
