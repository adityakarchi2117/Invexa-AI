"""Tests for Phase 1: deterministic labelled synthetic invoice dataset generator."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from backend.fraud_detection.gst_validator import GSTValidator
from eval.gen_data import (
    DEFAULT_OUTPUT_DIR,
    generate_dataset,
    save_dataset,
    summarize_dataset,
)

REQUIRED_PIPELINE_KEYS = {
    "id",
    "invoice_number",
    "vendor_name",
    "gst_number",
    "invoice_date",
    "due_date",
    "subtotal",
    "tax_amount",
    "cgst",
    "sgst",
    "igst",
    "total_amount",
    "currency",
    "expense_category",
    "line_items",
    "notes",
    "raw_text",
    "is_fraud",
    "fraud_types",
    "is_synthetic",
}

EXPECTED_FRAUD_TYPES = {"duplicate", "invalid_gst", "amount_mismatch", "vendor_anomaly"}


def test_generator_determinism():
    ds1 = generate_dataset(seed=42)
    ds2 = generate_dataset(seed=42)
    assert ds1 == ds2

    ds3 = generate_dataset(seed=99)
    assert ds1 != ds3


def test_dataset_size_and_label_counts():
    ds = generate_dataset(seed=42)
    assert len(ds) >= 200

    summary = summarize_dataset(ds)
    assert summary["clean"] == 160
    assert summary["fraud"] == 104
    assert summary["total"] == 264

    for ft in EXPECTED_FRAUD_TYPES:
        assert summary["label_counts"][ft] >= 20, f"Too few {ft} examples"

    # Must include combined multi-label invoices
    multi_label = [r for r in ds if len(r["fraud_types"]) > 1]
    assert len(multi_label) == 24


def test_schema_validity_and_pipeline_shape():
    ds = generate_dataset(seed=42)
    gst_validator = GSTValidator()
    ids = set()

    for rec in ds:
        assert REQUIRED_PIPELINE_KEYS.issubset(rec.keys())
        assert isinstance(rec["id"], int)
        assert rec["id"] not in ids
        ids.add(rec["id"])

        assert rec["is_synthetic"] is True
        assert isinstance(rec["is_fraud"], bool)
        assert isinstance(rec["fraud_types"], list)
        assert rec["is_fraud"] == bool(rec["fraud_types"])
        assert set(rec["fraud_types"]).issubset(EXPECTED_FRAUD_TYPES)

        assert isinstance(rec["invoice_number"], str) and rec["invoice_number"]
        assert isinstance(rec["vendor_name"], str) and rec["vendor_name"]
        assert isinstance(rec["invoice_date"], str) and len(rec["invoice_date"]) == 10
        assert isinstance(rec["total_amount"], float)
        assert isinstance(rec["subtotal"], float)
        assert isinstance(rec["tax_amount"], float)
        assert rec["expense_category"] in config.EXPENSE_CATEGORIES
        assert isinstance(rec["line_items"], list) and len(rec["line_items"]) >= 1
        assert isinstance(rec["raw_text"], str) and "TAX INVOICE" in rec["raw_text"]

        # Clean invoices must pass real GSTValidator checksum and amount math
        if not rec["is_fraud"]:
            gst_res = gst_validator.validate(rec)
            assert gst_res["is_valid"] is True, f"Clean inv {rec['id']} failed GST: {gst_res}"
            assert abs((rec["subtotal"] + rec["tax_amount"]) - rec["total_amount"]) <= 0.02
            assert abs((rec["cgst"] + rec["sgst"] + rec["igst"]) - rec["tax_amount"]) <= 0.02
            item_sum = sum(it["amount"] for it in rec["line_items"])
            assert abs(item_sum - rec["subtotal"]) <= 0.05

        # Invalid GST cases must actually fail real GSTValidator
        if "invalid_gst" in rec["fraud_types"]:
            gst_res = gst_validator.validate(rec)
            assert gst_res["is_valid"] is False, f"Invalid GST inv {rec['id']} passed: {gst_res}"


def test_duplicate_references_valid():
    ds = generate_dataset(seed=42)
    by_id = {r["id"]: r for r in ds}
    dup_recs = [r for r in ds if "duplicate" in r["fraud_types"]]
    assert len(dup_recs) >= 20
    for rec in dup_recs:
        assert rec["duplicate_of_id"] in by_id


def test_save_dataset_writes_json_and_csv(tmp_path):
    ds = generate_dataset(seed=42)
    json_path, csv_path = save_dataset(ds, output_dir=tmp_path, seed=42)
    assert json_path.exists()
    assert csv_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["is_synthetic"] is True
    assert payload["metadata"]["seed"] == 42
    assert len(payload["invoices"]) == len(ds)


def test_committed_dataset_matches_seed():
    committed = DEFAULT_OUTPUT_DIR / "synthetic_invoices.json"
    if committed.exists():
        payload = json.loads(committed.read_text(encoding="utf-8"))
        assert payload["metadata"]["is_synthetic"] is True
        assert payload["invoices"] == generate_dataset(seed=payload["metadata"]["seed"])
