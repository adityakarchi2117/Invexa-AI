"""Tests for Phase 2: fraud evaluation metrics, threshold sweep, and ablation wiring."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.fraud_detection.fraud_scorer import FraudScorer
from eval.fraud_eval import (
    SIGNALS,
    _NoOpAmountChecker,
    _NoOpAutoencoderDetector,
    _NoOpDuplicateDetector,
    _NoOpGSTValidator,
    _NoOpVendorDetector,
    compute_binary_metrics,
    make_ablated_scorer,
    score_from_signal_values,
    threshold_sweep,
)


def test_compute_binary_metrics_toy():
    y_true = [True, True, False, False, True, False]
    y_pred = [True, False, True, False, True, False]
    m = compute_binary_metrics(y_true, y_pred)
    assert m["tp"] == 2
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["tn"] == 2
    assert m["precision"] == round(2 / 3, 4)
    assert m["recall"] == round(2 / 3, 4)
    assert m["f1"] == round(2 / 3, 4)
    assert m["fpr"] == round(1 / 3, 4)


def test_compute_binary_metrics_zero_division():
    m = compute_binary_metrics([False, False], [False, False])
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0
    assert m["fpr"] == 0.0


def test_threshold_sweep_tradeoff():
    y_true = [True, True, False, False]
    scores = [0.9, 0.5, 0.4, 0.1]
    rows = threshold_sweep(y_true, scores, thresholds=[0.1, 0.5, 0.9])
    assert [r["threshold"] for r in rows] == [0.1, 0.5, 0.9]
    # Recall should be non-increasing as threshold increases
    assert rows[0]["recall"] >= rows[1]["recall"] >= rows[2]["recall"]
    # At 0.5, both positives >= 0.5 and both negatives < 0.5
    assert rows[1]["precision"] == 1.0
    assert rows[1]["recall"] == 1.0
    assert rows[1]["f1"] == 1.0


def test_ablation_wiring_matches_real_fraud_scorer():
    """Verify disabling each signal via make_ablated_scorer matches score_from_signal_values."""

    class _AlwaysOneDup:
        def check_duplicate(self, inv):
            return {"is_duplicate": True, "duplicate_score": 1.0, "duplicate_of_id": 1, "details": "hit"}

    class _AlwaysOneGST:
        def validate(self, inv):
            return {"is_valid": False, "gst_validity_score": 1.0, "issues": ["bad"], "details": "hit"}

    class _AlwaysOneAmt:
        def check(self, inv):
            return {"has_mismatch": True, "mismatch_score": 1.0, "issues": ["bad"], "details": "hit"}

    class _AlwaysOneVendor:
        def check_vendor(self, inv):
            return {"is_anomaly": True, "anomaly_score": 0.8, "details": "hit"}

    class _AlwaysOneAE:
        def check_invoice(self, inv):
            return {"is_anomaly": True, "anomaly_score": 0.6, "reconstruction_error": 1.0, "details": "hit"}

    base = FraudScorer(
        duplicate_detector=_AlwaysOneDup(),
        gst_validator=_AlwaysOneGST(),
        amount_checker=_AlwaysOneAmt(),
        vendor_detector=_AlwaysOneVendor(),
        autoencoder_detector=_AlwaysOneAE(),
        enable_severity_floor=False,
    )
    sample = {"id": 99, "invoice_number": "INV-X", "total_amount": 1000.0}
    full = base.score_invoice(sample)

    sig_values = {
        "duplicate": 1.0 if full["is_duplicate"] else 0.0,
        "gst": full["gst_validity_score"],
        "amount": full["amount_mismatch_score"],
        "vendor": full["vendor_anomaly_score"],
        "autoencoder": full["autoencoder_score"],
    }
    assert full["fraud_score"] == score_from_signal_values(sig_values)

    for sig in SIGNALS:
        abl_scorer = make_ablated_scorer(base, sig)
        abl_res = abl_scorer.score_invoice(sample)
        expected = score_from_signal_values(sig_values, disabled_signal=sig)
        assert abl_res["fraud_score"] == expected, f"Mismatch when disabling {sig}"
        assert abl_res["fraud_score"] < full["fraud_score"]


def test_noop_stubs_return_expected_keys():
    inv = {"id": 1}
    assert _NoOpDuplicateDetector().check_duplicate(inv)["is_duplicate"] is False
    assert _NoOpGSTValidator().validate(inv)["is_valid"] is True
    assert _NoOpAmountChecker().check(inv)["has_mismatch"] is False
    assert _NoOpVendorDetector().check_vendor(inv)["is_anomaly"] is False
    assert _NoOpAutoencoderDetector().check_invoice(inv)["is_anomaly"] is False
