"""
Fraud Scorer — orchestrates all fraud detection sub-modules and
produces a unified fraud score with detailed flag breakdown.

The final score is a weighted average of individual checks:
  - Duplicate detection       (weight: 0.30)
  - GST validation            (weight: 0.18)
  - Amount consistency        (weight: 0.22)
  - Vendor anomaly            (weight: 0.15)
  - Autoencoder anomaly       (weight: 0.15)
"""

import math
from typing import Dict, Any, List, Optional
from loguru import logger

from backend.fraud_detection.duplicate_detector import DuplicateDetector
from backend.fraud_detection.gst_validator import GSTValidator
from backend.fraud_detection.amount_checker import AmountChecker
from backend.fraud_detection.vendor_anomaly import VendorAnomalyDetector
from backend.fraud_detection.autoencoder import AutoencoderAnomalyDetector
import config


class FraudScorer:
    """
    Unified fraud scoring engine that aggregates signals from
    all detection sub-modules including the PyTorch autoencoder.
    """

    # Weight each sub-module's contribution to main fraud score.
    # Duplicate weight reduced from 0.30 — raw similarity was inflating scores.
    WEIGHTS = {
        "duplicate": 0.20,
        "gst": 0.20,
        "amount": 0.25,
        "vendor": 0.17,
        "autoencoder": 0.18,
    }

    def __init__(
        self,
        duplicate_detector: Optional[DuplicateDetector] = None,
        gst_validator: Optional[GSTValidator] = None,
        amount_checker: Optional[AmountChecker] = None,
        vendor_detector: Optional[VendorAnomalyDetector] = None,
        autoencoder_detector: Optional[AutoencoderAnomalyDetector] = None,
        weights: Optional[Dict[str, float]] = None,
        medium_threshold: Optional[float] = None,
        high_threshold: Optional[float] = None,
        enable_severity_floor: bool = True,
    ):
        self.duplicate_detector = duplicate_detector or DuplicateDetector()
        self.gst_validator = gst_validator or GSTValidator()
        self.amount_checker = amount_checker or AmountChecker()
        self.vendor_detector = vendor_detector or VendorAnomalyDetector()
        self.autoencoder_detector = autoencoder_detector or AutoencoderAnomalyDetector()
        self.weights = dict(weights) if weights is not None else dict(self.WEIGHTS)
        self.medium_threshold = (
            float(medium_threshold) if medium_threshold is not None else float(config.FRAUD_SCORE_MEDIUM_THRESHOLD)
        )
        self.high_threshold = (
            float(high_threshold) if high_threshold is not None else float(config.FRAUD_SCORE_HIGH_THRESHOLD)
        )
        self.enable_severity_floor = enable_severity_floor

    def score_invoice(self, invoice_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run all fraud checks and compute a unified score.

        Args:
            invoice_data: Extracted invoice data dictionary.

        Returns:
            Comprehensive fraud result dictionary.
        """
        # --- Run each sub-module ---
        dup_result = self.duplicate_detector.check_duplicate(invoice_data)
        gst_result = self.gst_validator.validate(invoice_data)
        amt_result = self.amount_checker.check(invoice_data)
        vendor_result = self.vendor_detector.check_vendor(invoice_data)
        ae_result = self.autoencoder_detector.check_invoice(invoice_data)

        # --- Extract and normalize scores ---
        # Duplicate: use binary flag, not raw similarity.
        # Raw cosine similarity (e.g. 0.60) was inflating fraud scores.
        dup_score_raw = dup_result["duplicate_score"]
        dup_score_normalized = 1.0 if dup_result["is_duplicate"] else 0.0

        scores = {
            "duplicate": dup_score_normalized,
            "gst": gst_result["gst_validity_score"],
            "amount": amt_result["mismatch_score"],
            "vendor": vendor_result["anomaly_score"],
            "autoencoder": ae_result["anomaly_score"],
        }

        # --- Weighted average ---
        contributions = {
            k: round(scores[k] * self.weights[k], 4) for k in self.weights
        }
        weighted_score = sum(contributions.values())

        # --- Optional document integrity check (SHA-256) & exact file hash duplicate check ---
        integrity_mismatch = False
        exact_file_duplicate = False
        expected_hash = invoice_data.get("expected_sha256")
        file_sha256 = invoice_data.get("file_sha256")
        existing_file_hashes = invoice_data.get("existing_file_sha256") or set()
        if file_sha256 and file_sha256 in existing_file_hashes:
            exact_file_duplicate = True
        raw_text = invoice_data.get("raw_text")
        doc_sha256 = None
        if isinstance(raw_text, str) and raw_text:
            import hashlib
            doc_sha256 = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            if expected_hash and expected_hash != doc_sha256:
                integrity_mismatch = True

        # --- Count distinct deterministic fraud signals for multi-signal HIGH calibration ---
        payment_changed = bool(vendor_result.get("payment_details_changed"))
        strong_signals = sum([
            bool(dup_result["is_duplicate"] or exact_file_duplicate),
            bool(not gst_result["is_valid"]),
            bool(amt_result["has_mismatch"] and scores["amount"] >= 0.20),
            bool(vendor_result["is_anomaly"] and scores["vendor"] >= 0.65),
        ])

        # --- High-confidence deterministic severity floor ---
        # A single maxed weighted signal (0.17–0.25) previously stayed below MEDIUM (0.40),
        # and 2+ concurrent fraud signals stayed below HIGH (0.70).
        floor_applied = None
        fraud_score = weighted_score
        if self.enable_severity_floor:
            if integrity_mismatch:
                fraud_score = max(fraud_score, self.high_threshold)
                floor_applied = "DOCUMENT_INTEGRITY_MISMATCH"
            elif strong_signals >= 2:
                fraud_score = max(fraud_score, self.high_threshold + 0.05)
                floor_applied = "MULTI_SIGNAL_HIGH_FLOOR"
            elif payment_changed:
                fraud_score = max(fraud_score, self.high_threshold)
                floor_applied = "PAYMENT_DETAILS_CHANGED_FLOOR"
            elif dup_result["is_duplicate"] or exact_file_duplicate:
                fraud_score = max(fraud_score, self.medium_threshold + 0.05)
                floor_applied = "EXACT_FILE_DUPLICATE_FLOOR" if exact_file_duplicate else "DUPLICATE_FLOOR"
            elif not gst_result["is_valid"]:
                fraud_score = max(fraud_score, self.medium_threshold + 0.02)
                floor_applied = "INVALID_GST_FLOOR"
            elif amt_result["has_mismatch"] and scores["amount"] >= 0.20:
                fraud_score = max(fraud_score, self.medium_threshold + 0.02)
                floor_applied = "AMOUNT_MISMATCH_FLOOR"
            elif vendor_result["is_anomaly"] and scores["vendor"] >= 0.65:
                fraud_score = max(fraud_score, self.medium_threshold)
                floor_applied = "VENDOR_ANOMALY_FLOOR"

        fraud_score = round(min(1.0, fraud_score), 3)

        # --- Determine risk level ---
        if fraud_score >= self.high_threshold:
            risk_level = "HIGH"
            fraud_classification = "financial_fraud_high_risk"
        elif fraud_score >= self.medium_threshold:
            risk_level = "MEDIUM"
            fraud_classification = "financial_fraud_suspected"
        else:
            risk_level = "LOW"
            fraud_classification = "clean"

        # --- Compile flags ---
        flags = []
        if dup_result["is_duplicate"] or exact_file_duplicate:
            flags.append("DUPLICATE")
        if exact_file_duplicate:
            flags.append("EXACT_FILE_DUPLICATE")
        if not gst_result["is_valid"]:
            flags.append("INVALID_GST")
        if amt_result["has_mismatch"]:
            flags.append("AMOUNT_MISMATCH")
        if vendor_result["is_anomaly"]:
            flags.append("SUSPICIOUS_VENDOR")
        if payment_changed:
            flags.append("PAYMENT_DETAILS_CHANGED")
        if ae_result["is_anomaly"]:
            flags.append("AUTOENCODER_ANOMALY")
        if integrity_mismatch:
            flags.append("DOCUMENT_INTEGRITY_MISMATCH")

        # --- Build comprehensive result ---
        result = {
            # Overall
            "fraud_score": fraud_score,
            "weighted_score": round(min(1.0, weighted_score), 3),
            "risk_level": risk_level,
            "fraud_classification": fraud_classification,
            "flags": flags,
            "explainability": {
                "contributions": contributions,
                "weights": dict(self.weights),
                "severity_floor_applied": floor_applied,
                "document_sha256": doc_sha256,
                "file_sha256": file_sha256,
                "exact_file_duplicate": exact_file_duplicate,
                "integrity_mismatch": integrity_mismatch,
            },

            # Individual scores (raw values for DB storage / display)
            "duplicate_score": max(dup_score_raw, 1.0 if exact_file_duplicate else 0.0),
            "gst_validity_score": scores["gst"],
            "amount_mismatch_score": scores["amount"],
            "vendor_anomaly_score": scores["vendor"],
            "autoencoder_score": scores["autoencoder"],

            # Boolean flags (for DB storage)
            "is_duplicate": bool(dup_result["is_duplicate"] or exact_file_duplicate),
            "is_suspicious_vendor": vendor_result["is_anomaly"],
            "has_amount_mismatch": amt_result["has_mismatch"],
            "is_anomaly": (
                vendor_result["is_anomaly"]
                or amt_result["has_mismatch"]
                or ae_result["is_anomaly"]
            ),

            # Detailed breakdowns
            "duplicate_of_invoice_id": dup_result.get("duplicate_of_id"),
            "flags_detail": {
                "duplicate": dup_result,
                "gst": gst_result,
                "amount": amt_result,
                "vendor": vendor_result,
                "autoencoder": ae_result,
            },
            "notes": self._generate_summary(flags, fraud_score, risk_level),
        }

        logger.info(
            f"Fraud score: {fraud_score} ({risk_level}) — "
            f"Flags: {flags if flags else 'None'}"
        )
        return self._sanitize_for_json(result)

    def _sanitize_for_json(self, obj: Any) -> Any:
        import numpy as np
        if isinstance(obj, float) and not math.isfinite(obj):
            return 0.0
        if isinstance(obj, np.generic):
            val = obj.item()
            if isinstance(val, float) and not math.isfinite(val):
                return 0.0
            return val
        if isinstance(obj, dict):
            return {k: self._sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._sanitize_for_json(v) for v in obj]
        return obj

    @staticmethod
    def _generate_summary(flags: List[str], score: float, level: str) -> str:
        """Generate a human-readable summary note."""
        if not flags:
            return f"Invoice appears clean. Risk: {level} (score: {score})"
        flag_str = ", ".join(flags)
        return (
            f"Invoice flagged with {len(flags)} issue(s): {flag_str}. "
            f"Risk Level: {level} (score: {score})"
        )

    def score_batch(
        self, invoices: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Score multiple invoices and return list of results."""
        return [self.score_invoice(inv) for inv in invoices]
