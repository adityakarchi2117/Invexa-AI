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
    ):
        self.duplicate_detector = duplicate_detector or DuplicateDetector()
        self.gst_validator = gst_validator or GSTValidator()
        self.amount_checker = amount_checker or AmountChecker()
        self.vendor_detector = vendor_detector or VendorAnomalyDetector()
        self.autoencoder_detector = autoencoder_detector or AutoencoderAnomalyDetector()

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
        fraud_score = sum(
            scores[k] * self.WEIGHTS[k] for k in self.WEIGHTS
        )
        fraud_score = round(min(1.0, fraud_score), 3)

        # --- Determine risk level ---
        if fraud_score >= config.FRAUD_SCORE_HIGH_THRESHOLD:
            risk_level = "HIGH"
        elif fraud_score >= config.FRAUD_SCORE_MEDIUM_THRESHOLD:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # --- Compile flags ---
        flags = []
        if dup_result["is_duplicate"]:
            flags.append("DUPLICATE")
        if not gst_result["is_valid"]:
            flags.append("INVALID_GST")
        if amt_result["has_mismatch"]:
            flags.append("AMOUNT_MISMATCH")
        if vendor_result["is_anomaly"]:
            flags.append("SUSPICIOUS_VENDOR")
        if ae_result["is_anomaly"]:
            flags.append("AUTOENCODER_ANOMALY")

        # --- Build comprehensive result ---
        result = {
            # Overall
            "fraud_score": fraud_score,
            "risk_level": risk_level,
            "flags": flags,

            # Individual scores (raw values for DB storage / display)
            "duplicate_score": dup_score_raw,
            "gst_validity_score": scores["gst"],
            "amount_mismatch_score": scores["amount"],
            "vendor_anomaly_score": scores["vendor"],
            "autoencoder_score": scores["autoencoder"],

            # Boolean flags (for DB storage)
            "is_duplicate": dup_result["is_duplicate"],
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
