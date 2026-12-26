"""
Vendor Anomaly Detector — uses Isolation Forest to flag
statistically unusual vendor billing patterns.

Features used:
  - Average invoice amount per vendor
  - Invoice frequency (count)
  - Spending variance
  - Max single invoice amount

A vendor is flagged when their billing pattern deviates
significantly from the norm across all vendors.
"""

import numpy as np
from typing import List, Dict, Any, Optional
from collections import defaultdict
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from loguru import logger
import config


class VendorAnomalyDetector:
    """
    Detects anomalous vendor behaviour using Isolation Forest
    on derived billing features.
    """

    MIN_VENDORS_FOR_IF = 10

    def __init__(self, contamination: float = None):
        self.contamination = contamination or config.ANOMALY_CONTAMINATION
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=100,
            random_state=42,
        )
        self.scaler = StandardScaler()
        self._is_fitted = False
        self._if_ready = False
        self._vendor_features: Dict[str, np.ndarray] = {}
        self._vendor_payment_profiles: Dict[str, Dict[str, set]] = {}
        self._feature_matrix: Optional[np.ndarray] = None
        self._vendor_names: List[str] = []
        self._global_amount_mean: float = 0.0
        self._global_amount_std: float = 1.0
        self._min_train_decision: float = -0.15

    @staticmethod
    def _extract_payment_ids(invoice_data: Dict[str, Any]) -> Dict[str, str]:
        """Extract normalized bank account, IFSC, and UPI identifiers."""
        payment = invoice_data.get("payment")
        if not isinstance(payment, dict):
            extracted = invoice_data.get("extracted_json") or {}
            payment = extracted.get("payment") if isinstance(extracted, dict) else None
        if not isinstance(payment, dict):
            return {}
        out: Dict[str, str] = {}
        for key, aliases in (
            ("account_number", ("account_number", "bank_account", "account_no")),
            ("ifsc", ("ifsc", "ifsc_code")),
            ("upi_id", ("upi_id", "upi")),
        ):
            for alias in aliases:
                val = payment.get(alias)
                if val and str(val).strip():
                    out[key] = str(val).strip().upper()
                    break
        return out

    def _build_vendor_features(
        self, invoices: List[Dict[str, Any]]
    ) -> Dict[str, np.ndarray]:
        """
        Aggregate invoice data into per-vendor feature vectors.
        
        Features per vendor:
            [avg_amount, invoice_count, std_amount, max_amount, min_amount]
        """
        vendor_amounts = defaultdict(list)
        payment_profiles: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
        for inv in invoices:
            vendor = inv.get("vendor_name")
            amount = inv.get("total_amount")
            if vendor and amount is not None:
                vendor_amounts[vendor].append(amount)
            if vendor:
                for p_key, p_val in self._extract_payment_ids(inv).items():
                    payment_profiles[vendor][p_key].add(p_val)

        self._vendor_payment_profiles = {v: dict(p) for v, p in payment_profiles.items()}
        features = {}
        for vendor, amounts in vendor_amounts.items():
            arr = np.array(amounts)
            features[vendor] = np.array([
                np.mean(arr),                    # Average amount
                len(arr),                         # Invoice count
                np.std(arr) if len(arr) > 1 else 0,  # Std deviation
                np.max(arr),                     # Max invoice
                np.min(arr),                     # Min invoice
            ])

        return features

    def fit(self, invoices: List[Dict[str, Any]]):
        """
        Train the anomaly detection model on historical invoices.
        
        Args:
            invoices: List of invoice dictionaries.
        """
        self._vendor_features = self._build_vendor_features(invoices)

        # Always compute global amount statistics for deterministic spike checks
        all_amounts = [
            float(inv["total_amount"])
            for inv in invoices
            if inv.get("total_amount") is not None and float(inv["total_amount"]) > 0
        ]
        if all_amounts:
            self._global_amount_mean = float(np.mean(all_amounts))
            self._global_amount_std = max(float(np.std(all_amounts)), 1.0)

        # Guard against noisy Isolation Forest training on tiny vendor sets
        if len(self._vendor_features) < self.MIN_VENDORS_FOR_IF:
            logger.info(
                f"Vendor baseline has {len(self._vendor_features)} distinct vendor(s) "
                f"(< {self.MIN_VENDORS_FOR_IF}) — using deterministic spike/payment checks."
            )
            self._is_fitted = False
            self._if_ready = False
            return

        self._vendor_names = list(self._vendor_features.keys())
        self._feature_matrix = np.array(
            [self._vendor_features[v] for v in self._vendor_names]
        )

        # Scale features
        self._feature_matrix_scaled = self.scaler.fit_transform(
            self._feature_matrix
        )

        # Clamp contamination for small datasets to avoid sklearn warnings
        n = len(self._vendor_names)
        effective_contamination = min(self.contamination, max(0.01, (n - 1) / (2 * n)))
        if effective_contamination != self.contamination:
            self.model = IsolationForest(
                contamination=effective_contamination,
                n_estimators=100,
                random_state=42,
            )

        # Fit Isolation Forest
        self.model.fit(self._feature_matrix_scaled)
        train_scores = self.model.decision_function(self._feature_matrix_scaled)
        self._min_train_decision = float(min(np.min(train_scores), -0.10))

        self._is_fitted = True
        self._if_ready = True
        logger.info(
            f"Vendor anomaly model trained on {len(self._vendor_names)} vendors."
        )

    def check_vendor(self, invoice_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check if the vendor in the given invoice is anomalous.
        Runs deterministic payment-detail change and spike checks even before
        enough distinct vendors exist for Isolation Forest.
        """
        vendor = invoice_data.get("vendor_name")
        amount = invoice_data.get("total_amount")

        if not vendor or amount is None:
            return {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "payment_details_changed": False,
                "details": "Insufficient data for vendor anomaly check.",
            }

        reasons = []
        anomaly_score = 0.0
        prediction = 1
        raw_score = 0.0
        payment_changed = False

        # --- Deterministic Check A: Bank / IFSC / UPI changed for known vendor ---
        hist_pay = self._vendor_payment_profiles.get(vendor, {})
        cur_pay = self._extract_payment_ids(invoice_data)
        for p_key, p_val in cur_pay.items():
            known_vals = hist_pay.get(p_key)
            if known_vals and p_val not in known_vals:
                payment_changed = True
                anomaly_score = max(anomaly_score, 0.75)
                reasons.append(
                    f"payment {p_key} changed to '{p_val}' (historical: {sorted(known_vals)})"
                )

        # --- Deterministic Check B: Vendor spike & unseen extreme amount ---
        is_known = vendor in self._vendor_features
        if is_known:
            features = self._vendor_features[vendor].copy()
            v_mean, _v_cnt, v_std, v_max, _v_min = features
            if v_max > 0 and amount > max(v_max * 2.5, v_mean + max(v_std, 1.0) * 4.0):
                spike_ratio = amount / max(v_mean, 1.0)
                anomaly_score = max(anomaly_score, min(1.0, max(0.65, spike_ratio / 8.0)))
                reasons.append(f"invoice amount {amount:,.2f} is {spike_ratio:.1f}x vendor mean ({v_mean:,.2f})")
        else:
            features = np.array([amount, 1, 0, amount, amount])
            if self._vendor_features and self._global_amount_std > 0:
                z = (amount - self._global_amount_mean) / self._global_amount_std
                if z >= 3.5:
                    anomaly_score = max(anomaly_score, min(1.0, max(0.65, z / 8.0)))
                    reasons.append(f"new vendor with extreme amount z={z:.1f} ({amount:,.2f})")

        # --- Isolation Forest (only when baseline has >= MIN_VENDORS_FOR_IF vendors) ---
        if self._is_fitted and self._if_ready:
            if hasattr(self.scaler, "mean_") and hasattr(self.scaler, "scale_"):
                safe_scale = np.where(self.scaler.scale_ > 1e-8, self.scaler.scale_, 1.0)
                features_scaled = ((features - self.scaler.mean_) / safe_scale).reshape(1, -1)
            else:
                features_scaled = self.scaler.transform(features.reshape(1, -1))

            # Single IsolationForest pass (predict == -1 iff decision_function < 0)
            raw_score = float(self.model.decision_function(features_scaled)[0])
            prediction = -1 if raw_score < 0.0 else 1
            if_score = 0.0 if raw_score >= 0.0 else min(1.0, (-raw_score) / max(abs(self._min_train_decision), 0.10))
            anomaly_score = max(anomaly_score, if_score)

        is_anomaly = (prediction == -1 and anomaly_score >= 0.35) or bool(reasons)
        if is_anomaly and prediction == -1 and not reasons:
            reasons.append(f"IsolationForest outlier (raw={raw_score:.3f})")
        detail = (
            f"Vendor '{vendor}' flagged as anomalous (score: {anomaly_score:.3f}): {'; '.join(reasons)}"
            if is_anomaly
            else f"Vendor '{vendor}' appears normal (score: {anomaly_score:.3f})"
        )

        if is_anomaly:
            logger.warning(detail)

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": round(float(anomaly_score), 3),
            "payment_details_changed": payment_changed,
            "if_enabled": bool(self._is_fitted and self._if_ready),
            "details": detail,
        }

    def get_all_anomalies(self) -> List[Dict[str, Any]]:
        """Get all vendors flagged as anomalous after fitting."""
        if not self._is_fitted:
            return []

        predictions = self.model.predict(self._feature_matrix_scaled)
        scores = self.model.decision_function(self._feature_matrix_scaled)

        anomalies = []
        for i, (vendor, pred, score) in enumerate(
            zip(self._vendor_names, predictions, scores)
        ):
            if pred == -1:
                anomaly_score = max(0.0, min(1.0, 0.5 - score))
                anomalies.append({
                    "vendor": vendor,
                    "anomaly_score": round(anomaly_score, 3),
                    "features": {
                        "avg_amount": self._feature_matrix[i][0],
                        "invoice_count": int(self._feature_matrix[i][1]),
                        "std_amount": self._feature_matrix[i][2],
                        "max_amount": self._feature_matrix[i][3],
                        "min_amount": self._feature_matrix[i][4],
                    },
                })

        return sorted(anomalies, key=lambda x: x["anomaly_score"], reverse=True)
