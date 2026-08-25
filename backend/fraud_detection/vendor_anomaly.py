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

    def __init__(self, contamination: float = None):
        self.contamination = contamination or config.ANOMALY_CONTAMINATION
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=100,
            random_state=42,
        )
        self.scaler = StandardScaler()
        self._is_fitted = False
        self._vendor_features: Dict[str, np.ndarray] = {}
        self._feature_matrix: Optional[np.ndarray] = None
        self._vendor_names: List[str] = []

    def _build_vendor_features(
        self, invoices: List[Dict[str, Any]]
    ) -> Dict[str, np.ndarray]:
        """
        Aggregate invoice data into per-vendor feature vectors.
        
        Features per vendor:
            [avg_amount, invoice_count, std_amount, max_amount, min_amount]
        """
        vendor_amounts = defaultdict(list)
        for inv in invoices:
            vendor = inv.get("vendor_name")
            amount = inv.get("total_amount")
            if vendor and amount is not None:
                vendor_amounts[vendor].append(amount)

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

        if len(self._vendor_features) < 5:
            logger.warning(
                f"Only {len(self._vendor_features)} vendors — "
                "Isolation Forest needs more data for reliable results."
            )
            # Still fit, but results may not be meaningful
            if len(self._vendor_features) < 2:
                logger.warning("Too few vendors to fit model.")
                self._is_fitted = False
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
        self._is_fitted = True
        logger.info(
            f"Vendor anomaly model trained on {len(self._vendor_names)} vendors."
        )

    def check_vendor(self, invoice_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check if the vendor in the given invoice is anomalous.
        
        Args:
            invoice_data: Extracted invoice data.
            
        Returns:
            Dict with:
                - is_anomaly (bool)
                - anomaly_score (float, 0–1)
                - details (str)
        """
        vendor = invoice_data.get("vendor_name")
        amount = invoice_data.get("total_amount")

        if not vendor or amount is None:
            return {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "details": "Insufficient data for vendor anomaly check.",
            }

        if not self._is_fitted:
            return {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "details": "Model not trained — skipping vendor anomaly check.",
            }

        # If vendor exists, use their historical features; otherwise use just this invoice
        if vendor in self._vendor_features:
            features = self._vendor_features[vendor].copy()
        else:
            # New vendor — treat this single invoice as their profile
            features = np.array([amount, 1, 0, amount, amount])

        features_scaled = self.scaler.transform(features.reshape(1, -1))

        # Predict: -1 = anomaly, 1 = normal
        prediction = self.model.predict(features_scaled)[0]
        raw_score = self.model.decision_function(features_scaled)[0]

        # Convert decision function to 0–1 anomaly score
        # Decision function: negative = more anomalous
        anomaly_score = max(0.0, min(1.0, 0.5 - raw_score))

        is_anomaly = prediction == -1
        detail = (
            f"Vendor '{vendor}' flagged as anomalous (score: {anomaly_score:.3f})"
            if is_anomaly
            else f"Vendor '{vendor}' appears normal (score: {anomaly_score:.3f})"
        )

        if is_anomaly:
            logger.warning(detail)

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": round(anomaly_score, 3),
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
