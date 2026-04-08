"""
Fraud Detection Module — multi-signal fraud analysis for invoices.

Sub-modules:
  - duplicate_detector: Embedding-based duplicate detection
  - gst_validator: GSTIN format + checksum validation
  - amount_checker: Subtotal / tax / total consistency
  - vendor_anomaly: Isolation Forest anomaly detection
  - autoencoder: PyTorch autoencoder for amount anomalies
  - vendor_clustering: DBSCAN / KMeans vendor grouping
  - fraud_scorer: Weighted scoring orchestrator
"""

from backend.fraud_detection.duplicate_detector import DuplicateDetector
from backend.fraud_detection.gst_validator import GSTValidator
from backend.fraud_detection.amount_checker import AmountChecker
from backend.fraud_detection.vendor_anomaly import VendorAnomalyDetector
from backend.fraud_detection.autoencoder import AutoencoderAnomalyDetector
from backend.fraud_detection.vendor_clustering import VendorClusterAnalyzer
from backend.fraud_detection.fraud_scorer import FraudScorer

__all__ = [
    "DuplicateDetector",
    "GSTValidator",
    "AmountChecker",
    "VendorAnomalyDetector",
    "AutoencoderAnomalyDetector",
    "VendorClusterAnalyzer",
    "FraudScorer",
]
