"""
Training Script — trains all ML models on the sample dataset:
  1. Expense classifier (GradientBoosting + TF-IDF)
  2. Vendor anomaly detector (Isolation Forest)
  3. Autoencoder anomaly detector (PyTorch)
  4. Vendor clustering (DBSCAN + KMeans)

Run this after generating sample data:
    python scripts/train_models.py
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
import csv
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from backend.classification.classifier import ExpenseClassifier
from backend.fraud_detection.vendor_anomaly import VendorAnomalyDetector
from backend.fraud_detection.autoencoder import AutoencoderAnomalyDetector
from backend.fraud_detection.vendor_clustering import VendorClusterAnalyzer
from loguru import logger


def load_sample_metadata() -> list:
    """Load invoice metadata from the generated CSV."""
    meta_path = config.SAMPLE_DIR / "metadata.csv"
    if not meta_path.exists():
        logger.error(
            f"Metadata file not found: {meta_path}\n"
            "Run 'python scripts/generate_sample_data.py' first."
        )
        return []

    invoices = []
    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            invoices.append({
                "vendor_name": row["vendor_name"],
                "invoice_number": row["invoice_number"],
                "invoice_date": row["date"],
                "expense_category": row["category"],
                "gst_number": row["gst_number"],
                "total_amount": float(row["total"]),
                "subtotal": float(row["subtotal"]),
                "tax_amount": float(row["tax_amount"]),
                "raw_text": f"{row['vendor_name']} invoice {row['invoice_number']} total {row['total']}",
                "is_fraud": row["is_fraud"] == "True",
            })
    return invoices


def train_expense_classifier(invoices: list):
    """Train and save the expense classifier."""
    print("\n" + "=" * 50)
    print("📊 Training Expense Classifier")
    print("=" * 50)

    classifier = ExpenseClassifier()
    metrics = classifier.train(invoices)

    if "error" in metrics:
        print(f"❌ Training failed: {metrics['error']}")
        return

    print(f"  Accuracy:        {metrics['accuracy']:.4f}")
    if metrics.get('cv_mean') is not None:
        print(f"  CV Mean:         {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    else:
        print(f"  CV Mean:         N/A (sparse class counts)")
    print(f"  Samples:         {metrics['n_samples']}")
    print(f"  Categories:      {metrics['n_classes']}")
    print(f"  Classes:         {', '.join(metrics['classes'])}")

    report = metrics.get("classification_report", {})
    print("\n  Per-Class Performance:")
    for cls_name in metrics["classes"]:
        cls_metrics = report.get(cls_name, {})
        if cls_metrics:
            print(
                f"    {cls_name:30s} — "
                f"P: {cls_metrics.get('precision', 0):.2f}  "
                f"R: {cls_metrics.get('recall', 0):.2f}  "
                f"F1: {cls_metrics.get('f1-score', 0):.2f}"
            )

    classifier.save()
    print(f"\n  ✅ Model saved to {config.CLASSIFIER_MODEL_PATH}")


def train_vendor_anomaly_detector(invoices: list):
    """Train and evaluate the vendor anomaly detector."""
    print("\n" + "=" * 50)
    print("🔍 Training Vendor Anomaly Detector")
    print("=" * 50)

    detector = VendorAnomalyDetector()
    detector.fit(invoices)

    anomalies = detector.get_all_anomalies()

    print(f"  Vendors analyzed: {len(set(inv['vendor_name'] for inv in invoices))}")
    print(f"  Anomalies found:  {len(anomalies)}")

    if anomalies:
        print("\n  Flagged Vendors:")
        for a in anomalies:
            print(
                f"    🚩 {a['vendor']:35s} — "
                f"Score: {a['anomaly_score']:.3f} | "
                f"Avg: ₹{a['features']['avg_amount']:,.0f} | "
                f"Count: {a['features']['invoice_count']}"
            )

    print("\n  ✅ Vendor anomaly model ready (in-memory)")


def train_autoencoder(invoices: list):
    """Train and save the autoencoder anomaly detector."""
    print("\n" + "=" * 50)
    print("🧠 Training Autoencoder Anomaly Detector")
    print("=" * 50)

    detector = AutoencoderAnomalyDetector(
        epochs=100,
        threshold_percentile=95.0,
    )
    metrics = detector.fit(invoices)

    if "error" in metrics:
        print(f"❌ Training failed: {metrics['error']}")
        return

    print(f"  Samples:          {metrics['samples']}")
    print(f"  Epochs:           {metrics['epochs']}")
    print(f"  Final Loss:       {metrics['final_loss']:.6f}")
    print(f"  Anomaly Threshold: {metrics['threshold']:.6f}")

    # Test on fraud invoices
    fraud_invoices = [inv for inv in invoices if inv.get("is_fraud")]
    normal_invoices = [inv for inv in invoices if not inv.get("is_fraud")]

    fraud_detected = sum(
        1 for inv in fraud_invoices
        if detector.check_invoice(inv)["is_anomaly"]
    )
    normal_flagged = sum(
        1 for inv in normal_invoices[:20]
        if detector.check_invoice(inv)["is_anomaly"]
    )

    print(f"\n  Fraud invoices detected: {fraud_detected}/{len(fraud_invoices)}")
    print(f"  Normal flagged (FP):     {normal_flagged}/20")

    detector.save()
    print(f"\n  ✅ Autoencoder saved to {config.MODELS_DIR / detector.MODEL_FILENAME}")


def run_vendor_clustering(invoices: list):
    """Run vendor clustering analysis."""
    print("\n" + "=" * 50)
    print("🏷️ Running Vendor Clustering (DBSCAN + KMeans)")
    print("=" * 50)

    analyzer = VendorClusterAnalyzer()
    result = analyzer.fit(invoices)

    if "error" in result:
        print(f"❌ Clustering failed: {result['error']}")
        return

    print(f"  Total Vendors:     {result['total_vendors']}")
    print(f"  DBSCAN Clusters:   {result['dbscan_clusters']}")
    print(f"  DBSCAN Outliers:   {result['dbscan_outliers']}")
    print(f"  KMeans Clusters:   {result['kmeans_clusters']}")

    # Show clusters
    summary = analyzer.get_cluster_summary()
    print("\n  Cluster Summary:")
    for cluster in summary:
        print(
            f"    {cluster['cluster_name']:15s} — "
            f"{cluster['vendor_count']} vendors | "
            f"Avg: ₹{cluster['avg_amount']:,.0f} | "
            f"Total: ₹{cluster['total_spending']:,.0f}"
        )
        for v in cluster["vendors"][:3]:
            print(f"      • {v}")
        if len(cluster["vendors"]) > 3:
            print(f"      ... and {len(cluster['vendors']) - 3} more")

    outliers = analyzer.get_outlier_vendors()
    if outliers:
        print(f"\n  🚩 Outlier Vendors ({len(outliers)}):")
        for o in outliers:
            print(f"    • {o['vendor']} — Avg: ₹{o['features']['avg_amount']:,.0f}")

    print("\n  ✅ Vendor clustering complete")


def main():
    print("🧠 Invoice Processing System — Model Training v2.0")
    print("=" * 50)

    # Load data
    invoices = load_sample_metadata()
    if not invoices:
        print("❌ No training data available. Generate sample data first.")
        return

    print(f"  Loaded {len(invoices)} invoice records")
    print(f"  Fraud invoices: {sum(1 for i in invoices if i.get('is_fraud'))}")

    # Train all models
    train_expense_classifier(invoices)
    train_vendor_anomaly_detector(invoices)
    train_autoencoder(invoices)
    run_vendor_clustering(invoices)

    print("\n" + "=" * 50)
    print("✅ All models trained successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
