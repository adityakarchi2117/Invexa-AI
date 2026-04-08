"""
Vendor Clustering — groups vendors by billing behaviour using
DBSCAN and KMeans, then identifies outlier clusters as potential
fraud signals.

Features per vendor:
  - Average invoice amount
  - Invoice frequency
  - Amount variance (std dev)
  - Max single invoice
  - Spending trend coefficient
"""

import numpy as np
from typing import List, Dict, Any, Optional
from collections import defaultdict
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from loguru import logger


class VendorClusterAnalyzer:
    """
    Clusters vendors by billing patterns and identifies
    outliers using DBSCAN + KMeans consensus.
    """

    def __init__(self, dbscan_eps: float = 1.2, dbscan_min_samples: int = 2):
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.scaler = StandardScaler()
        self._vendor_names: List[str] = []
        self._feature_matrix: Optional[np.ndarray] = None
        self._dbscan_labels: Optional[np.ndarray] = None
        self._kmeans_labels: Optional[np.ndarray] = None
        self._is_fitted: bool = False

    def _build_vendor_features(
        self, invoices: List[Dict[str, Any]]
    ) -> Dict[str, np.ndarray]:
        """
        Aggregate invoice data into per-vendor feature vectors.

        Features:
            [avg_amount, count, std_amount, max_amount, min_amount,
             total_amount, avg_tax_rate]
        """
        vendor_data = defaultdict(lambda: {"amounts": [], "taxes": [], "subtotals": []})

        for inv in invoices:
            vendor = inv.get("vendor_name")
            amount = inv.get("total_amount")
            if vendor and amount is not None and amount > 0:
                vendor_data[vendor]["amounts"].append(amount)
                tax = inv.get("tax_amount") or 0
                subtotal = inv.get("subtotal") or 0
                vendor_data[vendor]["taxes"].append(tax)
                vendor_data[vendor]["subtotals"].append(subtotal)

        features = {}
        for vendor, data in vendor_data.items():
            arr = np.array(data["amounts"])
            subtotals = np.array(data["subtotals"])
            taxes = np.array(data["taxes"])

            avg_tax_rate = 0.0
            if subtotals.sum() > 0:
                avg_tax_rate = (taxes.sum() / subtotals.sum()) * 100

            features[vendor] = np.array([
                np.mean(arr),
                len(arr),
                np.std(arr) if len(arr) > 1 else 0,
                np.max(arr),
                np.min(arr),
                np.sum(arr),
                min(avg_tax_rate, 100),
            ])

        return features

    def fit(self, invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Cluster vendors and identify anomalous groups.

        Returns:
            Dictionary with clustering results and summary.
        """
        vendor_features = self._build_vendor_features(invoices)

        if len(vendor_features) < 3:
            logger.warning("Too few vendors for clustering.")
            self._is_fitted = False
            return {"error": "Insufficient vendors", "count": len(vendor_features)}

        self._vendor_names = list(vendor_features.keys())
        self._feature_matrix = np.array(
            [vendor_features[v] for v in self._vendor_names]
        )

        # Scale features
        X_scaled = self.scaler.fit_transform(self._feature_matrix)

        # DBSCAN clustering (density based — outliers get label -1)
        dbscan = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.dbscan_min_samples,
        )
        self._dbscan_labels = dbscan.fit_predict(X_scaled)

        # KMeans clustering (for comparison / consensus)
        n_clusters = min(max(2, len(self._vendor_names) // 3), 5)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self._kmeans_labels = kmeans.fit_predict(X_scaled)

        self._is_fitted = True

        # Count outliers
        n_outliers = int(np.sum(self._dbscan_labels == -1))
        n_clusters_found = len(set(self._dbscan_labels) - {-1})

        logger.info(
            f"Vendor clustering complete — {len(self._vendor_names)} vendors, "
            f"{n_clusters_found} clusters, {n_outliers} outliers"
        )

        return {
            "total_vendors": len(self._vendor_names),
            "dbscan_clusters": n_clusters_found,
            "dbscan_outliers": n_outliers,
            "kmeans_clusters": n_clusters,
        }

    def get_vendor_cluster(self, vendor_name: str) -> Dict[str, Any]:
        """Get cluster assignment for a specific vendor."""
        if not self._is_fitted or vendor_name not in self._vendor_names:
            return {
                "vendor": vendor_name,
                "dbscan_cluster": -1,
                "kmeans_cluster": -1,
                "is_outlier": False,
                "details": "Vendor not found in clustering data.",
            }

        idx = self._vendor_names.index(vendor_name)
        dbscan_label = int(self._dbscan_labels[idx])
        kmeans_label = int(self._kmeans_labels[idx])
        is_outlier = dbscan_label == -1

        return {
            "vendor": vendor_name,
            "dbscan_cluster": dbscan_label,
            "kmeans_cluster": kmeans_label,
            "is_outlier": is_outlier,
            "features": {
                "avg_amount": float(self._feature_matrix[idx][0]),
                "invoice_count": int(self._feature_matrix[idx][1]),
                "std_amount": float(self._feature_matrix[idx][2]),
                "max_amount": float(self._feature_matrix[idx][3]),
                "min_amount": float(self._feature_matrix[idx][4]),
                "total_amount": float(self._feature_matrix[idx][5]),
                "avg_tax_rate": float(self._feature_matrix[idx][6]),
            },
            "details": (
                f"Vendor '{vendor_name}' is an OUTLIER (DBSCAN cluster: noise)"
                if is_outlier
                else f"Vendor '{vendor_name}' in DBSCAN cluster {dbscan_label}, KMeans cluster {kmeans_label}"
            ),
        }

    def get_all_clusters(self) -> List[Dict[str, Any]]:
        """Get cluster assignments for all vendors."""
        if not self._is_fitted:
            return []
        return [self.get_vendor_cluster(v) for v in self._vendor_names]

    def get_outlier_vendors(self) -> List[Dict[str, Any]]:
        """Get all vendors flagged as outliers by DBSCAN."""
        if not self._is_fitted:
            return []
        return [
            self.get_vendor_cluster(v)
            for v, label in zip(self._vendor_names, self._dbscan_labels)
            if label == -1
        ]

    def get_cluster_summary(self) -> List[Dict[str, Any]]:
        """Get summary statistics for each cluster."""
        if not self._is_fitted:
            return []

        clusters = {}
        for i, (vendor, label) in enumerate(
            zip(self._vendor_names, self._dbscan_labels)
        ):
            key = int(label)
            if key not in clusters:
                clusters[key] = {"vendors": [], "features": []}
            clusters[key]["vendors"].append(vendor)
            clusters[key]["features"].append(self._feature_matrix[i])

        summary = []
        for cluster_id, data in sorted(clusters.items()):
            features = np.array(data["features"])
            summary.append({
                "cluster_id": cluster_id,
                "cluster_name": "Outliers" if cluster_id == -1 else f"Cluster {cluster_id}",
                "vendor_count": len(data["vendors"]),
                "vendors": data["vendors"],
                "avg_amount": float(np.mean(features[:, 0])),
                "total_spending": float(np.sum(features[:, 5])),
                "avg_invoice_count": float(np.mean(features[:, 1])),
            })

        return summary
