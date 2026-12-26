"""
Autoencoder Anomaly Detector — uses a PyTorch autoencoder to detect
anomalous invoice amounts by learning the normal distribution of
financial features and flagging high-reconstruction-error samples.

Features used:
  - Total amount (log-scaled)
  - Subtotal
  - Tax amount
  - Tax rate (effective)
  - Is round amount
"""

import os
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not installed — autoencoder anomaly detection disabled.")

import config


class InvoiceAutoencoder(nn.Module):
    """
    Symmetric autoencoder for invoice financial features.

    Architecture:
        Encoder: input_dim → 32 → 16 → 8 (latent)
        Decoder: 8 → 16 → 32 → input_dim
    """

    def __init__(self, input_dim: int = 6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2),
            nn.Linear(16, 8),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(16, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class AutoencoderAnomalyDetector:
    """
    Detects anomalous invoices using reconstruction error from
    a trained autoencoder on financial features.

    Higher reconstruction error = more anomalous.
    """

    MODEL_FILENAME = "autoencoder_anomaly.pt"

    def __init__(
        self,
        threshold_percentile: float = 95.0,
        epochs: int = 100,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
    ):
        self.threshold_percentile = threshold_percentile
        self.epochs = epochs
        self.lr = learning_rate
        self.batch_size = batch_size
        self._model: Optional[InvoiceAutoencoder] = None
        self._threshold: float = 0.0
        self._is_fitted: bool = False
        self._feature_means: Optional[np.ndarray] = None
        self._feature_stds: Optional[np.ndarray] = None
        self._device = torch.device("cpu") if TORCH_AVAILABLE else None

    def _extract_features(self, invoice: Dict[str, Any]) -> np.ndarray:
        """
        Extract numerical features from a single invoice.

        Features:
            0: log(total_amount + 1)
            1: log(subtotal + 1)
            2: log(tax_amount + 1)
            3: effective_tax_rate
            4: is_round_amount (1 or 0)
            5: log(abs(total - subtotal - tax) + 1)  # consistency gap
        """
        total = invoice.get("total_amount") or 0
        subtotal = invoice.get("subtotal") or 0
        tax = invoice.get("tax_amount") or 0

        effective_rate = (tax / subtotal * 100) if subtotal > 0 else 0
        is_round = 1.0 if total > 0 and total % 1000 == 0 else 0.0
        consistency_gap = abs(total - subtotal - tax)

        return np.array([
            np.log1p(max(0, total)),
            np.log1p(max(0, subtotal)),
            np.log1p(max(0, tax)),
            min(effective_rate, 100),
            is_round,
            np.log1p(consistency_gap),
        ], dtype=np.float32)

    def _build_feature_matrix(
        self, invoices: List[Dict[str, Any]]
    ) -> np.ndarray:
        """Build feature matrix from a list of invoices."""
        features = []
        for inv in invoices:
            total = inv.get("total_amount")
            if total is not None and total > 0:
                features.append(self._extract_features(inv))
        return np.array(features, dtype=np.float32) if features else np.empty((0, 6))

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        """Z-score normalization using stored means/stds."""
        if self._feature_means is None:
            return X
        safe_stds = np.where(self._feature_stds > 1e-8, self._feature_stds, 1.0)
        return (X - self._feature_means) / safe_stds

    def fit(self, invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Train the autoencoder on historical invoice features.

        Args:
            invoices: List of invoice dictionaries.

        Returns:
            Training metrics dictionary.
        """
        if not TORCH_AVAILABLE:
            logger.warning("PyTorch not available — cannot train autoencoder.")
            return {"error": "PyTorch not installed"}

        X = self._build_feature_matrix(invoices)
        if len(X) < 10:
            logger.warning(f"Only {len(X)} valid invoices — too few for autoencoder.")
            return {"error": "Insufficient data", "count": len(X)}

        # Compute normalization parameters
        self._feature_means = X.mean(axis=0)
        self._feature_stds = X.std(axis=0)
        X_norm = self._normalize(X)

        # Build model
        input_dim = X_norm.shape[1]
        self._model = InvoiceAutoencoder(input_dim).to(self._device)

        # DataLoader
        tensor_x = torch.FloatTensor(X_norm).to(self._device)
        dataset = TensorDataset(tensor_x, tensor_x)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Training
        optimizer = optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self._model.train()
        losses = []

        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_x, batch_target in loader:
                optimizer.zero_grad()
                output = self._model(batch_x)
                loss = criterion(output, batch_target)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            epoch_loss /= len(loader)
            losses.append(epoch_loss)

            if (epoch + 1) % 25 == 0:
                logger.debug(f"Autoencoder epoch {epoch+1}/{self.epochs} — loss: {epoch_loss:.6f}")

        # Compute reconstruction errors for threshold
        self._model.eval()
        with torch.no_grad():
            reconstructed = self._model(tensor_x)
            errors = torch.mean((tensor_x - reconstructed) ** 2, dim=1).numpy()

        self._threshold = float(np.percentile(errors, self.threshold_percentile))
        self._is_fitted = True

        logger.info(
            f"Autoencoder trained — {len(X)} samples, "
            f"threshold: {self._threshold:.6f}, "
            f"final loss: {losses[-1]:.6f}"
        )

        return {
            "samples": len(X),
            "final_loss": round(losses[-1], 6),
            "threshold": round(self._threshold, 6),
            "epochs": self.epochs,
        }

    def check_invoice(self, invoice_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check if an invoice is anomalous based on reconstruction error.

        Returns:
            Dict with is_anomaly, anomaly_score, reconstruction_error, details.
        """
        if not TORCH_AVAILABLE or not self._is_fitted or self._model is None:
            return {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "reconstruction_error": 0.0,
                "details": "Autoencoder not trained — skipping.",
            }

        total = invoice_data.get("total_amount")
        try:
            total = float(total) if total is not None else None
        except (ValueError, TypeError):
            total = None
        if total is None or total <= 0:
            return {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "reconstruction_error": 0.0,
                "details": "Insufficient data for autoencoder check.",
            }

        features = self._extract_features(invoice_data)
        features_norm = self._normalize(features.reshape(1, -1))

        self._model.eval()
        try:
            with torch.inference_mode():
                tensor_x = torch.from_numpy(features_norm).to(self._device)
                reconstructed = self._model(tensor_x)
                error = float(torch.mean((tensor_x - reconstructed) ** 2).item())
        except Exception as e:
            logger.debug(f"Autoencoder forward pass failed: {e}")
            return {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "reconstruction_error": 0.0,
                "details": f"Autoencoder inference error: {e}",
            }

        is_anomaly = error > self._threshold
        # Normalize score to 0-1 range
        anomaly_score = min(1.0, error / (self._threshold * 2)) if self._threshold > 0 else 0.0

        details = (
            f"Reconstruction error: {error:.6f} "
            f"(threshold: {self._threshold:.6f}) — "
            f"{'ANOMALOUS' if is_anomaly else 'Normal'}"
        )

        if is_anomaly:
            logger.warning(f"Autoencoder anomaly detected: {details}")

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": round(anomaly_score, 4),
            "reconstruction_error": round(error, 6),
            "details": details,
        }

    def save(self, path: Optional[str] = None):
        """Save model weights and normalization parameters."""
        if not TORCH_AVAILABLE or not self._is_fitted or self._model is None:
            return
        path = path or str(config.MODELS_DIR / self.MODEL_FILENAME)
        state = {
            "model_state_dict": self._model.state_dict(),
            "threshold": self._threshold,
            "feature_means": self._feature_means,
            "feature_stds": self._feature_stds,
        }
        torch.save(state, path)
        logger.info(f"Autoencoder saved to {path}")

    def load(self, path: Optional[str] = None) -> bool:
        """Load model weights and normalization parameters."""
        if not TORCH_AVAILABLE:
            return False
        path = path or str(config.MODELS_DIR / self.MODEL_FILENAME)
        if not os.path.exists(path):
            return False
        try:
            state = torch.load(path, map_location=self._device, weights_only=False)
            self._model = InvoiceAutoencoder(6).to(self._device)
            self._model.load_state_dict(state["model_state_dict"])
            self._threshold = state["threshold"]
            self._feature_means = state["feature_means"]
            self._feature_stds = state["feature_stds"]
            self._is_fitted = True
            logger.info(f"Autoencoder loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load autoencoder: {e}")
            return False
