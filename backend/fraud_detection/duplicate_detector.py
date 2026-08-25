"""
Duplicate Invoice Detector — uses sentence embeddings and cosine
similarity to find near-duplicate invoices in the database.

Two invoices are flagged as duplicates when their combined field
fingerprint (invoice number + vendor + amount + date) produces
a similarity score above the configured threshold.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
import config


class DuplicateDetector:
    """
    Detects duplicate or near-duplicate invoices using
    text embeddings and cosine similarity.
    """

    def __init__(self, model=None):
        """
        Args:
            model: A SentenceTransformer model instance.
                   If None, one is created lazily.
        """
        self._model = model
        self._existing_fingerprints: List[Dict] = []
        self._existing_embeddings: Optional[np.ndarray] = None

    def _get_model(self):
        """Lazy-load sentence transformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
                logger.info(f"Loaded embedding model: {config.EMBEDDING_MODEL_NAME}")
            except Exception as e:
                logger.error(f"Failed to load embedding model: {e}")
                raise
        return self._model

    @staticmethod
    def _build_fingerprint(invoice_data: Dict[str, Any]) -> str:
        """
        Build a text fingerprint from key invoice fields.
        This text is embedded for comparison.
        """
        parts = [
            f"Invoice: {invoice_data.get('invoice_number', 'N/A')}",
            f"Vendor: {invoice_data.get('vendor_name', 'N/A')}",
            f"Amount: {invoice_data.get('total_amount', 'N/A')}",
            f"Date: {invoice_data.get('invoice_date', 'N/A')}",
            f"GST: {invoice_data.get('gst_number', 'N/A')}",
        ]
        return " | ".join(parts)

    def load_existing_invoices(self, invoices: List[Dict[str, Any]]):
        """
        Precompute embeddings for all existing invoices.
        Call this once before running duplicate checks.
        
        Args:
            invoices: List of invoice dictionaries from the database.
        """
        if not invoices:
            self._existing_fingerprints = []
            self._existing_embeddings = None
            return

        fingerprints = []
        for inv in invoices:
            fp = self._build_fingerprint(inv)
            fingerprints.append({"id": inv.get("id"), "fingerprint": fp})
        self._existing_fingerprints = fingerprints
        try:
            model = self._get_model()
            texts = [fp["fingerprint"] for fp in fingerprints]
            embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self._existing_embeddings = np.array(embeddings)
        except Exception as e:
            logger.warning(f"Embedding model unavailable for duplicate detection, using lexical fallback: {e}")
            self._existing_embeddings = None
        logger.info(f"Loaded {len(invoices)} existing invoice embeddings.")

    @staticmethod
    def _jaccard_similarity(a: str, b: str) -> float:
        a_tokens = {t for t in a.lower().split() if t}
        b_tokens = {t for t in b.lower().split() if t}
        if not a_tokens or not b_tokens:
            return 0.0
        inter = len(a_tokens & b_tokens)
        union = len(a_tokens | b_tokens)
        return inter / union if union else 0.0

    def check_duplicate(
        self,
        invoice_data: Dict[str, Any],
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Check if the given invoice is a duplicate of any existing invoice.
        
        Args:
            invoice_data: Extracted invoice data.
            threshold: Similarity threshold (0–1). Defaults to config value.
            
        Returns:
            Dict with keys:
                - is_duplicate (bool)
                - duplicate_score (float): max similarity found
                - duplicate_of_id (int|None): ID of the most similar existing invoice
                - details (str): explanation
        """
        threshold = threshold or config.DUPLICATE_SIMILARITY_THRESHOLD

        # Exact match on invoice number
        exact_match = self._check_exact_match(invoice_data)
        if exact_match:
            return exact_match

        # Embedding-based similarity
        if self._existing_embeddings is None or len(self._existing_embeddings) == 0:
            return {
                "is_duplicate": False,
                "duplicate_score": 0.0,
                "duplicate_of_id": None,
                "details": "No existing invoices to compare against.",
            }

        new_fp = self._build_fingerprint(invoice_data)
        if self._existing_embeddings is not None:
            model = self._get_model()
            new_embedding = model.encode(
                [new_fp], normalize_embeddings=True, show_progress_bar=False
            )
            # Cosine similarity (embeddings are normalized → dot product = cosine)
            similarities = np.dot(self._existing_embeddings, new_embedding.T).flatten()
        else:
            similarities = np.array([
                self._jaccard_similarity(new_fp, fp["fingerprint"])
                for fp in self._existing_fingerprints
            ])

        max_idx = int(np.argmax(similarities))
        max_score = float(similarities[max_idx])

        is_dup = max_score >= threshold
        match_id = self._existing_fingerprints[max_idx]["id"] if is_dup else None

        result = {
            "is_duplicate": is_dup,
            "duplicate_score": round(max_score, 4),
            "duplicate_of_id": match_id,
            "details": (
                f"Matched invoice #{match_id} with similarity {max_score:.3f}"
                if is_dup
                else f"Highest similarity: {max_score:.3f} (below threshold {threshold})"
            ),
        }
        if is_dup:
            logger.warning("Duplicate detected: {}", result['details'])
        return result

    def _check_exact_match(self, invoice_data: Dict) -> Optional[Dict]:
        """Quick check for exact invoice number match."""
        inv_num = invoice_data.get("invoice_number")
        if not inv_num:
            return None
        inv_num_normalized = str(inv_num).strip().lower()
        for fp in self._existing_fingerprints:
            # Extract the invoice number from the fingerprint string
            # Format is "Invoice: XXX | Vendor: ..."
            fp_text = fp["fingerprint"]
            fp_inv = ""
            if fp_text.startswith("Invoice: "):
                fp_inv = fp_text.split(" | ")[0].replace("Invoice: ", "").strip().lower()
            if fp_inv and fp_inv == inv_num_normalized:
                return {
                    "is_duplicate": True,
                    "duplicate_score": 1.0,
                    "duplicate_of_id": fp["id"],
                    "details": f"Exact invoice number match: {inv_num}",
                }
        return None

    # ============================
    # Recurring Invoice Detection
    # ============================

    @staticmethod
    def detect_recurring(
        vendor_name: str,
        amount: float,
        existing_invoices: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Detect if this looks like a subscription / recurring charge.

        Checks for invoices from the same vendor with similar amounts
        and regular time intervals (monthly or quarterly).

        Args:
            vendor_name: Vendor name to check.
            amount: Invoice total amount.
            existing_invoices: List of existing invoice dicts.

        Returns:
            Dict with is_recurring, frequency, and occurrences.
        """
        from datetime import datetime

        if not vendor_name or not amount or not existing_invoices:
            return {"is_recurring": False}

        # Find invoices from same vendor with similar amounts (±2%)
        similar = []
        for inv in existing_invoices:
            if not inv.get("vendor_name") or not inv.get("total_amount"):
                continue
            if inv["vendor_name"].lower().strip() != vendor_name.lower().strip():
                continue
            if abs(inv["total_amount"] - amount) <= amount * 0.02:
                date_str = inv.get("invoice_date")
                if date_str:
                    try:
                        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
                        similar.append({"date": dt, "amount": inv["total_amount"]})
                    except (ValueError, TypeError):
                        continue

        if len(similar) < 2:
            return {"is_recurring": False}

        # Sort by date and compute gaps
        similar.sort(key=lambda x: x["date"])
        gaps = []
        for i in range(1, len(similar)):
            delta = (similar[i]["date"] - similar[i - 1]["date"]).days
            gaps.append(delta)

        if not gaps:
            return {"is_recurring": False}

        avg_gap = sum(gaps) / len(gaps)

        if 25 <= avg_gap <= 35:
            return {
                "is_recurring": True,
                "frequency": "monthly",
                "occurrences": len(similar),
                "avg_gap_days": round(avg_gap, 1),
            }
        elif 85 <= avg_gap <= 95:
            return {
                "is_recurring": True,
                "frequency": "quarterly",
                "occurrences": len(similar),
                "avg_gap_days": round(avg_gap, 1),
            }
        elif 360 <= avg_gap <= 370:
            return {
                "is_recurring": True,
                "frequency": "annual",
                "occurrences": len(similar),
                "avg_gap_days": round(avg_gap, 1),
            }

        return {"is_recurring": False}

