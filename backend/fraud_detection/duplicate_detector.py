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
        self._existing_records: List[Dict[str, Any]] = []
        self._indexed_records: List[Dict[str, Any]] = []
        self._exact_inv_map: Dict[str, Any] = {}
        self._existing_embeddings: Optional[np.ndarray] = None
        self._emb_cache: Dict[str, np.ndarray] = {}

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

    def load_existing_invoices(
        self,
        invoices: List[Dict[str, Any]],
        compute_embeddings: bool = False,
    ):
        """
        Index existing invoices for exact + structured near-duplicate checks.

        Because `check_duplicate()` uses O(1) exact-number lookup and pre-parsed
        structured similarity whenever `_existing_records` are loaded, neural
        embeddings are NOT re-encoded on every call unless `compute_embeddings=True`.
        When requested, embeddings are cached per fingerprint string so only new
        invoices trigger SentenceTransformer inference.
        """
        if not invoices:
            self._existing_fingerprints = []
            self._existing_records = []
            self._indexed_records = []
            self._exact_inv_map = {}
            self._existing_embeddings = None
            return

        fingerprints = []
        indexed = []
        exact_map: Dict[str, Any] = {}
        for inv in invoices:
            fp = self._build_fingerprint(inv)
            inv_id = inv.get("id")
            fingerprints.append({"id": inv_id, "fingerprint": fp})
            raw_no = inv.get("invoice_number")
            if raw_no:
                norm_key = str(raw_no).strip().lower()
                if norm_key and norm_key not in exact_map:
                    exact_map[norm_key] = (inv_id, raw_no)
            amt_raw = inv.get("total_amount")
            try:
                amt_f = float(amt_raw) if amt_raw is not None else None
            except (ValueError, TypeError):
                amt_f = None
            indexed.append({
                "id": inv_id,
                "vendor": str(inv.get("vendor_name") or "").strip().lower(),
                "gst": str(inv.get("gst_number") or "").strip().upper(),
                "inv_norm": self._norm_inv_num(raw_no),
                "amount": amt_f,
                "date": self._parse_iso_date(inv.get("invoice_date")),
            })

        self._existing_fingerprints = fingerprints
        self._existing_records = list(invoices)
        self._indexed_records = indexed
        self._exact_inv_map = exact_map

        if not compute_embeddings:
            self._existing_embeddings = None
            return

        try:
            texts = [fp["fingerprint"] for fp in fingerprints]
            missing = [t for t in dict.fromkeys(texts) if t not in self._emb_cache]
            if missing:
                model = self._get_model()
                encoded = model.encode(missing, normalize_embeddings=True, show_progress_bar=False)
                for t, vec in zip(missing, encoded):
                    self._emb_cache[t] = np.asarray(vec, dtype=np.float32)
            self._existing_embeddings = np.vstack([self._emb_cache[t] for t in texts])
        except Exception as e:
            logger.warning(f"Embedding model unavailable for duplicate detection, using structured/lexical fallback: {e}")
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

        # Exact match on invoice number (keep index synced if caller mutated _existing_records)
        if len(self._indexed_records) != len(self._existing_records):
            self.load_existing_invoices(self._existing_records, compute_embeddings=False)
        exact_match = self._check_exact_match(invoice_data)
        if exact_match:
            return exact_match

        # No prior history at all
        if not self._existing_fingerprints and (self._existing_embeddings is None or len(self._existing_embeddings) == 0):
            return {
                "is_duplicate": False,
                "duplicate_score": 0.0,
                "duplicate_of_id": None,
                "details": "No existing invoices to compare against.",
            }

        # Structured field-aware near-duplicate check (prevents distinct same-vendor
        # invoices from triggering 0.99 embedding cosine false positives)
        if self._existing_records:
            near = self._check_structured_near_duplicate(invoice_data)
            if near is not None:
                return near
            # Structured records are loaded and NONE matched same vendor+amount+date/inv-no.
            # Return the max structured score (keeps embedding cosine from flooding FPs).
            return {
                "is_duplicate": False,
                "duplicate_score": self._max_structured_similarity(invoice_data),
                "duplicate_of_id": None,
                "details": "No exact or structured near-duplicate found.",
            }

        # Embedding-based fallback when only precomputed fingerprints/embeddings were provided
        new_fp = self._build_fingerprint(invoice_data)
        if self._existing_embeddings is not None and len(self._existing_embeddings) > 0:
            model = self._get_model()
            new_embedding = model.encode(
                [new_fp], normalize_embeddings=True, show_progress_bar=False
            )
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

    @staticmethod
    def _norm_inv_num(val: Any) -> str:
        import re
        return re.sub(r"[^a-z0-9]", "", str(val or "").lower())

    @staticmethod
    def _parse_iso_date(val: Any):
        from datetime import datetime
        if not val:
            return None
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
            try:
                return datetime.strptime(str(val)[:10], fmt).date()
            except ValueError:
                continue
        return None

    def _pair_structured_similarity(self, a: Dict[str, Any], b: Dict[str, Any]) -> Tuple[float, str]:
        from difflib import SequenceMatcher
        vendor_a = str(a.get("vendor_name") or "").strip().lower()
        vendor_b = str(b.get("vendor_name") or "").strip().lower()
        gst_a = str(a.get("gst_number") or "").strip().upper()
        gst_b = str(b.get("gst_number") or "").strip().upper()

        same_vendor = bool((vendor_a and vendor_a == vendor_b) or (gst_a and gst_a == gst_b))
        if not same_vendor:
            return 0.0, ""

        amt_a = a.get("total_amount")
        amt_b = b.get("total_amount")
        try:
            amt_a_f = float(amt_a) if amt_a is not None else None
            amt_b_f = float(amt_b) if amt_b is not None else None
        except (ValueError, TypeError):
            amt_a_f = amt_b_f = None

        same_amount = (
            amt_a_f is not None and amt_b_f is not None
            and amt_b_f > 0
            and abs(amt_a_f - amt_b_f) <= max(1.0, amt_b_f * 0.01)
        )

        inv_a = self._norm_inv_num(a.get("invoice_number"))
        inv_b = self._norm_inv_num(b.get("invoice_number"))
        inv_ratio = SequenceMatcher(None, inv_a, inv_b).ratio() if (inv_a and inv_b) else 0.0

        d_a = self._parse_iso_date(a.get("invoice_date"))
        d_b = self._parse_iso_date(b.get("invoice_date"))
        days_apart = abs((d_a - d_b).days) if (d_a and d_b) else None

        # Near-duplicate: same vendor/GST + matching amount (<=1%) + (close date <=10d OR very similar inv # >=0.85)
        if same_amount and (inv_ratio >= 0.85 or (days_apart is not None and days_apart <= 10)):
            score = 0.94 + (0.04 * inv_ratio)
            reason = (
                f"same vendor/GST, matching amount ({amt_a_f:.2f}), "
                f"inv_sim={inv_ratio:.2f}, days_apart={days_apart}"
            )
            return min(0.99, round(score, 4)), reason

        # Moderate score only (below dup threshold) so distinct same-vendor bills stay non-duplicate
        base = 0.25
        if same_amount:
            base += 0.35
        if days_apart is not None and days_apart <= 7:
            base += 0.15
        return round(min(0.80, base), 4), ""

    def _check_structured_near_duplicate(self, invoice_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self._indexed_records:
            return None
        from difflib import SequenceMatcher
        q_id = invoice_data.get("id")
        q_vendor = str(invoice_data.get("vendor_name") or "").strip().lower()
        q_gst = str(invoice_data.get("gst_number") or "").strip().upper()
        q_inv = self._norm_inv_num(invoice_data.get("invoice_number"))
        try:
            q_amt = float(invoice_data["total_amount"]) if invoice_data.get("total_amount") is not None else None
        except (ValueError, TypeError):
            q_amt = None
        q_date = self._parse_iso_date(invoice_data.get("invoice_date"))

        best: Optional[Tuple[float, Any, str]] = None
        for ex in self._indexed_records:
            if ex["id"] is not None and ex["id"] == q_id:
                continue
            if not ((q_vendor and q_vendor == ex["vendor"]) or (q_gst and q_gst == ex["gst"])):
                continue
            ex_amt = ex["amount"]
            if q_amt is None or ex_amt is None or ex_amt <= 0:
                continue
            if abs(q_amt - ex_amt) > max(1.0, ex_amt * 0.01):
                continue
            inv_ratio = SequenceMatcher(None, q_inv, ex["inv_norm"]).ratio() if (q_inv and ex["inv_norm"]) else 0.0
            days_apart = abs((q_date - ex["date"]).days) if (q_date and ex["date"]) else None
            if inv_ratio >= 0.85 or (days_apart is not None and days_apart <= 10):
                sim = min(0.99, round(0.94 + (0.04 * inv_ratio), 4))
                reason = f"same vendor/GST, matching amount ({q_amt:.2f}), inv_sim={inv_ratio:.2f}, days_apart={days_apart}"
                if best is None or sim > best[0]:
                    best = (sim, ex["id"], reason)
        if best is not None:
            sim, match_id, reason = best
            result = {
                "is_duplicate": True,
                "duplicate_score": sim,
                "duplicate_of_id": match_id,
                "details": f"Near-duplicate of invoice #{match_id}: {reason}",
            }
            logger.warning("Duplicate detected: {}", result["details"])
            return result
        return None

    def _max_structured_similarity(self, invoice_data: Dict[str, Any]) -> float:
        if not self._indexed_records:
            return 0.0
        q_id = invoice_data.get("id")
        q_vendor = str(invoice_data.get("vendor_name") or "").strip().lower()
        q_gst = str(invoice_data.get("gst_number") or "").strip().upper()
        try:
            q_amt = float(invoice_data["total_amount"]) if invoice_data.get("total_amount") is not None else None
        except (ValueError, TypeError):
            q_amt = None
        q_date = self._parse_iso_date(invoice_data.get("invoice_date"))

        best = 0.0
        for ex in self._indexed_records:
            if ex["id"] is not None and ex["id"] == q_id:
                continue
            if not ((q_vendor and q_vendor == ex["vendor"]) or (q_gst and q_gst == ex["gst"])):
                continue
            base = 0.25
            if q_amt is not None and ex["amount"] is not None and ex["amount"] > 0 and abs(q_amt - ex["amount"]) <= max(1.0, ex["amount"] * 0.01):
                base += 0.35
            if q_date and ex["date"] and abs((q_date - ex["date"]).days) <= 7:
                base += 0.15
            if base > best:
                best = base
        return round(min(0.80, best), 4)

    def _check_exact_match(self, invoice_data: Dict) -> Optional[Dict]:
        """O(1) exact invoice number match when indexed, falling back to fingerprint scan."""
        inv_num = invoice_data.get("invoice_number")
        if not inv_num:
            return None
        inv_num_normalized = str(inv_num).strip().lower()
        if self._exact_inv_map:
            hit = self._exact_inv_map.get(inv_num_normalized)
            if hit is not None:
                match_id, _ = hit
                return {
                    "is_duplicate": True,
                    "duplicate_score": 1.0,
                    "duplicate_of_id": match_id,
                    "details": f"Exact invoice number match: {inv_num}",
                }
            return None
        for fp in self._existing_fingerprints:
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

