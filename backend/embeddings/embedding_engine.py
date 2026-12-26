"""
Embedding Engine — converts invoice data into vector embeddings
and manages a FAISS index for fast similarity search.

Responsibilities:
  - Generate embeddings from invoice text using Sentence Transformers
  - Build and maintain a FAISS index
  - Search for similar invoices by query embedding
  - Persist and reload the index from disk
"""

import os
import json
import hashlib
import threading
from collections import OrderedDict
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from loguru import logger
import config


class EmbeddingEngine:
    """
    Manages invoice embeddings and FAISS-based similarity search.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        index_path: Optional[str] = None,
    ):
        self.model_name = model_name or config.EMBEDDING_MODEL_NAME
        self.index_path = index_path or config.FAISS_INDEX_PATH
        self._model = None
        self._index = None
        self._id_map: Dict[int, int] = {}  # FAISS internal idx → invoice ID
        self._invoice_texts: Dict[int, str] = {}  # invoice ID → text
        self._dimension: int = 384  # Default for all-MiniLM-L6-v2
        self._query_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._query_cache_max: int = int(os.getenv("QUERY_EMBED_CACHE_SIZE", "512"))
        self._cache_lock = threading.Lock()
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def _get_model(self):
        """Lazy-load the sentence transformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                # Update dimension from the model (avoid deprecation warning on newer ST)
                if hasattr(self._model, "get_embedding_dimension"):
                    model_dim = self._model.get_embedding_dimension()
                else:
                    model_dim = self._model.get_sentence_embedding_dimension()
                # Check for dimension mismatch with already-loaded FAISS index
                if self._index is not None and self._index.d != model_dim:
                    logger.warning(
                        f"Embedding dimension mismatch: model={model_dim}, "
                        f"index={self._index.d}. Resetting FAISS index."
                    )
                    self._index = None
                    self._id_map = {}
                    self._invoice_texts = {}
                self._dimension = model_dim
                logger.info(
                    f"Loaded embedding model: {self.model_name} "
                    f"(dim={self._dimension})"
                )
            except Exception as e:
                logger.warning(f"Failed to load embedding model, falling back to hash embeddings: {e}")
                self._model = False
        return self._model

    def _hash_embed(self, text: str) -> np.ndarray:
        """Deterministic lightweight fallback embedding when transformer model is unavailable."""
        vec = np.zeros(self._dimension, dtype=np.float32)
        tokens = [t for t in text.lower().split() if t]
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            idx = h % self._dimension
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return (vec / norm) if norm > 0 else vec

    def _get_index(self):
        """Lazy-initialize or load the FAISS index."""
        if self._index is None:
            try:
                import faiss
                # Try loading from disk first
                index_file = os.path.join(self.index_path, "index.faiss")
                meta_file = os.path.join(self.index_path, "metadata.json")
                
                if os.path.exists(index_file) and os.path.exists(meta_file):
                    self._index = faiss.read_index(index_file)
                    with open(meta_file, "r") as f:
                        meta = json.load(f)
                    self._id_map = {int(k): int(v) for k, v in meta.get("id_map", {}).items()}
                    self._invoice_texts = {int(k): v for k, v in meta.get("texts", {}).items()}
                    # Align expected dimension to loaded index
                    self._dimension = int(self._index.d)
                    logger.info(
                        f"Loaded FAISS index with {self._index.ntotal} vectors."
                    )
                else:
                    # Create new index
                    self._index = faiss.IndexFlatIP(self._dimension)  # Inner product for cosine sim
                    logger.info("Created new FAISS index.")
            except ImportError:
                logger.warning("FAISS not installed — using in-memory numpy fallback.")
                self._index = None
        return self._index

    @staticmethod
    def build_invoice_text(invoice_data: Dict[str, Any]) -> str:
        """
        Build a rich text representation of an invoice for embedding.
        Includes all available structured and raw text fields.
        """
        parts = [
            f"Invoice Number: {invoice_data.get('invoice_number', 'N/A')}",
            f"Vendor: {invoice_data.get('vendor_name', 'N/A')}",
            f"Date: {invoice_data.get('invoice_date', 'N/A')}",
            f"Total Amount: {invoice_data.get('total_amount', 'N/A')}",
            f"GST: {invoice_data.get('gst_number', 'N/A')}",
            f"Category: {invoice_data.get('expense_category', 'N/A')}",
        ]
        
        # Include tax breakdown if available
        tax_parts = []
        for field in ["subtotal", "cgst", "sgst", "igst", "tax_amount"]:
            val = invoice_data.get(field)
            if val is not None:
                tax_parts.append(f"{field}: {val}")
        if tax_parts:
            parts.append("Tax Breakdown: " + ", ".join(tax_parts))
        
        # Include raw text snippet
        raw = invoice_data.get("raw_text", "")
        if raw:
            parts.append(f"Content: {raw[:300]}")

        return " | ".join(parts)

    def embed_text(self, text: str) -> np.ndarray:
        """Generate (and LRU-cache) normalized embedding for a single text string."""
        with self._cache_lock:
            cached = self._query_cache.get(text)
            if cached is not None:
                self._query_cache.move_to_end(text)
                self.cache_hits += 1
                return cached
            self.cache_misses += 1

        model = self._get_model()
        if model is False:
            vec = self._hash_embed(text)
        else:
            try:
                import torch
                with torch.inference_mode():
                    embedding = model.encode([text], normalize_embeddings=True, show_progress_bar=False)
            except ImportError:
                embedding = model.encode([text], normalize_embeddings=True, show_progress_bar=False)
            vec = np.asarray(embedding[0], dtype=np.float32)

        with self._cache_lock:
            self._query_cache[text] = vec
            self._query_cache.move_to_end(text)
            if len(self._query_cache) > self._query_cache_max:
                self._query_cache.popitem(last=False)
        return vec

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts in inference mode."""
        model = self._get_model()
        if model is False:
            return np.vstack([self._hash_embed(t) for t in texts]).astype(np.float32)
        try:
            import torch
            with torch.inference_mode():
                return np.asarray(
                    model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32),
                    dtype=np.float32,
                )
        except ImportError:
            return np.asarray(
                model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32),
                dtype=np.float32,
            )

    def add_invoice(
        self, invoice_id: int, invoice_data: Dict[str, Any]
    ) -> np.ndarray:
        """
        Embed an invoice and add it to the FAISS index.
        
        Args:
            invoice_id: Database ID of the invoice.
            invoice_data: Extracted invoice data.
            
        Returns:
            The embedding vector.
        """
        text = self.build_invoice_text(invoice_data)
        embedding = self.embed_text(text)

        index = self._get_index()
        if index is not None:
            import faiss
            vec = embedding.reshape(1, -1).astype(np.float32)
            faiss_idx = index.ntotal
            index.add(vec)
            self._id_map[faiss_idx] = invoice_id
            self._invoice_texts[invoice_id] = text
            logger.debug(
                f"Added invoice #{invoice_id} to FAISS (idx={faiss_idx})"
            )
        else:
            self._invoice_texts[invoice_id] = text

        return embedding

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Search for invoices similar to the query text.
        
        Args:
            query: Natural language query.
            top_k: Number of results to return.
            
        Returns:
            List of dicts with invoice_id, score, and text.
        """
        query_embedding = self.embed_text(query).reshape(1, -1).astype(np.float32)

        index = self._get_index()
        if index is None or index.ntotal == 0:
            logger.warning("FAISS index is empty or unavailable.")
            return []

        k = min(top_k, index.ntotal)
        distances, indices = index.search(query_embedding, k)

        results = []
        for score, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            invoice_id = self._id_map.get(int(idx))
            if invoice_id is not None:
                results.append({
                    "invoice_id": invoice_id,
                    "score": round(float(score), 4),
                    "text": self._invoice_texts.get(invoice_id, ""),
                })

        return results

    def save_index(self):
        """Persist the FAISS index and metadata to disk."""
        os.makedirs(self.index_path, exist_ok=True)
        index = self._get_index()
        if index is not None:
            import faiss
            faiss.write_index(index, os.path.join(self.index_path, "index.faiss"))
            meta = {
                "id_map": {str(k): v for k, v in self._id_map.items()},
                "texts": {str(k): v for k, v in self._invoice_texts.items()},
            }
            with open(os.path.join(self.index_path, "metadata.json"), "w") as f:
                json.dump(meta, f)
            logger.info(f"FAISS index saved ({index.ntotal} vectors).")

    def rebuild_index(self, invoices: List[Dict[str, Any]]):
        """
        Rebuild the entire index from a list of invoices.
        
        Args:
            invoices: List of invoice dicts with 'id' and data fields.
        """
        import faiss
        self._index = faiss.IndexFlatIP(self._dimension)
        self._id_map = {}
        self._invoice_texts = {}

        if not invoices:
            logger.info("No invoices to index.")
            return

        texts = [self.build_invoice_text(inv) for inv in invoices]
        embeddings = self.embed_texts(texts).astype(np.float32)
        
        self._index.add(embeddings)

        for i, inv in enumerate(invoices):
            inv_id = inv.get("id", i)
            self._id_map[i] = inv_id
            self._invoice_texts[inv_id] = texts[i]

        self.save_index()
        logger.info(f"Rebuilt FAISS index with {len(invoices)} invoices.")
