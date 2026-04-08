"""
RAG Pipeline — Retrieval-Augmented Generation for conversational
financial analytics over the invoice database.

Architecture:
  1. User submits a natural language query
  2. Query is embedded and relevant invoices are retrieved (FAISS)
  3. A structured prompt is built with the retrieved context
  4. Response is generated using either:
     a) A local model (transformers pipeline)
     b) Rule-based answer generation (for numeric queries)
     c) Template-based responses (for common question types)
     
Note: For production use, this would integrate with an LLM API
(OpenAI, Google Gemini, etc.). The current implementation uses
intelligent rule-based answering for offline operation.
"""

import re
from typing import List, Dict, Any, Optional
from loguru import logger

from backend.embeddings.embedding_engine import EmbeddingEngine
from backend.database.db_manager import DatabaseManager


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline for natural language
    queries over invoice data.
    """

    def __init__(
        self,
        embedding_engine: Optional[EmbeddingEngine] = None,
        db_manager: Optional[DatabaseManager] = None,
    ):
        self.embedding_engine = embedding_engine or EmbeddingEngine()
        self.db = db_manager or DatabaseManager()

    def query(self, user_query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Process a natural language query about invoices.
        
        Args:
            user_query: The user's question in natural language.
            top_k: Number of invoices to retrieve for context.
            
        Returns:
            Dict with 'answer', 'sources', and 'query_type'.
        """
        if not user_query or not user_query.strip():
            return {
                "answer": "Please enter a non-empty question.",
                "sources": [],
                "query_type": "semantic",
            }

        logger.info("RAG Query: {}", user_query)
        top_k = max(1, min(int(top_k), 20))
        
        # Step 1: Classify the query type
        query_type = self._classify_query(user_query)
        
        # Step 2: Handle structured queries directly from DB
        if query_type in ("aggregate", "filter", "top_vendor", "fraud"):
            return self._handle_structured_query(user_query, query_type)

        # Step 3: For semantic queries, use embedding search
        retrieved = self.embedding_engine.search(user_query, top_k=top_k)
        retrieved = self._rerank_by_keyword_overlap(user_query, retrieved)
        
        if not retrieved:
            return {
                "answer": "I don't have enough invoice data to answer that question. "
                          "Please upload some invoices first.",
                "sources": [],
                "query_type": query_type,
            }

        # Step 4: Build answer from retrieved context
        answer = self._generate_answer(user_query, retrieved, query_type)
        
        return {
            "answer": answer,
            "sources": [
                {"invoice_id": r["invoice_id"], "relevance": r["score"]}
                for r in retrieved
            ],
            "query_type": query_type,
        }

    def _rerank_by_keyword_overlap(
        self, query: str, retrieved: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Lightweight reranker to improve relevance for invoice-specific terms."""
        if not retrieved:
            return retrieved

        query_tokens = {t for t in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(t) > 2}
        if not query_tokens:
            return retrieved

        scored = []
        for item in retrieved:
            text = (item.get("text") or "").lower()
            overlap = sum(1 for t in query_tokens if t in text)
            blended = float(item.get("score", 0.0)) + (0.02 * overlap)
            scored.append((blended, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in scored]

    def _classify_query(self, query: str) -> str:
        """
        Classify the query into categories for routing.
        
        Returns one of:
            'aggregate' - Sum, average, count queries
            'filter'    - Queries with amount/date/vendor filters
            'top_vendor' - Top/most/highest vendor queries
            'fraud'     - Fraud/suspicious related
            'semantic'  - General semantic search
        """
        q = query.lower()

        # Aggregate/analytical patterns
        if any(w in q for w in ["total spending", "total amount", "how much", "sum of", "average"]):
            return "aggregate"

        # Top vendor patterns
        if any(w in q for w in ["top vendor", "most billed", "highest vendor", "which vendor"]):
            return "top_vendor"

        # Filter patterns
        if any(w in q for w in ["above", "below", "more than", "less than", "greater", "between"]):
            return "filter"

        # Fraud patterns
        if any(w in q for w in ["fraud", "suspicious", "flagged", "duplicate", "anomaly", "risk"]):
            return "fraud"

        return "semantic"

    def _handle_structured_query(
        self, query: str, query_type: str
    ) -> Dict[str, Any]:
        """Handle queries that can be answered directly from the database."""
        
        if query_type == "aggregate":
            return self._handle_aggregate(query)
        elif query_type == "top_vendor":
            return self._handle_top_vendor(query)
        elif query_type == "filter":
            return self._handle_filter(query)
        elif query_type == "fraud":
            return self._handle_fraud_query(query)
        
        return {"answer": "Unable to process structured query.", "sources": [], "query_type": query_type}

    def _handle_aggregate(self, query: str) -> Dict[str, Any]:
        """Handle aggregate queries (totals, averages, counts)."""
        stats = self.db.get_summary_stats()
        category_data = self.db.get_spending_by_category()

        q = query.lower()
        
        if "average" in q:
            answer = (
                f"📊 The average invoice amount is **₹{stats['average_amount']:,.2f}** "
                f"across {stats['total_invoices']} invoices."
            )
        elif "count" in q or "how many" in q:
            answer = (
                f"📋 There are **{stats['total_invoices']} invoices** in the system "
                f"with a total value of ₹{stats['total_amount']:,.2f}."
            )
        else:
            answer = (
                f"💰 **Total Spending Summary:**\n"
                f"- Total Invoices: {stats['total_invoices']}\n"
                f"- Total Amount: ₹{stats['total_amount']:,.2f}\n"
                f"- Average Amount: ₹{stats['average_amount']:,.2f}\n"
                f"- Flagged Invoices: {stats['flagged_count']}\n"
                f"- High-Risk Invoices: {stats['high_risk_count']}\n"
            )
            if category_data:
                answer += "\n**By Category:**\n"
                for cat in category_data:
                    answer += f"- {cat['category']}: ₹{cat['total']:,.2f} ({cat['count']} invoices)\n"

        return {"answer": answer, "sources": [], "query_type": "aggregate"}

    def _handle_top_vendor(self, query: str) -> Dict[str, Any]:
        """Handle top vendor queries."""
        vendors = self.db.get_spending_by_vendor(top_n=10)
        
        if not vendors:
            return {
                "answer": "No vendor data available yet.",
                "sources": [],
                "query_type": "top_vendor",
            }

        answer = "🏢 **Top Vendors by Spending:**\n\n"
        for i, v in enumerate(vendors, 1):
            answer += (
                f"{i}. **{v['vendor']}** — ₹{v['total']:,.2f} "
                f"({v['count']} invoice{'s' if v['count'] > 1 else ''})\n"
            )

        return {"answer": answer, "sources": [], "query_type": "top_vendor"}

    def _handle_filter(self, query: str) -> Dict[str, Any]:
        """Handle filter queries (e.g., 'invoices above ₹50,000')."""
        # Extract amount from query
        amount_match = re.search(
            r"(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)", query, re.IGNORECASE
        )
        
        min_amount = None
        max_amount = None
        
        if amount_match:
            amount = float(amount_match.group(1).replace(",", ""))
            q = query.lower()
            if any(w in q for w in ["above", "more than", "greater", "over", "exceeding"]):
                min_amount = amount
            elif any(w in q for w in ["below", "less than", "under"]):
                max_amount = amount

        invoices = self.db.search_invoices(
            min_amount=min_amount,
            max_amount=max_amount,
        )

        if not invoices:
            return {
                "answer": f"No invoices found matching that criteria.",
                "sources": [],
                "query_type": "filter",
            }

        answer = f"📋 Found **{len(invoices)} invoice(s)**"
        if min_amount:
            answer += f" above ₹{min_amount:,.2f}"
        if max_amount:
            answer += f" below ₹{max_amount:,.2f}"
        answer += ":\n\n"

        for inv in invoices[:15]:  # Show top 15
            total = inv.get("total_amount")
            total_str = f"₹{total:,.2f}" if total else "N/A"
            answer += (
                f"- **{inv.get('invoice_number', 'N/A')}** | "
                f"{inv.get('vendor_name', 'Unknown Vendor')} | "
                f"{total_str} | "
                f"{inv.get('invoice_date', 'N/A')}\n"
            )

        if len(invoices) > 15:
            answer += f"\n... and {len(invoices) - 15} more."

        sources = [{"invoice_id": inv.get("id"), "relevance": 1.0} for inv in invoices[:5]]
        return {"answer": answer, "sources": sources, "query_type": "filter"}

    def _handle_fraud_query(self, query: str) -> Dict[str, Any]:
        """Handle fraud-related queries."""
        flagged = self.db.get_flagged_invoices(min_score=0.3)
        
        if not flagged:
            return {
                "answer": "✅ No suspicious invoices detected in the system.",
                "sources": [],
                "query_type": "fraud",
            }

        answer = f"🚨 **Fraud Detection Report — {len(flagged)} flagged invoice(s):**\n\n"
        
        for inv in flagged[:10]:
            fraud = inv.get("fraud", {})
            flags = []
            if fraud.get("is_duplicate"):
                flags.append("🔁 Duplicate")
            if fraud.get("has_amount_mismatch"):
                flags.append("⚠️ Amount Mismatch")
            if fraud.get("is_suspicious_vendor"):
                flags.append("🏴 Suspicious Vendor")
            
            flag_str = " | ".join(flags) if flags else "Flagged"
            risk = "🔴" if fraud.get("fraud_score", 0) >= 0.7 else "🟡"
            
            answer += (
                f"{risk} **Invoice #{inv.get('invoice_number', 'N/A')}** "
                f"({inv.get('vendor_name', 'Unknown')}) — "
                f"Score: {fraud.get('fraud_score', 0):.2f} — "
                f"{flag_str}\n"
            )

        sources = [{"invoice_id": inv.get("id"), "relevance": 1.0} for inv in flagged[:5]]
        return {"answer": answer, "sources": sources, "query_type": "fraud"}

    def _generate_answer(
        self,
        query: str,
        retrieved: List[Dict[str, Any]],
        query_type: str,
    ) -> str:
        """
        Generate a natural language answer from retrieved invoice context.
        """
        # Build context from retrieved invoices
        context_parts = []
        for r in retrieved:
            context_parts.append(
                f"[Invoice ID: {r['invoice_id']}, Relevance: {r['score']:.2f}]\n"
                f"{r['text']}"
            )
        context = "\n\n".join(context_parts)

        # Template-based answer
        answer = f"Based on the most relevant invoices in the system:\n\n"
        
        for r in retrieved:
            text = r["text"]
            # Parse key fields from the text
            parts = dict(
                item.split(": ", 1) 
                for item in text.split(" | ") 
                if ": " in item
            )
            answer += (
                f"📄 **Invoice {parts.get('Invoice Number', 'N/A')}** — "
                f"{parts.get('Vendor', 'N/A')} — "
                f"₹{parts.get('Total Amount', 'N/A')} — "
                f"{parts.get('Date', 'N/A')} "
                f"(relevance: {r['score']:.2f})\n"
            )

        answer += (
            f"\n_Found {len(retrieved)} relevant invoice(s) for your query: "
            f"'{query}'_"
        )
        return answer
