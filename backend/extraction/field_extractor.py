"""
Field Extractor — parses raw OCR text to extract structured invoice
fields using regex patterns, heuristics, confidence scoring, and
LLM-assisted extraction via Anthropic Claude.

This module functions as the 'brain' of the extraction pipeline,
turning messy OCR output into clean, structured JSON.
"""

import re
import os
import json
import hashlib
from typing import Dict, Any, Optional, List
from datetime import datetime
from loguru import logger

import config


# ============================
# LLM Extraction Prompts
# ============================

LLM_SYSTEM_PROMPT = """You are an expert invoice parser. Your job is to extract structured data from raw OCR text of invoices — especially Indian invoices with GST.

Rules:
- Be tolerant of OCR noise (e.g., "lnvoice" = "Invoice", "0" vs "O" confusion, extra spaces).
- If a field is genuinely absent, return null — never guess or hallucinate.
- All monetary amounts must be returned as numbers (float), not strings.
- Dates must be normalized to ISO format: YYYY-MM-DD. Accept formats like DD/MM/YYYY, DD-MM-YY, "15 Jan 2024", etc.
- For line items: extract ALL rows from the table, even if formatting is broken.
- GSTIN format: 2-digit state code + 10-char PAN + 1-char entity + 1-char check = 15 chars total.
- If subtotal + tax ≠ total (within ±1), flag it as a potential tamper in "warnings".
- Return ONLY valid JSON. No markdown, no explanation."""

LLM_USER_PROMPT_TEMPLATE = """Extract all invoice fields from the following OCR text. Return a JSON object matching this exact schema:

{
  "invoice_number": "string or null",
  "invoice_date": "YYYY-MM-DD or null",
  "due_date": "YYYY-MM-DD or null",
  "vendor": {
    "name": "string or null",
    "address": "string or null",
    "gstin": "string or null",
    "email": "string or null",
    "phone": "string or null"
  },
  "buyer": {
    "name": "string or null",
    "address": "string or null",
    "gstin": "string or null"
  },
  "line_items": [
    {
      "description": "string",
      "hsn_sac": "string or null",
      "quantity": "float or null",
      "unit": "string or null",
      "unit_price": "float or null",
      "amount": "float or null",
      "tax_rate": "float or null"
    }
  ],
  "amounts": {
    "subtotal": "float or null",
    "cgst": "float or null",
    "sgst": "float or null",
    "igst": "float or null",
    "cess": "float or null",
    "discount": "float or null",
    "total": "float or null",
    "amount_in_words": "string or null"
  },
  "payment": {
    "method": "string or null",
    "bank_name": "string or null",
    "account_number": "string or null",
    "ifsc": "string or null",
    "upi": "string or null"
  },
  "currency": "INR",
  "po_number": "string or null",
  "notes": "string or null",
  "warnings": ["list of data inconsistency warnings, empty array if none"]
}

OCR TEXT:
---
{ocr_text}
---"""


class FieldExtractor:
    """
    Extracts structured invoice fields from raw OCR text.

    Uses LLM-assisted extraction as primary method (when enabled),
    with regex fallback. Also supports template fingerprinting for
    recurring vendor invoices and smart amount auto-repair.
    """

    # ============================
    # Compiled Regex Patterns
    # ============================

    # Invoice Number patterns
    _INVOICE_NUM_PATTERNS = [
        re.compile(r"(?:invoice\s*(?:no|number|#|num)[\s.:]*)\s*([A-Za-z0-9\-/]+)", re.IGNORECASE),
        re.compile(r"(?:inv[\s.\-#:]*(?:no)?[\s.:]*)\s*([A-Za-z0-9\-/]+)", re.IGNORECASE),
        re.compile(r"(?:bill\s*(?:no|number|#)[\s.:]*)\s*([A-Za-z0-9\-/]+)", re.IGNORECASE),
        re.compile(r"(?:reference[\s.:]*)\s*([A-Za-z0-9\-/]+)", re.IGNORECASE),
    ]

    # Date patterns (DD/MM/YYYY, DD-MM-YYYY, YYYY-MM-DD, etc.)
    _DATE_PATTERNS = [
        re.compile(r"(?:date|dated|invoice\s*date|bill\s*date|dt)[\s.:]*\s*(\d{1,2}[\s/\-\.]\d{1,2}[\s/\-\.]\d{2,4})", re.IGNORECASE),
        re.compile(r"(?:date|dated|invoice\s*date|bill\s*date|dt)[\s.:]*\s*(\d{4}[\s/\-\.]\d{1,2}[\s/\-\.]\d{1,2})", re.IGNORECASE),
        re.compile(r"(?:date|dated)[\s.:]*\s*(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]*\d{2,4})", re.IGNORECASE),
        re.compile(r"(\d{1,2}/\d{1,2}/\d{4})"),
        re.compile(r"(\d{4}-\d{2}-\d{2})"),
    ]

    # GST Number pattern (Indian GSTIN: 15 characters)
    _GST_PATTERNS = [
        re.compile(r"(?:GST(?:IN)?[\s.:]*(?:No\.?)?[\s.:]*)\s*(\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d][A-Z])", re.IGNORECASE),
        re.compile(r"(\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d][A-Z])"),
    ]

    # Amount patterns — prefer explicit summary labels and avoid matching table
    # headers across newlines (e.g. "Total Amount\n1" where "1" is Sr. No. / Qty).
    _AMOUNT_PATTERNS = {
        "total": [
            re.compile(r"(?:invoice\s*(?:value|total)|grand\s*total|net\s*(?:payable|amount)|final\s*amount|amount\s*(?:due|payable))[\s.:₹$]*([\d,]+\.\d{1,2}|[\d,]{2,})", re.IGNORECASE),
            re.compile(r"(?:total\s*(?:amount|payable|due))[ \t.:₹$]*([\d,]+\.\d{1,2}|[\d,]{2,})", re.IGNORECASE),
            re.compile(r"(?:total)[ \t]*[:₹$][ \t\n]*(?:₹|\$|rs\.?)?[ \t]*([\d,]+\.\d{1,2}|[\d,]{2,})", re.IGNORECASE),
            re.compile(r"(?:total\s*(?:amount|payable|due))\s*\n\s*[₹$]\s*([\d,]+\.\d{1,2}|[\d,]{2,})", re.IGNORECASE),
        ],
        "subtotal": [
            re.compile(r"(?:sub[\s\-]?total|taxable\s*(?:amount|value))[\s.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "tax": [
            re.compile(r"(?:total\s*tax|tax\s*amount)[\s.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "cgst": [
            re.compile(r"(?:CGST)(?:\s*@\s*\d+(?:\.\d+)?\s*%)?[\s.:₹$]*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "sgst": [
            re.compile(r"(?:SGST)(?:\s*@\s*\d+(?:\.\d+)?\s*%)?[\s.:₹$]*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "igst": [
            re.compile(r"(?:IGST)(?:\s*@\s*\d+(?:\.\d+)?\s*%)?[\s.:₹$]*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
    }

    # Vendor name (from headers or specific labels)
    _VENDOR_PATTERNS = [
        re.compile(r"(?:vendor|supplier|from|seller|company|billed\s*by|sold\s*by)[\s.:]*\s*(.+)", re.IGNORECASE),
        re.compile(r"M/s\.?\s*(.+)", re.IGNORECASE),
    ]

    # ============================
    # Template Fingerprinting
    # ============================

    @staticmethod
    def fingerprint_layout(ocr_text: str) -> str:
        """Hash top-200 chars of invoice to identify recurring vendor templates."""
        return hashlib.md5(ocr_text[:200].encode()).hexdigest()[:8]

    # ============================
    # LLM-Assisted Extraction
    # ============================

    # Lazily cached HTTP clients (avoid rebuilding TLS sessions per invoice)
    _groq_client = None
    _groq_key = None
    _gemini_client = None
    _gemini_key = None

    @classmethod
    def _call_groq(cls, ocr_text: str) -> dict:
        """Call Groq API for ultra-fast LLM-assisted extraction."""
        try:
            from groq import Groq
            api_key = os.environ.get("GROQ_API_KEY", "")
            if cls._groq_client is None or cls._groq_key != api_key:
                cls._groq_client = Groq(api_key=api_key, timeout=15.0, max_retries=1)
                cls._groq_key = api_key

            completion = cls._groq_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[
                    {"role": "system", "content": LLM_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": LLM_USER_PROMPT_TEMPLATE.replace(
                            "{ocr_text}", ocr_text[:config.LLM_MAX_OCR_CHARS]
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=2048,
                response_format={"type": "json_object"},
            )
            return json.loads(completion.choices[0].message.content)
        except Exception as e:
            logger.warning(f"Groq LLM extraction failed: {e}")
            return {}

    @classmethod
    def _call_gemini(cls, ocr_text: str) -> dict:
        """Call Google Gemini API for LLM-assisted extraction."""
        try:
            from google import genai
            from google.genai import types
            gemini_key = os.environ.get("GEMINI_API_KEY", "")
            if cls._gemini_client is None or cls._gemini_key != gemini_key:
                cls._gemini_client = genai.Client(
                    api_key=gemini_key,
                    http_options=types.HttpOptions(timeout=15000),
                )
                cls._gemini_key = gemini_key
            prompt = LLM_SYSTEM_PROMPT + "\n\n" + LLM_USER_PROMPT_TEMPLATE.replace(
                "{ocr_text}", ocr_text[:config.LLM_MAX_OCR_CHARS]
            )
            response = cls._gemini_client.models.generate_content(
                model="gemini-3.6-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            result = json.loads(response.text)
            # Gemini sometimes returns a list instead of a dict
            if isinstance(result, list) and len(result) > 0:
                result = result[0]
            return result if isinstance(result, dict) else {}
        except Exception as e:
            logger.warning(f"Gemini LLM extraction failed: {e}")
            return {}

    def extract_fields_llm(self, ocr_text: str, mode: str = "auto") -> dict:
        """
        Primary: LLM-assisted extraction (accurate, layout-agnostic).

        Args:
            ocr_text: Raw OCR text from the invoice.
            mode: Extraction mode — one of:
                'auto'   → try Groq, then Gemini, then regex
                'groq'   → Groq only, no fallback to Gemini
                'gemini' → Gemini only, no fallback to Groq
                'regex'  → local regex only (no LLM)
        """
        if not config.LLM_EXTRACTION_ENABLED or mode == "regex":
            logger.info("Extraction mode: regex (local)")
            return self._extract_regex(ocr_text)

        groq_key = os.environ.get("GROQ_API_KEY", "")
        gemini_key = os.environ.get("GEMINI_API_KEY", "")

        # --- Groq ---
        if mode in ("auto", "groq"):
            if groq_key and groq_key != "your_key_here":
                llm_result = self._call_groq(ocr_text)
                if llm_result:
                    logger.info("Extraction mode: groq")
                    return self._flatten_llm_result(llm_result)
                if mode == "groq":
                    logger.warning("Groq returned empty and mode=groq — falling back to regex.")
                    return self._extract_regex(ocr_text)
                logger.info("Groq returned empty — trying Gemini fallback.")
            elif mode == "groq":
                logger.warning("mode=groq requested but GROQ_API_KEY not set — falling back to regex.")
                return self._extract_regex(ocr_text)

        # --- Gemini ---
        if mode in ("auto", "gemini"):
            if gemini_key and gemini_key != "your_key_here":
                llm_result = self._call_gemini(ocr_text)
                if llm_result:
                    logger.info("Extraction mode: gemini")
                    return self._flatten_llm_result(llm_result)
                if mode == "gemini":
                    logger.warning("Gemini returned empty and mode=gemini — falling back to regex.")
                    return self._extract_regex(ocr_text)
                logger.info("Gemini returned empty — falling back to regex extraction.")
            elif mode == "gemini":
                logger.warning("mode=gemini requested but GEMINI_API_KEY not set — falling back to regex.")
                return self._extract_regex(ocr_text)

        if mode == "auto" and not groq_key and not gemini_key:
            logger.debug("No valid LLM API key — using regex extraction.")

        return self._extract_regex(ocr_text)

    def _flatten_llm_result(self, llm) -> dict:
        """Convert the nested LLM JSON schema into our flat internal format."""
        # Handle list responses (e.g. Gemini may return [{...}])
        if isinstance(llm, list):
            llm = llm[0] if len(llm) > 0 and isinstance(llm[0], dict) else {}
        if not isinstance(llm, dict):
            llm = {}
        vendor = llm.get("vendor") or {}
        amounts = llm.get("amounts") or {}
        result = {
            "invoice_number": llm.get("invoice_number"),
            "invoice_date": llm.get("invoice_date"),
            "due_date": llm.get("due_date"),
            "vendor_name": vendor.get("name"),
            "gst_number": vendor.get("gstin"),
            "vendor_address": vendor.get("address"),
            "vendor_email": vendor.get("email"),
            "vendor_phone": vendor.get("phone"),
            "buyer": llm.get("buyer"),
            "line_items": llm.get("line_items", []),
            "subtotal": amounts.get("subtotal"),
            "cgst": amounts.get("cgst"),
            "sgst": amounts.get("sgst"),
            "igst": amounts.get("igst"),
            "cess": amounts.get("cess"),
            "discount": amounts.get("discount"),
            "total_amount": amounts.get("total"),
            "tax_amount": None,
            "amount_in_words": amounts.get("amount_in_words"),
            "payment": llm.get("payment"),
            "currency": llm.get("currency", "INR"),
            "po_number": llm.get("po_number"),
            "notes": llm.get("notes"),
            "warnings": llm.get("warnings", []),
            "extraction_method": "llm",
        }

        # Compute tax_amount from components
        tax_parts = [amounts.get("cgst"), amounts.get("sgst"), amounts.get("igst")]
        tax_parts = [t for t in tax_parts if t is not None]
        if tax_parts:
            result["tax_amount"] = sum(tax_parts)

        # Auto-repair amounts
        result = self.auto_repair_amounts(result)

        # Score confidence
        result["field_confidences"] = self._score_confidence(result)
        non_zero = [v for v in result["field_confidences"].values() if v > 0]
        result["extraction_confidence"] = round(
            sum(non_zero) / len(non_zero), 3
        ) if non_zero else 0.0

        return result

    # ============================
    # Smart Amount Auto-Repair
    # ============================

    @staticmethod
    def auto_repair_amounts(data: dict) -> dict:
        """
        Auto-fill missing amount fields from available data.

        Rules:
        1. total = subtotal + cgst + sgst + igst  (if components exist)
        2. subtotal = total - known taxes          (if total + taxes exist)
        3. tax_amount = sum of cgst + sgst + igst  (if components exist)
        4. NEVER fabricate tax breakdowns (cgst/sgst) from total - subtotal.
           That would destroy the amount-tampering fraud signal.
        """
        sub = data.get("subtotal")
        cgst = data.get("cgst") or 0
        sgst = data.get("sgst") or 0
        igst = data.get("igst") or 0
        total = data.get("total_amount")
        tax = data.get("tax_amount")
        repaired = []

        known_tax = cgst + sgst + igst

        # Infer tax_amount from components
        if tax is None and known_tax > 0:
            data["tax_amount"] = known_tax
            repaired.append("tax_amount")

        # Infer total from subtotal + taxes
        if not total and sub and known_tax >= 0:
            data["total_amount"] = sub + known_tax
            repaired.append("total_amount")

        # Infer subtotal from total - taxes
        if not sub and total and known_tax > 0:
            inferred_sub = total - known_tax
            if inferred_sub > 0:
                data["subtotal"] = round(inferred_sub, 2)
                repaired.append("subtotal")

        if repaired:
            data["_repaired_fields"] = repaired
            logger.info(f"Auto-repaired amount fields: {repaired}")

        return data

    # ============================
    # Confidence Scoring
    # ============================

    @staticmethod
    def _score_confidence(data: dict) -> dict:
        """Score extraction confidence per critical field (0.0 to 1.0)."""
        scores = {}
        critical_fields = {
            "invoice_number": data.get("invoice_number"),
            "invoice_date": data.get("invoice_date"),
            "vendor_name": data.get("vendor_name"),
            "total": data.get("total_amount"),
            "gstin": data.get("gst_number"),
        }
        for field, value in critical_fields.items():
            scores[field] = 1.0 if value else 0.0

        # Amount consistency check
        sub = data.get("subtotal") or 0
        cgst = data.get("cgst") or 0
        sgst = data.get("sgst") or 0
        igst = data.get("igst") or 0
        total = data.get("total_amount") or 0
        computed = sub + cgst + sgst + igst
        if total > 0 and abs(computed - total) < 1.0:
            scores["amount_consistency"] = 1.0
        elif total > 0:
            scores["amount_consistency"] = 0.3
        else:
            scores["amount_consistency"] = 0.0

        scores["overall"] = round(sum(scores.values()) / len(scores), 2)
        return scores

    # ============================
    # Helper Methods
    # ============================

    @staticmethod
    def _clean_amount(raw: str) -> Optional[float]:
        """Parse a raw amount string into a float."""
        try:
            cleaned = raw.replace(",", "").replace(" ", "").strip()
            return float(cleaned)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _normalize_date(raw: str) -> Optional[str]:
        """
        Attempt to normalize a date string to ISO format (YYYY-MM-DD).
        Falls back to returning the raw string if parsing fails.
        """
        formats = [
            "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
            "%Y-%m-%d", "%Y/%m/%d",
            "%d/%m/%y", "%d-%m-%y",
            "%d %b %Y", "%d %B %Y",
            "%d %b, %Y", "%d %B, %Y",
        ]
        cleaned = raw.strip()
        for fmt in formats:
            try:
                parsed = datetime.strptime(cleaned, fmt)
                return parsed.strftime("%Y-%m-%d")
            except ValueError:
                continue
        return cleaned

    @staticmethod
    def _extract_first_match(
        text: str, patterns: List[re.Pattern]
    ) -> Optional[str]:
        """Return the first successful regex group match."""
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                return match.group(1).strip()
        return None

    @staticmethod
    def _extract_numeric_candidates(text: str) -> List[float]:
        """Extract numeric amount candidates from a line of OCR text."""
        candidates: List[float] = []
        for match in re.finditer(r"(?<!\d)(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)(?!\d)", text):
            try:
                candidates.append(float(match.group(1).replace(",", "")))
            except ValueError:
                continue
        return candidates

    def _extract_total_from_lines(self, raw_text: str) -> Optional[float]:
        """
        Prefer amount values from lines with explicit total/payment labels.
        """
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        if not lines:
            return None

        keyword_order = [
            ("invoice value", 6),
            ("grand total", 6),
            ("net payable", 6),
            ("amount payable", 6),
            ("final amount", 6),
            ("total payable", 6),
            ("total amount", 5),
            ("amount due", 5),
            ("total", 3),
        ]

        scored_candidates: List[tuple] = []
        for index, line in enumerate(lines):
            normalized = line.lower()
            if not any(keyword in normalized for keyword, _ in keyword_order):
                continue

            line_candidates = self._extract_numeric_candidates(line)
            if not line_candidates:
                continue

            keyword_score = max(weight for keyword, weight in keyword_order if keyword in normalized)
            position_boost = 1.5 if index >= max(0, len(lines) - 8) else 0.0

            for candidate in line_candidates:
                value_bias = min(candidate / 1000.0, 2.0)
                scored_candidates.append((keyword_score + position_boost + value_bias, candidate, line))

        if scored_candidates:
            scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return round(float(scored_candidates[0][1]), 2)

        tail_lines = lines[-12:]
        tail_candidates: List[float] = []
        for line in tail_lines:
            if re.search(r"total|payable|due|value|amount", line, re.IGNORECASE):
                tail_candidates.extend(self._extract_numeric_candidates(line))

        if tail_candidates:
            return round(max(tail_candidates), 2)

        return None

    def _extract_vendor_heuristic(self, text: str) -> Optional[str]:
        """
        Heuristic: the vendor name is often in the first few
        non-empty lines of the invoice.
        """
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]

        def _is_label_like(value: str) -> bool:
            normalized = value.lower().strip(" :-|\t")
            label_terms = [
                "invoice", "bill", "date", "gst", "pan", "fssai", "order", "shipping",
                "billing", "place of supply", "place of delivery", "description", "unit",
                "qty", "amount", "total", "subtotal", "tax", "cgst", "sgst", "igst",
                "payment", "transaction", "authorised", "authorized", "signature", "memo",
                "cash memo", "amount in words", "sold by", "billed by", "supplier", "vendor",
                "from", "seller", "company", "invoice number", "invoice details",
            ]
            return any(term in normalized for term in label_terms) or re.match(r"^[\d\s\-/:.]+$", normalized) is not None
        
        def _clean_vendor(v: str) -> str:
            boundaries = [" GST", " Address", " TAX", " Invoice", " Date", " Due", " Bill"]
            for b in boundaries:
                idx = v.lower().find(b.lower())
                if idx > 0:
                    v = v[:idx]
            if len(v) > 60:
                v = v[:60].strip() + "..."
            return re.sub(r"[,;:\|]+$", "", v).strip()

        # Try regex patterns first
        vendor = self._extract_first_match(text, self._VENDOR_PATTERNS)
        if vendor and len(vendor) > 2:
            return _clean_vendor(vendor)

        for idx, line in enumerate(lines[:12]):
            normalized = line.lower()
            if any(label in normalized for label in ["sold by", "vendor", "supplier", "billed by", "seller", "company", "from"]):
                remainder = re.split(r"(?:sold by|vendor|supplier|billed by|seller|company|from)\s*[:\-]?\s*", line, flags=re.IGNORECASE)
                if len(remainder) > 1 and remainder[1].strip() and not _is_label_like(remainder[1]):
                    return _clean_vendor(remainder[1])
                if idx + 1 < len(lines):
                    next_line = lines[idx + 1].strip()
                    if next_line and not _is_label_like(next_line):
                        return _clean_vendor(next_line)

        for line in lines[:5]:
            if len(line) < 4:
                continue
            if re.match(r"^[\d\s\-/:.]+$", line):
                continue
            if _is_label_like(line):
                continue
            return _clean_vendor(line)

        return None

    # ============================
    # Regex-Only Extraction (Fallback)
    # ============================

    def _extract_regex(self, raw_text: str) -> Dict[str, Any]:
        """Extract structured fields using regex patterns only."""
        if not raw_text or not raw_text.strip():
            logger.warning("Empty text provided for field extraction.")
            return self._empty_result()

        result = {}
        confidence_details = {}

        inv_num = self._extract_first_match(raw_text, self._INVOICE_NUM_PATTERNS)
        result["invoice_number"] = inv_num
        confidence_details["invoice_number"] = 0.9 if inv_num else 0.0

        raw_date = self._extract_first_match(raw_text, self._DATE_PATTERNS)
        result["invoice_date"] = self._normalize_date(raw_date) if raw_date else None
        confidence_details["invoice_date"] = 0.85 if raw_date else 0.0

        gst = self._extract_first_match(raw_text, self._GST_PATTERNS)
        result["gst_number"] = gst
        confidence_details["gst_number"] = 0.95 if gst else 0.0

        vendor = self._extract_vendor_heuristic(raw_text)
        result["vendor_name"] = vendor
        confidence_details["vendor_name"] = 0.7 if vendor else 0.0

        for field, patterns in self._AMOUNT_PATTERNS.items():
            raw_amt = self._extract_first_match(raw_text, patterns)
            parsed = self._clean_amount(raw_amt) if raw_amt else None
            
            if field == "total":
                result["total_amount"] = parsed
            elif field == "subtotal":
                result["subtotal"] = parsed
            elif field == "tax":
                result["tax_amount"] = parsed
            elif field == "cgst":
                result["cgst"] = parsed
            elif field == "sgst":
                result["sgst"] = parsed
            elif field == "igst":
                result["igst"] = parsed
            
            confidence_details[field] = 0.85 if parsed is not None else 0.0

        if result.get("total_amount") is None:
            final_total = self._extract_total_from_lines(raw_text)
            if final_total is not None:
                result["total_amount"] = final_total
                confidence_details["total"] = max(confidence_details.get("total", 0.0), 0.92)

        result = self._infer_missing_amounts(result)
        result = self.auto_repair_amounts(result)

        non_zero = [v for v in confidence_details.values() if v > 0]
        overall_confidence = sum(non_zero) / len(non_zero) if non_zero else 0.0
        result["extraction_confidence"] = round(overall_confidence, 3)
        result["field_confidences"] = confidence_details
        result["extraction_method"] = "regex"

        return result

    # ============================
    # Main Extraction Entry Point
    # ============================

    def extract(self, raw_text: str, extraction_mode: str = "auto") -> Dict[str, Any]:
        """
        Extract structured fields from raw OCR text.

        Args:
            raw_text: Raw OCR text from the invoice.
            extraction_mode: One of 'auto', 'groq', 'gemini', 'regex'.
                - 'auto'   → Groq → Gemini → regex (default)
                - 'groq'   → Groq LLM only
                - 'gemini' → Gemini LLM only
                - 'regex'  → local regex, no LLM calls
        """
        if not raw_text or not raw_text.strip():
            logger.warning("Empty text provided for field extraction.")
            return self._empty_result()

        result = self.extract_fields_llm(raw_text, mode=extraction_mode)

        # Add fingerprint for template caching
        result["_layout_fingerprint"] = self.fingerprint_layout(raw_text)

        logger.info(
            f"Extracted fields — invoice: {result.get('invoice_number')}, "
            f"vendor: {result.get('vendor_name')}, "
            f"total: {result.get('total_amount')}, "
            f"confidence: {result.get('extraction_confidence', 0)}, "
            f"method: {result.get('extraction_method', 'unknown')}"
        )
        return result

    def _infer_missing_amounts(self, result: Dict) -> Dict:
        """
        Try to fill in missing amount fields from available data.
        e.g., if subtotal and tax are present but total is not.
        """
        subtotal = result.get("subtotal")
        tax = result.get("tax_amount")
        total = result.get("total_amount")
        cgst = result.get("cgst")
        sgst = result.get("sgst")
        igst = result.get("igst")

        # Infer tax from CGST + SGST + IGST
        if tax is None:
            components = [v for v in [cgst, sgst, igst] if v is not None]
            if components:
                result["tax_amount"] = sum(components)

        # Infer total from subtotal + tax
        if total is None and subtotal is not None and result.get("tax_amount") is not None:
            result["total_amount"] = subtotal + result["tax_amount"]

        # Infer subtotal from total - tax
        if subtotal is None and total is not None and result.get("tax_amount") is not None:
            result["subtotal"] = total - result["tax_amount"]

        return result

    def _empty_result(self) -> Dict[str, Any]:
        """Return a template with all None fields."""
        return {
            "invoice_number": None,
            "vendor_name": None,
            "gst_number": None,
            "invoice_date": None,
            "total_amount": None,
            "subtotal": None,
            "tax_amount": None,
            "cgst": None,
            "sgst": None,
            "igst": None,
            "extraction_confidence": 0.0,
            "field_confidences": {},
            "extraction_method": "none",
        }
