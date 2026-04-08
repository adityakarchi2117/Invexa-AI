"""
Field Extractor — parses raw OCR text to extract structured invoice
fields using regex patterns, heuristics, and confidence scoring.

This module functions as the 'brain' of the extraction pipeline,
turning messy OCR output into clean, structured JSON.
"""

import re
from typing import Dict, Any, Optional, List
from datetime import datetime
from loguru import logger


class FieldExtractor:
    """
    Extracts structured invoice fields from raw OCR text.
    
    Handles common invoice layouts and variations in
    formatting, labels, and separators.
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

    # Amount patterns
    _AMOUNT_PATTERNS = {
        "total": [
            re.compile(r"(?:invoice\s*(?:value|total)|net\s*(?:payable|amount)|grand\s*total|final\s*amount|amount\s*(?:due|payable)|total\s*(?:amount|payable|due))[\s.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
            re.compile(r"(?:total)[\s.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "subtotal": [
            re.compile(r"(?:sub[\s\-]?total|taxable\s*(?:amount|value))[\s.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "tax": [
            re.compile(r"(?:total\s*tax|tax\s*amount)[\s.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "cgst": [
            re.compile(r"(?:CGST)[\s@\d%.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "sgst": [
            re.compile(r"(?:SGST)[\s@\d%.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
        "igst": [
            re.compile(r"(?:IGST)[\s@\d%.:₹$]*\s*([\d,]+\.?\d*)", re.IGNORECASE),
        ],
    }

    # Vendor name (from headers or specific labels)
    _VENDOR_PATTERNS = [
        re.compile(r"(?:vendor|supplier|from|seller|company|billed\s*by|sold\s*by)[\s.:]*\s*(.+)", re.IGNORECASE),
        re.compile(r"M/s\.?\s*(.+)", re.IGNORECASE),
    ]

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

        This is more robust than a global regex because invoice tables often
        contain many intermediate totals, taxes, and amounts before the final
        payable amount at the bottom of the page.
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
                # Prefer the largest number on the matching line, which is often the payable total.
                value_bias = min(candidate / 1000.0, 2.0)
                scored_candidates.append((keyword_score + position_boost + value_bias, candidate, line))

        if scored_candidates:
            scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return round(float(scored_candidates[0][1]), 2)

        # Fallback: look near the end for lines that mention totals and take the largest nearby amount.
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
            # Truncate at known boundaries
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

        # Handle split labels like:
        #   Sold By :
        #   MORE RETAIL PRIVATE LIMITED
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

        # Heuristic: first line that looks like a company name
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
    # Main Extraction
    # ============================

    def extract(self, raw_text: str) -> Dict[str, Any]:
        """
        Extract structured fields from raw OCR text.
        
        Args:
            raw_text: Full text output from OCR engine.
            
        Returns:
            Dictionary with extracted fields and confidence metadata.
        """
        if not raw_text or not raw_text.strip():
            logger.warning("Empty text provided for field extraction.")
            return self._empty_result()

        result = {}
        confidence_details = {}

        # --- Invoice Number ---
        inv_num = self._extract_first_match(raw_text, self._INVOICE_NUM_PATTERNS)
        result["invoice_number"] = inv_num
        confidence_details["invoice_number"] = 0.9 if inv_num else 0.0

        # --- Invoice Date ---
        raw_date = self._extract_first_match(raw_text, self._DATE_PATTERNS)
        result["invoice_date"] = self._normalize_date(raw_date) if raw_date else None
        confidence_details["invoice_date"] = 0.85 if raw_date else 0.0

        # --- GST Number ---
        gst = self._extract_first_match(raw_text, self._GST_PATTERNS)
        result["gst_number"] = gst
        confidence_details["gst_number"] = 0.95 if gst else 0.0

        # --- Vendor Name ---
        vendor = self._extract_vendor_heuristic(raw_text)
        result["vendor_name"] = vendor
        confidence_details["vendor_name"] = 0.7 if vendor else 0.0

        # --- Amounts ---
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

        # --- Strong final-total heuristic ---
        if result.get("total_amount") is None:
            final_total = self._extract_total_from_lines(raw_text)
            if final_total is not None:
                result["total_amount"] = final_total
                confidence_details["total"] = max(confidence_details.get("total", 0.0), 0.92)

        # --- Infer missing amounts ---
        result = self._infer_missing_amounts(result)

        # --- Overall confidence ---
        non_zero = [v for v in confidence_details.values() if v > 0]
        overall_confidence = sum(non_zero) / len(non_zero) if non_zero else 0.0
        result["extraction_confidence"] = round(overall_confidence, 3)
        result["field_confidences"] = confidence_details

        logger.info(
            f"Extracted fields — invoice: {result.get('invoice_number')}, "
            f"vendor: {result.get('vendor_name')}, "
            f"total: {result.get('total_amount')}, "
            f"confidence: {result['extraction_confidence']}"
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
        }
