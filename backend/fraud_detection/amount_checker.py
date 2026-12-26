"""
Amount Checker — detects inconsistencies between subtotal,
tax breakdown, and total amounts on an invoice.

Common tampering indicators:
  - Total ≠ subtotal + tax
  - CGST ≠ SGST (they should be equal for intra-state)
  - Tax rate seems unreasonable (> 28% for Indian GST)
  - Negative or zero amounts on billed invoices
"""

import re
from typing import Dict, Any, Optional
from loguru import logger


_WORD_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}


def parse_amount_in_words(text: Optional[str]) -> Optional[float]:
    """Parse common Indian/Western invoice amount-in-words text into a float."""
    if not text or not isinstance(text, str):
        return None
    cleaned = re.sub(r"[^a-zA-Z\s\-]", " ", text.lower()).replace("-", " ")
    tokens = [t for t in cleaned.split() if t not in {"and", "only", "rupee", "rupees", "inr", "rs", "dollars", "usd"}]
    if not tokens:
        return None

    def _parse_group(toks) -> Optional[int]:
        if not toks:
            return 0
        total = 0
        current = 0
        matched = False
        for tok in toks:
            if tok in _WORD_UNITS:
                current += _WORD_UNITS[tok]
                matched = True
            elif tok == "hundred":
                current = (current or 1) * 100
                matched = True
            elif tok in _WORD_SCALES:
                total += (current or 1) * _WORD_SCALES[tok]
                current = 0
                matched = True
        return (total + current) if matched else None

    if "paise" in tokens or "paisa" in tokens or "cents" in tokens:
        sep = next(i for i, t in enumerate(tokens) if t in {"paise", "paisa", "cents"})
        rupees = _parse_group(tokens[:sep])
        paise_tokens = tokens[sep + 1:]
        # Handles both "Rupees Ten and Fifty Paise" and "Ten Rupees Paise Fifty"
        if sep > 0 and tokens[sep - 1] in _WORD_UNITS:
            # Find where paise phrase starts (last 1–2 number tokens before 'paise')
            start = sep - 1
            if start > 0 and tokens[start - 1] in _WORD_UNITS and _WORD_UNITS[tokens[start - 1]] >= 20:
                start -= 1
            rupees = _parse_group(tokens[:start]) or 0
            paise = _parse_group(tokens[start:sep]) or 0
        else:
            paise = _parse_group(paise_tokens) or 0
        if rupees is None:
            return None
        return round(float(rupees) + float(paise) / 100.0, 2)

    val = _parse_group(tokens)
    return float(val) if val is not None and val > 0 else None


class AmountChecker:
    """
    Detects amount inconsistencies and potential tampering
    in invoice financial fields.
    """

    # Indian GST valid rates (percentages)
    VALID_GST_RATES = {0, 5, 12, 18, 28}
    MAX_REASONABLE_RATE = 30.0  # Above this, flag as suspicious
    GST_SLAB_TOLERANCE = 1.5

    def check(self, invoice_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check invoice amounts for consistency.
        
        Args:
            invoice_data: Dict with amount fields (subtotal, tax_amount,
                          cgst, sgst, igst, discount, cess, total_amount,
                          amount_in_words, line_items).
                          
        Returns:
            Dict with:
                - has_mismatch (bool)
                - mismatch_score (float, 0–1)
                - issues (list of strings)
                - details (str)
        """
        subtotal = invoice_data.get("subtotal")
        tax_amount = invoice_data.get("tax_amount")
        total = invoice_data.get("total_amount")
        cgst = invoice_data.get("cgst")
        sgst = invoice_data.get("sgst")
        igst = invoice_data.get("igst")
        discount = invoice_data.get("discount")
        cess = invoice_data.get("cess")
        extracted = invoice_data.get("extracted_json") or {}
        if discount is None and isinstance(extracted, dict):
            discount = extracted.get("discount")
        if cess is None and isinstance(extracted, dict):
            cess = extracted.get("cess")
        amount_in_words = invoice_data.get("amount_in_words")
        if not amount_in_words and isinstance(extracted, dict):
            amount_in_words = extracted.get("amount_in_words")

        disc_val = float(discount) if isinstance(discount, (int, float)) else 0.0
        cess_val = float(cess) if isinstance(cess, (int, float)) else 0.0

        issues = []
        severity_total = 0.0

        # --- Check 1: Negative amounts ---
        for field_name, value in [
            ("subtotal", subtotal),
            ("tax_amount", tax_amount),
            ("total_amount", total),
            ("cgst", cgst),
            ("sgst", sgst),
            ("igst", igst),
            ("cess", cess),
        ]:
            # Type safety: ensure value is numeric before comparison
            if value is not None and isinstance(value, (int, float)) and value < 0:
                issues.append(f"{field_name} is negative: {value}")
                severity_total += 0.4

        # --- Check 2: Subtotal - Discount + Tax + Cess ≠ Total ---
        if subtotal is not None and tax_amount is not None and total is not None:
            expected_raw = subtotal + tax_amount + cess_val
            expected_disc = subtotal - abs(disc_val) + tax_amount + cess_val
            tolerance = max(1.0, total * 0.02)  # 2% tolerance or ₹1
            diff = abs(total - expected_raw)
            # If discount is present, accept whichever convention (pre- vs post-discount subtotal) matches
            if disc_val != 0.0:
                diff = min(diff, abs(total - expected_disc))
            if diff > tolerance:
                extra = ""
                if disc_val:
                    extra += f", discount={disc_val}"
                if cess_val:
                    extra += f", cess={cess_val}"
                issues.append(
                    f"Total mismatch: subtotal({subtotal}) + tax({tax_amount}){extra} "
                    f"≠ total({total}) (diff: {diff:.2f})"
                )
                severity_total += min(0.5, diff / max(total, 1) * 2)

        # --- Check 3: CGST ≠ SGST (intra-state should be equal) ---
        if cgst is not None and sgst is not None:
            if abs(cgst - sgst) > 1.0:
                issues.append(
                    f"CGST ({cgst}) ≠ SGST ({sgst}) — they should be equal "
                    f"for intra-state transactions."
                )
                severity_total += 0.2

        # --- Check 4: CGST + SGST + IGST ≠ tax_amount ---
        tax_components = [v for v in [cgst, sgst, igst] if v is not None]
        if tax_components and tax_amount is not None:
            component_sum = sum(tax_components)
            diff = abs(tax_amount - component_sum)
            if diff > 1.0:
                issues.append(
                    f"Tax component mismatch: CGST+SGST+IGST = {component_sum}, "
                    f"but tax_amount = {tax_amount} (diff: {diff:.2f})"
                )
                severity_total += 0.3

        # --- Check 5: Unreasonable tax rate & non-standard GST slab ---
        if subtotal is not None and subtotal > 0 and tax_amount is not None and tax_amount > 0:
            effective_rate = (tax_amount / subtotal) * 100
            if effective_rate > self.MAX_REASONABLE_RATE:
                issues.append(
                    f"Effective tax rate is {effective_rate:.1f}% "
                    f"(exceeds {self.MAX_REASONABLE_RATE}%)"
                )
                severity_total += 0.3
            elif cess_val == 0.0 and not invoice_data.get("line_items"):
                nearest_slab = min(self.VALID_GST_RATES, key=lambda s: abs(s - effective_rate))
                if abs(effective_rate - nearest_slab) > self.GST_SLAB_TOLERANCE:
                    issues.append(
                        f"Non-standard GST rate: {effective_rate:.1f}% (nearest Indian slab: {nearest_slab}%)"
                    )
                    severity_total += 0.15

        # --- Check 6: Very large round amounts (possible fabrication) ---
        if total is not None and total > 0:
            # Amounts that are exact multiples of 10000 are slightly suspicious
            if total >= 100000 and total % 10000 == 0:
                issues.append(
                    f"Suspiciously round total: ₹{total:,.0f}"
                )
                severity_total += 0.1

        # --- Check 7: Line items sum ≠ subtotal ---
        line_items = invoice_data.get("line_items") or []
        if not line_items and isinstance(extracted, dict):
            line_items = extracted.get("line_items") or []
        if isinstance(line_items, list) and line_items and subtotal is not None and subtotal > 0:
            item_amounts = []
            for item in line_items:
                if isinstance(item, dict) and item.get("amount") is not None:
                    try:
                        item_amounts.append(float(item["amount"]))
                    except (ValueError, TypeError):
                        continue
            if item_amounts:
                items_sum = sum(item_amounts)
                tolerance = max(1.0, subtotal * 0.02)
                diff = abs(items_sum - subtotal)
                if diff > tolerance:
                    issues.append(
                        f"Line items sum mismatch: items({items_sum:.2f}) != subtotal({subtotal:.2f}) (diff: {diff:.2f})"
                    )
                    severity_total += min(0.5, diff / max(subtotal, 1.0) * 2.0)

        # --- Check 8: Amount-in-words ≠ numeric total ---
        if amount_in_words and isinstance(total, (int, float)) and total > 0:
            words_val = parse_amount_in_words(amount_in_words)
            if words_val is not None and words_val > 0:
                tolerance = max(2.0, total * 0.02)
                if abs(words_val - total) > tolerance:
                    issues.append(
                        f"Amount in words ({words_val:,.2f}) ≠ numeric total ({total:,.2f})"
                    )
                    severity_total += 0.35

        # --- Build result ---
        has_mismatch = len(issues) > 0
        score = min(1.0, severity_total)

        result = {
            "has_mismatch": has_mismatch,
            "mismatch_score": round(score, 3),
            "issues": issues,
            "details": "; ".join(issues) if issues else "No amount inconsistencies detected.",
        }

        if has_mismatch:
            logger.warning("Amount check issues: {}", result['details'])

        return result
