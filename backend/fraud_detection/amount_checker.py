"""
Amount Checker — detects inconsistencies between subtotal,
tax breakdown, and total amounts on an invoice.

Common tampering indicators:
  - Total ≠ subtotal + tax
  - CGST ≠ SGST (they should be equal for intra-state)
  - Tax rate seems unreasonable (> 28% for Indian GST)
  - Negative or zero amounts on billed invoices
"""

from typing import Dict, Any
from loguru import logger


class AmountChecker:
    """
    Detects amount inconsistencies and potential tampering
    in invoice financial fields.
    """

    # Indian GST valid rates (percentages)
    VALID_GST_RATES = {0, 5, 12, 18, 28}
    MAX_REASONABLE_RATE = 30.0  # Above this, flag as suspicious

    def check(self, invoice_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check invoice amounts for consistency.
        
        Args:
            invoice_data: Dict with amount fields (subtotal, tax_amount,
                          cgst, sgst, igst, total_amount).
                          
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
        ]:
            # Type safety: ensure value is numeric before comparison
            if value is not None and isinstance(value, (int, float)) and value < 0:
                issues.append(f"{field_name} is negative: {value}")
                severity_total += 0.4

        # --- Check 2: Subtotal + Tax ≠ Total ---
        if subtotal is not None and tax_amount is not None and total is not None:
            expected_total = subtotal + tax_amount
            tolerance = max(1.0, total * 0.02)  # 2% tolerance or ₹1
            diff = abs(total - expected_total)
            if diff > tolerance:
                issues.append(
                    f"Total mismatch: subtotal({subtotal}) + tax({tax_amount}) "
                    f"= {expected_total}, but total = {total} (diff: {diff:.2f})"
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

        # --- Check 5: Unreasonable tax rate ---
        if subtotal is not None and subtotal > 0 and tax_amount is not None:
            effective_rate = (tax_amount / subtotal) * 100
            if effective_rate > self.MAX_REASONABLE_RATE:
                issues.append(
                    f"Effective tax rate is {effective_rate:.1f}% "
                    f"(exceeds {self.MAX_REASONABLE_RATE}%)"
                )
                severity_total += 0.3

        # --- Check 6: Very large round amounts (possible fabrication) ---
        if total is not None and total > 0:
            # Amounts that are exact multiples of 10000 are slightly suspicious
            if total >= 100000 and total % 10000 == 0:
                issues.append(
                    f"Suspiciously round total: ₹{total:,.0f}"
                )
                severity_total += 0.1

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
