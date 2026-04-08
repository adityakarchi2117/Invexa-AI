"""
GST Validator — validates Indian GSTIN format, checksum,
and logical consistency against invoice data.

GSTIN Format: 22AAAAA0000A1Z5
  - Pos 1-2:  State code (01–37)
  - Pos 3-12: PAN of the entity
  - Pos 13:   Entity number within a state (1-9, A-Z)
  - Pos 14:   'Z' by default
  - Pos 15:   Check digit

Reference: https://www.gst.gov.in/
"""

import re
from typing import Dict, Any
from loguru import logger


class GSTValidator:
    """Validates Indian GSTIN numbers for format and logical consistency."""

    # Valid Indian state codes (01–37 + special codes)
    VALID_STATE_CODES = {
        "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
        "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
        "21", "22", "23", "24", "25", "26", "27", "28", "29", "30",
        "31", "32", "33", "34", "35", "36", "37",
        "97",  # Other territory
    }

    # GSTIN regex: 2-digit state + 10-char PAN + entity + Z + check
    GSTIN_PATTERN = re.compile(
        r"^(\d{2})([A-Z]{5}\d{4}[A-Z])(\d|[A-Z])([A-Z])(\d|[A-Z])$"
    )

    # Character values for checksum calculation
    _CHAR_VALUES = {
        str(i): i for i in range(10)
    }
    _CHAR_VALUES.update({
        chr(65 + i): 10 + i for i in range(26)  # A=10, B=11, ..., Z=35
    })

    def validate(self, invoice_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate the GSTIN from invoice data.
        
        Args:
            invoice_data: Dict with at least 'gst_number' key.
            
        Returns:
            Dict with:
                - is_valid (bool)
                - gst_validity_score (float, 0–1)
                - issues (list of strings)
                - details (str)
        """
        gst_number = invoice_data.get("gst_number")
        
        if not gst_number:
            return {
                "is_valid": True,  # No GST to validate; not a fraud indicator
                "gst_validity_score": 0.0,
                "issues": [],
                "details": "No GSTIN provided on invoice.",
            }

        gst = gst_number.strip().upper()
        issues = []

        # --- Length Check ---
        if len(gst) != 15:
            issues.append(f"Invalid length: {len(gst)} (expected 15)")

        # --- Pattern Check ---
        match = self.GSTIN_PATTERN.match(gst)
        if not match:
            issues.append("Does not match GSTIN format pattern.")
        else:
            state_code = match.group(1)
            # pan_part = match.group(2)
            # entity_code = match.group(3)
            default_char = match.group(4)

            # --- State Code Check ---
            if state_code not in self.VALID_STATE_CODES:
                issues.append(f"Invalid state code: {state_code}")

            # --- Position 14 should be 'Z' ---
            if default_char != "Z":
                issues.append(f"Position 14 should be 'Z', found '{default_char}'")

            # --- Checksum Validation ---
            if not self._verify_checksum(gst):
                issues.append("Checksum verification failed.")

        # --- Scoring ---
        if not issues:
            score = 0.0  # No issues = no suspicion
            is_valid = True
            detail = f"GSTIN {gst} is valid."
        else:
            # More issues = higher fraud signal
            score = min(1.0, len(issues) * 0.35)
            is_valid = False
            detail = f"GSTIN {gst} has issues: {'; '.join(issues)}"
            logger.warning(detail)

        return {
            "is_valid": is_valid,
            "gst_validity_score": round(score, 3),
            "issues": issues,
            "details": detail,
        }

    def _verify_checksum(self, gstin: str) -> bool:
        """
        Verify the GSTIN check digit using the Luhn-like algorithm
        specified in the GST specification.
        """
        try:
            total = 0
            for i, char in enumerate(gstin[:14]):
                val = self._CHAR_VALUES.get(char, 0)
                # Multiply by factor based on position
                factor = (2 if (i + 1) % 2 == 0 else 1)
                product = val * factor
                total += (product // 36) + (product % 36)

            remainder = total % 36
            check_val = (36 - remainder) % 36

            expected_char = (
                str(check_val) if check_val < 10
                else chr(55 + check_val)  # 10→A, 11→B, etc.
            )
            return gstin[14] == expected_char
        except Exception as e:
            logger.debug(f"Checksum calculation error: {e}")
            return False
