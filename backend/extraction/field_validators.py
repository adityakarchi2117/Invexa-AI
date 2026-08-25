"""
Field Validators — semantic guard rails for extracted invoice fields.

Pure functions, no side effects, no I/O.  Every validator returns a
bool.  The module is designed to be importable and testable in
isolation — no dependency on the rest of the pipeline.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional


# ============================================
# Date Validators
# ============================================

# ISO date: YYYY-MM-DD (mandatory hyphens, 4-digit year)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Slash / dot / hyphen dates: DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY
_DMY_RE = re.compile(
    r"^\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}$"
)

# Named-month dates: "15 Jan 2024", "3 March, 2025"
_NAMED_MONTH_RE = re.compile(
    r"^\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[,\s]*\d{2,4}$",
    re.IGNORECASE,
)

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%d/%m/%y", "%d-%m-%y",
    "%m/%d/%Y", "%m-%d-%Y",
    "%Y/%m/%d",
    "%d %b %Y", "%d %B %Y",
    "%d %b, %Y", "%d %B, %Y",
]


def is_date(val: Optional[str]) -> bool:
    """
    Return True if `val` looks like a date string.

    Unlike the old llm_refiner.is_date, this rejects:
    - pure numeric strings ("12500")
    - currency strings ("₹5,000.00")
    - None / empty
    """
    if not val or not isinstance(val, str):
        return False
    val = val.strip()
    if not val:
        return False

    # Quick structural check — must contain a separator (-, /, ., or space+alpha)
    if not re.search(r"[/\-\.]", val) and not re.search(r"\d\s+[A-Za-z]", val):
        return False

    # Reject anything that looks like money
    if re.search(r"[₹$€£¥]", val):
        return False

    # Try parsing against known formats
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(val, fmt)
            # Sanity: year between 1990 and 2099
            if 1990 <= parsed.year <= 2099:
                return True
        except ValueError:
            continue

    return False


def normalize_date(val: Optional[str]) -> Optional[str]:
    """
    Attempt to normalise a date string to ISO format YYYY-MM-DD.
    Returns None if parsing fails.
    """
    if not is_date(val):
        return None
    val = val.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(val, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


# ============================================
# Amount / Currency Validators
# ============================================

# Matches monetary amounts with optional currency prefix and optional
# thousand separators.  Covers:
#   12500        ← plain integer
#   12,500       ← comma-separated
#   12,500.00    ← with decimals
#   ₹5000        ← rupee prefix, no comma
#   $1,234.56    ← dollar prefix
#   1,23,456.78  ← Indian numbering
_AMOUNT_RE = re.compile(
    r"^[₹$€£¥]?\s*\d[\d,]*(?:\.\d{1,2})?$"
)


def is_amount(val: Optional[str]) -> bool:
    """
    Return True if `val` looks like a monetary amount.

    Rejects:
    - date strings ("2024-01-15", "15/06/2024")
    - plain words
    - None / empty
    """
    if not val or not isinstance(val, str):
        return False
    val = val.strip()
    if not val:
        return False

    # Must contain at least one digit
    if not re.search(r"\d", val):
        return False

    # Reject strings with slashes (date separators) — "15/06/2024"
    if "/" in val:
        return False

    # Reject ISO-date-shaped strings explicitly: YYYY-MM-DD
    if _ISO_DATE_RE.match(val):
        return False

    # Reject if it looks like a date (named month etc.)
    if is_date(val):
        return False

    # Strip currency symbol + whitespace for character-level check
    cleaned = re.sub(r"[₹$€£¥,.\s]", "", val)
    if not cleaned.isdigit():
        return False

    return bool(_AMOUNT_RE.match(val))


def parse_amount(val: Optional[str]) -> Optional[float]:
    """
    Parse a monetary string into a float.
    Returns None if the string doesn't look like an amount.
    """
    if not val or not isinstance(val, str):
        return None
    cleaned = val.strip()
    # Remove currency symbols and whitespace
    cleaned = re.sub(r"[₹$€£¥\s]", "", cleaned)
    # Remove thousand separators (commas)
    cleaned = cleaned.replace(",", "")
    if not cleaned:
        return None
    try:
        result = float(cleaned)
        return result if result >= 0 else None
    except (ValueError, OverflowError):
        return None


# ============================================
# GSTIN Validator
# ============================================

# Indian GSTIN: 2-digit state code + 10-char PAN + entity code + check digit
# Last character (check digit) can be 0-9 or A-Z (alphanumeric)
_GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d][A-Z0-9]$")

# Valid state codes (01-37, plus special codes)
_VALID_STATE_CODES = {
    "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
    "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
    "21", "22", "23", "24", "25", "26", "27", "28", "29", "30",
    "31", "32", "33", "34", "35", "36", "37",
    "97",  # Other territory
}


def is_valid_gstin(val: Optional[str]) -> bool:
    """
    Validate an Indian GSTIN (Goods and Services Tax Identification Number).

    Checks:
    1. 15-character format
    2. Valid state code (first 2 digits)
    3. Structural regex match
    """
    if not val or not isinstance(val, str):
        return False
    val = val.strip().upper()
    if len(val) != 15:
        return False
    if val[:2] not in _VALID_STATE_CODES:
        return False
    return bool(_GSTIN_RE.match(val))


# ============================================
# Invoice Number Validator
# ============================================

def is_valid_invoice_number(val: Optional[str]) -> bool:
    """
    Basic structural validation for invoice numbers.

    Rejects:
    - None / empty / whitespace-only
    - Pure numbers shorter than 2 digits (likely OCR noise)
    - Strings longer than 50 chars (likely OCR garbage)
    """
    if not val or not isinstance(val, str):
        return False
    val = val.strip()
    if not val or len(val) > 50:
        return False
    # Must contain at least one alphanumeric character
    if not re.search(r"[A-Za-z0-9]", val):
        return False
    # Reject if it's just 1-2 digits (too ambiguous)
    if re.match(r"^\d{1,2}$", val):
        return False
    return True


# ============================================
# Cross-Field Consistency
# ============================================

def amounts_consistent(
    subtotal: Optional[float],
    tax: Optional[float],
    total: Optional[float],
    tolerance: float = 1.0,
) -> bool:
    """
    Check if subtotal + tax ≈ total (within tolerance).
    Returns True if consistent or if insufficient data to check.
    """
    if subtotal is None or tax is None or total is None:
        return True  # can't check — assume OK
    return abs((subtotal + tax) - total) <= tolerance


def tax_rate_plausible(
    subtotal: Optional[float],
    tax: Optional[float],
) -> bool:
    """
    Check if the implied tax rate is within a plausible range (0–50%).
    Indian GST rates are 0%, 5%, 12%, 18%, 28%.
    """
    if subtotal is None or tax is None or subtotal <= 0:
        return True  # can't check
    rate = (tax / subtotal) * 100
    return 0 <= rate <= 50
