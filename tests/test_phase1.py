"""
Test Suite — Phase 1 verification.

Tests for:
1. field_validators  (is_date, is_amount, is_valid_gstin, etc.)
2. auto_repair_amounts  (no hallucination)
3. duplicate_detector  (exact-match substring fix)
4. fraud_scorer  (normalized duplicate scoring)
5. llm_refiner  (is_amount/is_date through validators)
6. document_loader  (Unicode paths, image loading)
7. preprocessor  (deskew sanity)
"""

import sys
import os
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import numpy as np


# ============================================
# 1. Field Validators
# ============================================

class TestIsDate:
    """is_date must accept dates and reject amounts / garbage."""

    def test_iso_date(self):
        from backend.extraction.field_validators import is_date
        assert is_date("2024-01-15") is True

    def test_slash_date_dmy(self):
        from backend.extraction.field_validators import is_date
        assert is_date("15/06/2024") is True

    def test_slash_date_mdy(self):
        from backend.extraction.field_validators import is_date
        assert is_date("06/15/2024") is True

    def test_named_month(self):
        from backend.extraction.field_validators import is_date
        assert is_date("15 Jan 2024") is True

    def test_hyphen_date(self):
        from backend.extraction.field_validators import is_date
        assert is_date("15-06-2024") is True

    def test_rejects_amount(self):
        from backend.extraction.field_validators import is_date
        assert is_date("12,500.00") is False

    def test_rejects_currency_amount(self):
        from backend.extraction.field_validators import is_date
        assert is_date("₹5000") is False

    def test_rejects_plain_number(self):
        from backend.extraction.field_validators import is_date
        assert is_date("12500") is False

    def test_rejects_none(self):
        from backend.extraction.field_validators import is_date
        assert is_date(None) is False

    def test_rejects_empty(self):
        from backend.extraction.field_validators import is_date
        assert is_date("") is False


class TestIsAmount:
    """is_amount must accept monetary values and reject dates."""

    def test_plain_number(self):
        from backend.extraction.field_validators import is_amount
        assert is_amount("12500") is True

    def test_comma_separated(self):
        from backend.extraction.field_validators import is_amount
        assert is_amount("12,500.00") is True

    def test_currency_prefix(self):
        from backend.extraction.field_validators import is_amount
        assert is_amount("₹5000") is True

    def test_dollar_prefix(self):
        from backend.extraction.field_validators import is_amount
        assert is_amount("$1,234.56") is True

    def test_rejects_iso_date(self):
        """This was the original bug: is_amount('2024-01-15') returned True."""
        from backend.extraction.field_validators import is_amount
        assert is_amount("2024-01-15") is False

    def test_rejects_slash_date(self):
        from backend.extraction.field_validators import is_amount
        assert is_amount("15/06/2024") is False

    def test_rejects_none(self):
        from backend.extraction.field_validators import is_amount
        assert is_amount(None) is False

    def test_rejects_empty(self):
        from backend.extraction.field_validators import is_amount
        assert is_amount("") is False

    def test_rejects_words(self):
        from backend.extraction.field_validators import is_amount
        assert is_amount("hello world") is False


class TestGSTIN:
    """GSTIN validation."""

    def test_valid_gstin(self):
        from backend.extraction.field_validators import is_valid_gstin
        assert is_valid_gstin("29ABCDE1234F2Z5") is True

    def test_invalid_state_code(self):
        from backend.extraction.field_validators import is_valid_gstin
        assert is_valid_gstin("99ABCDE1234F2Z5") is False

    def test_too_short(self):
        from backend.extraction.field_validators import is_valid_gstin
        assert is_valid_gstin("29ABCDE") is False

    def test_none(self):
        from backend.extraction.field_validators import is_valid_gstin
        assert is_valid_gstin(None) is False


class TestAmountsConsistent:
    """Cross-field consistency checks."""

    def test_consistent(self):
        from backend.extraction.field_validators import amounts_consistent
        assert amounts_consistent(1000.0, 180.0, 1180.0) is True

    def test_inconsistent(self):
        from backend.extraction.field_validators import amounts_consistent
        assert amounts_consistent(1000.0, 180.0, 1500.0) is False

    def test_tolerance(self):
        from backend.extraction.field_validators import amounts_consistent
        assert amounts_consistent(1000.0, 180.0, 1180.50) is True

    def test_missing_data(self):
        from backend.extraction.field_validators import amounts_consistent
        assert amounts_consistent(None, 180.0, 1180.0) is True


class TestNormalizeDate:
    """Date normalization."""

    def test_dmy_slash(self):
        from backend.extraction.field_validators import normalize_date
        assert normalize_date("15/06/2024") == "2024-06-15"

    def test_iso_passthrough(self):
        from backend.extraction.field_validators import normalize_date
        assert normalize_date("2024-01-15") == "2024-01-15"

    def test_invalid_returns_none(self):
        from backend.extraction.field_validators import normalize_date
        assert normalize_date("not a date") is None


class TestParseAmount:
    """Amount parsing."""

    def test_plain(self):
        from backend.extraction.field_validators import parse_amount
        assert parse_amount("12500") == 12500.0

    def test_with_commas(self):
        from backend.extraction.field_validators import parse_amount
        assert parse_amount("12,500.00") == 12500.0

    def test_with_rupee(self):
        from backend.extraction.field_validators import parse_amount
        assert parse_amount("₹5000") == 5000.0

    def test_invalid(self):
        from backend.extraction.field_validators import parse_amount
        assert parse_amount("hello") is None


# ============================================
# 2. Auto-Repair Amounts (no hallucination)
# ============================================

class TestAutoRepairAmounts:
    """auto_repair_amounts must never fabricate CGST/SGST."""

    def test_no_hallucinated_tax_breakdown(self):
        """The original bug: if total=1180 and subtotal=1000, it would
        fabricate cgst=90, sgst=90. This must NOT happen."""
        from backend.extraction.field_extractor import FieldExtractor
        data = {
            "total_amount": 1180.0,
            "subtotal": 1000.0,
            "cgst": None,
            "sgst": None,
            "igst": None,
        }
        result = FieldExtractor.auto_repair_amounts(data)
        assert result.get("cgst") is None or result["cgst"] == 0
        assert result.get("sgst") is None or result["sgst"] == 0

    def test_infer_total_from_components(self):
        from backend.extraction.field_extractor import FieldExtractor
        data = {
            "subtotal": 1000.0,
            "cgst": 90.0,
            "sgst": 90.0,
            "igst": None,
            "total_amount": None,
        }
        result = FieldExtractor.auto_repair_amounts(data)
        assert result["total_amount"] == 1180.0

    def test_infer_subtotal_from_total_minus_tax(self):
        from backend.extraction.field_extractor import FieldExtractor
        data = {
            "total_amount": 1180.0,
            "subtotal": None,
            "cgst": 90.0,
            "sgst": 90.0,
            "igst": None,
        }
        result = FieldExtractor.auto_repair_amounts(data)
        assert result["subtotal"] == 1000.0


# ============================================
# 3. Duplicate Detector (exact match fix)
# ============================================

class TestDuplicateExactMatch:
    """_check_exact_match must use equality, not substring in."""

    def test_exact_match_no_prefix_collision(self):
        """INV-1 must NOT match against INV-10."""
        from backend.fraud_detection.duplicate_detector import DuplicateDetector
        detector = DuplicateDetector()
        detector._existing_fingerprints = [
            {"id": 1, "fingerprint": "Invoice: INV-10 | Vendor: Acme | Amount: 5000 | Date: 2024-01-15 | GST: N/A"},
            {"id": 2, "fingerprint": "Invoice: INV-100 | Vendor: Acme | Amount: 3000 | Date: 2024-02-15 | GST: N/A"},
        ]
        result = detector._check_exact_match({"invoice_number": "INV-1"})
        assert result is None, "INV-1 should NOT match INV-10 or INV-100"

    def test_true_exact_match(self):
        """INV-10 must match INV-10."""
        from backend.fraud_detection.duplicate_detector import DuplicateDetector
        detector = DuplicateDetector()
        detector._existing_fingerprints = [
            {"id": 1, "fingerprint": "Invoice: INV-10 | Vendor: Acme | Amount: 5000 | Date: 2024-01-15 | GST: N/A"},
        ]
        result = detector._check_exact_match({"invoice_number": "INV-10"})
        assert result is not None
        assert result["is_duplicate"] is True
        assert result["duplicate_of_id"] == 1

    def test_case_insensitive_match(self):
        """inv-10 should match INV-10."""
        from backend.fraud_detection.duplicate_detector import DuplicateDetector
        detector = DuplicateDetector()
        detector._existing_fingerprints = [
            {"id": 1, "fingerprint": "Invoice: INV-10 | Vendor: Acme | Amount: 5000 | Date: 2024-01-15 | GST: N/A"},
        ]
        result = detector._check_exact_match({"invoice_number": "inv-10"})
        assert result is not None


# ============================================
# 4. Fraud Scorer (score normalization)
# ============================================

class TestFraudScorerWeights:
    """Verify fraud score weights sum to 1.0 and duplicate is normalized."""

    def test_weights_sum_to_one(self):
        from backend.fraud_detection.fraud_scorer import FraudScorer
        total = sum(FraudScorer.WEIGHTS.values())
        assert abs(total - 1.0) < 0.01, f"Weights sum to {total}, expected 1.0"

    def test_duplicate_weight_not_excessive(self):
        from backend.fraud_detection.fraud_scorer import FraudScorer
        assert FraudScorer.WEIGHTS["duplicate"] <= 0.25


# ============================================
# 5. LLM Refiner (uses new validators)
# ============================================

class TestLLMRefinerValidation:
    """Verify llm_refiner now uses the fixed is_date/is_amount."""

    def test_iso_date_not_nulled(self):
        """The original bug: is_amount('2024-01-15') was True,
        causing the refiner to null every ISO date."""
        from backend.extraction.llm_refiner import is_amount, is_date
        assert is_amount("2024-01-15") is False
        assert is_date("2024-01-15") is True


# ============================================
# 6. Document Loader
# ============================================

class TestDocumentLoader:
    """Test document loading from various sources."""

    def test_load_numpy_array(self):
        from backend.extraction.document_loader import load_document
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        pages = load_document(img)
        assert len(pages) == 1
        assert pages[0].shape == (100, 200, 3)

    def test_load_pil_image(self):
        from PIL import Image
        from backend.extraction.document_loader import load_document
        pil_img = Image.new("RGB", (200, 100), color="white")
        pages = load_document(pil_img)
        assert len(pages) == 1
        assert pages[0].shape[:2] == (100, 200)

    def test_load_nonexistent_raises(self):
        from backend.extraction.document_loader import load_document
        with pytest.raises(FileNotFoundError):
            load_document("/nonexistent/file.png")

    def test_load_sample_invoice(self):
        """Smoke test: load an actual sample invoice if available."""
        from backend.extraction.document_loader import load_document
        sample = Path(__file__).parent.parent / "data" / "sample_invoices" / "invoice_000.png"
        if sample.exists():
            pages = load_document(str(sample))
            assert len(pages) == 1
            assert pages[0].shape[0] > 0
            assert pages[0].shape[1] > 0


# ============================================
# 7. Page Model
# ============================================

class TestPageModel:
    """Test canonical data structures."""

    def test_bbox_iou(self):
        from backend.extraction.page_model import BBox
        a = BBox(0, 0, 10, 10)
        b = BBox(5, 5, 10, 10)
        iou = a.iou(b)
        # Intersection = 5x5 = 25, Union = 100 + 100 - 25 = 175
        assert abs(iou - 25 / 175) < 0.01

    def test_bbox_from_easyocr(self):
        from backend.extraction.page_model import BBox
        polygon = [[10, 20], [110, 20], [110, 50], [10, 50]]
        bbox = BBox.from_easyocr(polygon)
        assert bbox.x == 10
        assert bbox.y == 20
        assert bbox.w == 100
        assert bbox.h == 30

    def test_field_result(self):
        from backend.extraction.page_model import FieldResult
        fr = FieldResult(value="INV-001", confidence=0.95, source="regex", page=1)
        assert fr.is_present is True
        d = fr.to_dict()
        assert d["value"] == "INV-001"
        assert d["confidence"] == 0.95

    def test_field_result_empty(self):
        from backend.extraction.page_model import FieldResult
        fr = FieldResult(value=None)
        assert fr.is_present is False

    def test_extraction_result_flat_dict(self):
        from backend.extraction.page_model import ExtractionResult, FieldResult
        er = ExtractionResult(
            invoice_number=FieldResult("INV-001", 0.9, "regex"),
            total_amount=FieldResult(1180.0, 0.85, "regex"),
        )
        flat = er.to_flat_dict()
        assert flat["invoice_number"] == "INV-001"
        assert flat["total_amount"] == 1180.0
        assert flat["extraction_confidence"] > 0


# ============================================
# 8. Config
# ============================================

class TestConfig:
    """Verify config fixes."""

    def test_api_host_not_0000(self):
        """API_HOST should default to 127.0.0.1, not 0.0.0.0."""
        import config
        # Only check default — user may have set 0.0.0.0 in .env
        if not os.getenv("API_HOST"):
            assert config.API_HOST == "127.0.0.1"

    def test_tesseract_cmd_is_string(self):
        import config
        assert isinstance(config.TESSERACT_CMD, str)
