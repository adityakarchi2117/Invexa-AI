"""
Page Model — canonical data structures for OCR tokens, pages, and
extracted field results.

These models are the single source of truth for how OCR output flows
through the pipeline. Every extractor, validator, and downstream
consumer should speak in terms of these types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BBox:
    """Axis-aligned bounding box in pixel coordinates."""
    x: float
    y: float
    w: float
    h: float

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

    @property
    def area(self) -> float:
        return self.w * self.h

    def iou(self, other: BBox) -> float:
        """Intersection-over-Union with another bounding box."""
        ix = max(0, min(self.x2, other.x2) - max(self.x, other.x))
        iy = max(0, min(self.y2, other.y2) - max(self.y, other.y))
        inter = ix * iy
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    @classmethod
    def from_easyocr(cls, polygon: list) -> BBox:
        """Create from EasyOCR's [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] polygon."""
        xs = [pt[0] for pt in polygon]
        ys = [pt[1] for pt in polygon]
        x, y = min(xs), min(ys)
        return cls(x=x, y=y, w=max(xs) - x, h=max(ys) - y)

    @classmethod
    def from_tesseract(cls, data: dict) -> BBox:
        """Create from Tesseract's {x, y, w, h} or {left, top, width, height}."""
        return cls(
            x=float(data.get("x", data.get("left", 0))),
            y=float(data.get("y", data.get("top", 0))),
            w=float(data.get("w", data.get("width", 0))),
            h=float(data.get("h", data.get("height", 0))),
        )


@dataclass
class OCRToken:
    """A single word / text fragment recognised by OCR."""
    text: str
    confidence: float
    bbox: BBox
    page: int = 1

    @property
    def center_y(self) -> float:
        return self.bbox.y + self.bbox.h / 2


@dataclass
class OCRPage:
    """All tokens from a single page, plus the page image dimensions."""
    page_number: int
    width: int
    height: int
    tokens: list[OCRToken] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Reconstruct page text from tokens (simple left-to-right, top-to-bottom)."""
        if not self.tokens:
            return ""
        sorted_tokens = sorted(self.tokens, key=lambda t: (t.bbox.y, t.bbox.x))
        lines: list[list[OCRToken]] = []
        current_line: list[OCRToken] = []
        prev_y: float | None = None
        threshold = 12.0  # pixels — same-line tolerance

        for token in sorted_tokens:
            cy = token.center_y
            if prev_y is None or abs(cy - prev_y) <= threshold:
                current_line.append(token)
            else:
                lines.append(sorted(current_line, key=lambda t: t.bbox.x))
                current_line = [token]
            prev_y = cy
        if current_line:
            lines.append(sorted(current_line, key=lambda t: t.bbox.x))

        return "\n".join(
            " ".join(t.text for t in line) for line in lines
        )

    @property
    def avg_confidence(self) -> float:
        if not self.tokens:
            return 0.0
        return sum(t.confidence for t in self.tokens) / len(self.tokens)


@dataclass
class OCRDocument:
    """Multi-page OCR result."""
    pages: list[OCRPage] = field(default_factory=list)
    source_path: str = ""

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.full_text for p in self.pages)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def all_tokens(self) -> list[OCRToken]:
        return [t for p in self.pages for t in p.tokens]

    @property
    def avg_confidence(self) -> float:
        confs = [t.confidence for t in self.all_tokens]
        return sum(confs) / len(confs) if confs else 0.0


@dataclass
class FieldResult:
    """
    A single extracted field with provenance metadata.

    Every field in the extraction output should be wrapped in this
    so downstream consumers know *how* the value was obtained and
    how much to trust it.
    """
    value: Any
    confidence: float = 0.0
    source: str = "unknown"       # "regex", "llm", "heuristic", "inferred"
    page: int | None = None       # which page the value was found on
    bbox: BBox | None = None      # bounding box of the source text (if available)
    raw_text: str = ""            # the original OCR text that produced this value

    @property
    def is_present(self) -> bool:
        return self.value is not None

    def to_dict(self) -> dict:
        result = {
            "value": self.value,
            "confidence": round(self.confidence, 4),
            "source": self.source,
        }
        if self.page is not None:
            result["page"] = self.page
        if self.bbox is not None:
            result["bbox"] = {"x": self.bbox.x, "y": self.bbox.y,
                              "w": self.bbox.w, "h": self.bbox.h}
        return result


@dataclass
class ExtractionResult:
    """
    Complete extraction output with per-field metadata.

    This replaces the flat dict currently returned by FieldExtractor.
    """
    invoice_number: FieldResult = field(default_factory=lambda: FieldResult(None))
    invoice_date: FieldResult = field(default_factory=lambda: FieldResult(None))
    due_date: FieldResult = field(default_factory=lambda: FieldResult(None))
    vendor_name: FieldResult = field(default_factory=lambda: FieldResult(None))
    gst_number: FieldResult = field(default_factory=lambda: FieldResult(None))
    total_amount: FieldResult = field(default_factory=lambda: FieldResult(None))
    subtotal: FieldResult = field(default_factory=lambda: FieldResult(None))
    tax_amount: FieldResult = field(default_factory=lambda: FieldResult(None))
    cgst: FieldResult = field(default_factory=lambda: FieldResult(None))
    sgst: FieldResult = field(default_factory=lambda: FieldResult(None))
    igst: FieldResult = field(default_factory=lambda: FieldResult(None))
    currency: FieldResult = field(default_factory=lambda: FieldResult("INR"))
    line_items: list[dict] = field(default_factory=list)
    extraction_method: str = "none"

    @property
    def overall_confidence(self) -> float:
        """Average confidence of non-null critical fields."""
        critical = [
            self.invoice_number, self.invoice_date,
            self.vendor_name, self.total_amount, self.gst_number,
        ]
        present = [f.confidence for f in critical if f.is_present]
        return sum(present) / len(present) if present else 0.0

    def to_flat_dict(self) -> dict:
        """Backward-compatible flat dict for existing consumers."""
        return {
            "invoice_number": self.invoice_number.value,
            "invoice_date": self.invoice_date.value,
            "due_date": self.due_date.value,
            "vendor_name": self.vendor_name.value,
            "gst_number": self.gst_number.value,
            "total_amount": self.total_amount.value,
            "subtotal": self.subtotal.value,
            "tax_amount": self.tax_amount.value,
            "cgst": self.cgst.value,
            "sgst": self.sgst.value,
            "igst": self.igst.value,
            "currency": self.currency.value,
            "line_items": self.line_items,
            "extraction_confidence": round(self.overall_confidence, 3),
            "extraction_method": self.extraction_method,
        }

    def to_rich_dict(self) -> dict:
        """Full output with per-field provenance metadata."""
        fields = {}
        for name in [
            "invoice_number", "invoice_date", "due_date", "vendor_name",
            "gst_number", "total_amount", "subtotal", "tax_amount",
            "cgst", "sgst", "igst", "currency",
        ]:
            fr: FieldResult = getattr(self, name)
            fields[name] = fr.to_dict()
        fields["line_items"] = self.line_items
        fields["extraction_method"] = self.extraction_method
        fields["overall_confidence"] = round(self.overall_confidence, 3)
        return fields
