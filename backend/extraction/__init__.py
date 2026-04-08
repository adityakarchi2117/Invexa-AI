"""
Extraction Module — handles OCR and field extraction from document images.

Sub-modules:
  - preprocessor: Image alignment, denoising, and thresholding (OpenCV)
  - ocr_engine: Dual-backend text extraction (EasyOCR + Tesseract)
  - field_extractor: Regex and rules-based structured data extraction
  - layoutlm_extractor: Zero-shot LayoutLM Document QA for spatial extraction
"""

from backend.extraction.preprocessor import ImagePreprocessor
from backend.extraction.ocr_engine import OCREngine
from backend.extraction.field_extractor import FieldExtractor
from backend.extraction.layoutlm_extractor import LayoutLMExtractor
from backend.extraction.llm_refiner import LLMRefiner

__all__ = ["ImagePreprocessor", "OCREngine", "FieldExtractor", "LayoutLMExtractor", "LLMRefiner"]
