"""
Extraction Module — handles OCR and field extraction from document images.

Sub-modules:
  - preprocessor: Image alignment, denoising, thresholding, and multi-language detection (OpenCV)
  - ocr_engine: Dual-backend text extraction (EasyOCR + Tesseract)
  - field_extractor: LLM-assisted + regex-based structured data extraction with confidence scoring
  - layoutlm_extractor: Zero-shot LayoutLM Document QA for spatial extraction
  - llm_refiner: Hybrid LLM refinement with rule-based validation
"""

from backend.extraction.preprocessor import ImagePreprocessor
from backend.extraction.ocr_engine import OCREngine
from backend.extraction.field_extractor import FieldExtractor
from backend.extraction.layoutlm_extractor import LayoutLMExtractor
from backend.extraction.llm_refiner import LLMRefiner

__all__ = ["ImagePreprocessor", "OCREngine", "FieldExtractor", "LayoutLMExtractor", "LLMRefiner"]
