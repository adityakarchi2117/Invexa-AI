"""
LayoutLM Extractor — uses a pre-trained LayoutLM Document QA model
to extract fields directly from invoice images using natural language queries.

This provides an ML-based alternative to the regex FieldExtractor,
leveraging both text and spatial layout information.
"""

import os
from typing import Dict, Any, Optional
from loguru import logger
from PIL import Image
import numpy as np
import cv2

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("Transformers not installed — LayoutLM disabled.")


class LayoutLMExtractor:
    """
    Uses impira/layoutlm-document-qa for zero-shot field extraction.
    """

    MODEL_NAME = "impira/layoutlm-document-qa"

    # Define the questions to ask for each field
    QUERIES = {
        "invoice_number": "What is the invoice number?",
        "vendor_name": "What is the vendor name or company name?",
        "invoice_date": "What is the date of the invoice?",
        "total_amount": "What is the total amount?",
        "tax_amount": "What is the tax amount or GST amount?",
        "subtotal": "What is the subtotal amount?",
        "gst_number": "What is the GSTIN or GST number?",
    }

    def __init__(self):
        self._pipe = None
        self.is_loaded = False

    def load(self):
        """Lazy load the LayoutLM pipeline."""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library is required for LayoutLM.")
        
        if not self.is_loaded:
            logger.info(f"Loading LayoutLM Document QA model: {self.MODEL_NAME}")
            try:
                # Specify device=0 if GPU is available, else cpu
                import torch
                device = 0 if torch.cuda.is_available() else -1
                self._pipe = pipeline(
                    "document-question-answering",
                    model=self.MODEL_NAME,
                    device=device
                )
                self.is_loaded = True
                logger.info("LayoutLM model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load LayoutLM: {e}")
                self.is_loaded = False

    def _prepare_image(self, image_input: Any) -> Image.Image:
        """Convert various image formats to PIL Image for LayoutLM."""
        if isinstance(image_input, Image.Image):
            return image_input.convert("RGB")
        elif isinstance(image_input, str) and os.path.exists(image_input):
            return Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            # Convert OpenCV (BGR/GRAY) to PIL RGB
            if len(image_input.shape) == 2:
                img_rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
            elif len(image_input.shape) == 3 and image_input.shape[2] == 3:
                img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
            elif len(image_input.shape) == 3 and image_input.shape[2] == 4:
                img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGRA2RGB)
            else:
                img_rgb = image_input
            return Image.fromarray(img_rgb)
        else:
            raise ValueError(f"Unsupported image type: {type(image_input)}")

    def _clean_numeric(self, text: str) -> Optional[float]:
        """Convert extracted text to float."""
        if not text:
            return None
        import re
        # Remove currency symbols and formatting
        cleaned = re.sub(r'[^\d.]', '', text.replace(',', ''))
        try:
            return float(cleaned)
        except ValueError:
            return None

    def extract(self, image: Any) -> Dict[str, Any]:
        """
        Extract fields from an invoice image using Document QA.
        
        Args:
            image: PIL Image, OpenCV ndarray, or file path.
            
        Returns:
            Dictionary mapping fields to their extracted values and confidences.
        """
        if not self.is_loaded:
            self.load()

        if not self.is_loaded or self._pipe is None:
            return {}

        pil_image = self._prepare_image(image)
        
        extracted_data = {}
        confidences = {}

        for field, question in self.QUERIES.items():
            try:
                result = self._pipe(pil_image, question)
                # handle pipeline list vs dict return
                if isinstance(result, list) and len(result) > 0:
                    best_ans = result[0]
                elif isinstance(result, dict):
                    best_ans = result
                else:
                    best_ans = None

                if best_ans and "answer" in best_ans:
                    ans_text = best_ans["answer"].strip()
                    conf = best_ans.get("score", 0.0)

                    # Only accept high-ish confidence
                    if conf > 0.1:
                        if field in ["total_amount", "tax_amount", "subtotal"]:
                            val = self._clean_numeric(ans_text)
                            if val is not None:
                                extracted_data[field] = val
                                confidences[field] = conf
                        else:
                            extracted_data[field] = ans_text
                            confidences[field] = conf

            except Exception as e:
                logger.warning(f"LayoutLM extraction failed for {field}: {e}")

        # Post-process missing amounts if we have 2 of 3
        sub = extracted_data.get("subtotal")
        tax = extracted_data.get("tax_amount")
        tot = extracted_data.get("total_amount")

        if tot and sub and not tax:
            extracted_data["tax_amount"] = round(tot - sub, 2)
            confidences["tax_amount"] = min(confidences.get("total_amount", 0.5), confidences.get("subtotal", 0.5))
        elif tot and tax and not sub:
            extracted_data["subtotal"] = round(tot - tax, 2)
            confidences["subtotal"] = min(confidences.get("total_amount", 0.5), confidences.get("tax_amount", 0.5))
        elif sub and tax and not tot:
            extracted_data["total_amount"] = round(sub + tax, 2)
            confidences["total_amount"] = min(confidences.get("subtotal", 0.5), confidences.get("tax_amount", 0.5))

        logger.info(f"LayoutLM extracted fields: {list(extracted_data.keys())}")

        return {
            **extracted_data,
            "field_confidences": confidences,
            "extraction_method": "layoutlm"
        }
