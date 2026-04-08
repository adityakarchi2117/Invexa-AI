"""
OCR Engine — wraps Tesseract and EasyOCR to extract raw text
from preprocessed invoice images.

The engine tries EasyOCR first (better for diverse fonts and
languages), falling back to Tesseract when EasyOCR is unavailable.
"""

import os
import shutil
from typing import Optional, List, Dict, Tuple
import numpy as np
import cv2
from PIL import Image
from loguru import logger
import config


class OCREngine:
    """
    Unified OCR interface supporting both EasyOCR and Tesseract.
    
    Usage:
        engine = OCREngine()
        text, confidence = engine.extract_text(preprocessed_image)
    """

    def __init__(self, prefer: str = "easyocr"):
        """
        Args:
            prefer: Preferred OCR backend — 'easyocr' or 'tesseract'.
        """
        self.prefer = prefer
        self._easyocr_reader = None
        self._tesseract_available = False
        self._tesseract_cmd = None

        # Check Tesseract availability
        try:
            import pytesseract
            if os.path.exists(config.TESSERACT_CMD):
                self._tesseract_cmd = config.TESSERACT_CMD
            else:
                self._tesseract_cmd = shutil.which("tesseract")

            if self._tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd
            pytesseract.get_tesseract_version()
            self._tesseract_available = True
            logger.info("Tesseract OCR is available.")
        except Exception:
            logger.warning("Tesseract OCR is not available.")

    def _get_easyocr_reader(self):
        """Lazy-load the EasyOCR reader (heavy import)."""
        if self._easyocr_reader is None:
            try:
                import easyocr
                self._easyocr_reader = easyocr.Reader(
                    ["en"], gpu=False, verbose=False
                )
                logger.info("EasyOCR reader loaded.")
            except ImportError:
                logger.warning("EasyOCR is not installed.")
                self._easyocr_reader = False  # sentinel: tried and failed
        return self._easyocr_reader if self._easyocr_reader is not False else None

    @staticmethod
    def _ensure_3channel(image: np.ndarray) -> np.ndarray:
        if image is None:
            return image
        if len(image.shape) == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if len(image.shape) == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    @staticmethod
    def _resize_for_ocr(image: np.ndarray, max_side: int = 1400) -> np.ndarray:
        """Downscale very large images to keep CPU OCR latency bounded."""
        if image is None:
            return image
        h, w = image.shape[:2]
        longest = max(h, w)
        if longest <= max_side:
            return image

        scale = max_side / float(longest)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _candidate_variants(image: np.ndarray) -> List[np.ndarray]:
        """Create a small set of OCR-friendly image variants."""
        variants: List[np.ndarray] = []
        if image is None:
            return variants

        base = OCREngine._resize_for_ocr(image)
        variants.append(base)

        if len(base.shape) == 3:
            gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        else:
            gray = base

        variants.append(gray)

        # Thresholded variant can rescue low-contrast scans.
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(thresh)

        # Remove duplicates while preserving order.
        unique: List[np.ndarray] = []
        seen = set()
        for variant in variants:
            key = (variant.shape, variant.dtype.str, variant.tobytes()[:256])
            if key not in seen:
                seen.add(key)
                unique.append(variant)
        return unique

    @staticmethod
    def _result_score(text: str, confidence: float, detections: List[Dict]) -> float:
        """Score OCR results by usable text, confidence, and line/word density."""
        clean_text = (text or "").strip()
        if not clean_text:
            return 0.0
        token_count = len([tok for tok in clean_text.split() if tok.strip()])
        return (len(clean_text) * 0.3) + (confidence * 50.0) + (min(token_count, 100) * 1.5) + (len(detections) * 0.5)

    @staticmethod
    def _group_text_lines(items: List[Dict], y_threshold: Optional[float] = None) -> str:
        """Group OCR items into visual lines so downstream parsers can use label context."""
        if not items:
            return ""

        def _bbox_position(bbox) -> Tuple[float, float, float]:
            """Return (x, y, h) for either EasyOCR polygon bboxes or tesseract dict bboxes."""
            if isinstance(bbox, dict):
                x = float(bbox.get("x", 0))
                y = float(bbox.get("y", 0))
                h = float(bbox.get("h", 0))
                return x, y, h
            if isinstance(bbox, list) and bbox:
                xs = [pt[0] for pt in bbox if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                ys = [pt[1] for pt in bbox if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                if xs and ys:
                    return float(min(xs)), float(min(ys)), float(max(ys) - min(ys))
            return 0.0, 0.0, 0.0

        # Determine a sensible tolerance from the median text height when possible.
        if y_threshold is None:
            heights = []
            for item in items:
                _, _, h = _bbox_position(item.get("bbox"))
                if h:
                    heights.append(h)
            if heights:
                y_threshold = max(8.0, float(np.median(heights)) * 0.6)
            else:
                y_threshold = 12.0

        ordered = sorted(
            items,
            key=lambda item: (
                _bbox_position(item.get("bbox"))[1],
                _bbox_position(item.get("bbox"))[0],
            ),
        )

        lines: List[List[Dict]] = []
        current_line: List[Dict] = []
        current_y: Optional[float] = None

        for item in ordered:
            bbox = item.get("bbox", {})
            x_pos, y_pos, h_pos = _bbox_position(bbox)
            center_y = y_pos + (h_pos / 2.0)

            if current_y is None or abs(center_y - current_y) <= y_threshold:
                current_line.append({**item, "_x_pos": x_pos, "_center_y": center_y})
                current_y = center_y if current_y is None else (current_y * 0.7 + center_y * 0.3)
            else:
                lines.append(sorted(current_line, key=lambda token: token.get("_x_pos", 0)))
                current_line = [{**item, "_x_pos": x_pos, "_center_y": center_y}]
                current_y = center_y

        if current_line:
            lines.append(sorted(current_line, key=lambda token: token.get("_x_pos", 0)))

        return "\n".join(
            " ".join(token.get("text", "").strip() for token in line if token.get("text", "").strip())
            for line in lines
            if any(token.get("text", "").strip() for token in line)
        )

    # ===========================================
    # EasyOCR Backend
    # ===========================================

    def _extract_easyocr(
        self, image: np.ndarray
    ) -> Tuple[str, float, List[Dict]]:
        """
        Run EasyOCR on the image.
        
        Returns:
            (full_text, average_confidence, raw_detections)
        """
        reader = self._get_easyocr_reader()
        if reader is None:
            raise RuntimeError("EasyOCR is not available.")

        image = self._ensure_3channel(image)

        results = reader.readtext(image, detail=1)  # [(bbox, text, conf)]
        
        texts = []
        confidences = []
        detections = []
        
        for bbox, text, conf in results:
            texts.append(text)
            confidences.append(conf)
            detections.append({
                "text": text,
                "confidence": round(conf, 4),
                "bbox": bbox,
            })

        line_text = self._group_text_lines(detections)
        full_text = line_text if line_text.strip() else " ".join(texts)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return full_text, avg_conf, detections

    # ===========================================
    # Tesseract Backend
    # ===========================================

    def _extract_tesseract(
        self, image: np.ndarray
    ) -> Tuple[str, float, List[Dict]]:
        """
        Run Tesseract OCR on the image.
        
        Returns:
            (full_text, average_confidence, word-level details)
        """
        import pytesseract
        if self._tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Get word-level data
        data = pytesseract.image_to_data(
            image, output_type=pytesseract.Output.DICT,
            config="--oem 3 --psm 6",
        )

        texts = []
        confidences = []
        detections = []

        for i in range(len(data["text"])):
            text = data["text"][i].strip()
            conf = int(data["conf"][i])
            if text and conf > 0:
                texts.append(text)
                confidences.append(conf / 100.0)
                detections.append({
                    "text": text,
                    "confidence": round(conf / 100.0, 4),
                    "bbox": {
                        "x": data["left"][i],
                        "y": data["top"][i],
                        "w": data["width"][i],
                        "h": data["height"][i],
                    },
                })

        line_text = self._group_text_lines(detections)
        full_text = line_text if line_text.strip() else " ".join(texts)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

        # Also grab the clean text from image_to_string, which usually preserves line breaks better.
        clean_text = pytesseract.image_to_string(
            image, config="--oem 3 --psm 6"
        ).strip()
        
        # Prefer whichever version preserves more useful structure.
        if clean_text and (clean_text.count("\n") >= full_text.count("\n") or len(clean_text) > len(full_text)):
            full_text = clean_text

        return full_text, avg_conf, detections

    # ===========================================
    # Public Interface
    # ===========================================

    def extract_text(
        self,
        image: np.ndarray,
        backend: Optional[str] = None,
    ) -> Tuple[str, float, List[Dict]]:
        """
        Extract text from a preprocessed image.
        
        Args:
            image:   Preprocessed image as NumPy array.
            backend: Override preferred backend ('easyocr' or 'tesseract').
            
        Returns:
            Tuple of (full_text, avg_confidence, detections).
        """
        backend = backend or self.prefer

        attempts = []
        variants = self._candidate_variants(image)
        fallback_backend = "tesseract" if backend == "easyocr" else "easyocr"

        # First pass: preferred backend only, with early exit when quality is already high.
        for variant in variants:
            try:
                if backend == "easyocr":
                    if self._get_easyocr_reader() is None:
                        continue
                    result = self._extract_easyocr(variant)
                else:
                    if not self._tesseract_available:
                        continue
                    result = self._extract_tesseract(variant)

                text, confidence, detections = result
                score = self._result_score(text, confidence, detections)
                attempts.append((score, text, confidence, detections, backend))

                # Early return: avoids expensive extra passes once we already have a strong OCR output.
                if text and confidence >= 0.72 and len(text) >= 700:
                    logger.info(
                        f"OCR early-return using {backend}: score={score:.2f}, confidence={confidence:.3f}, text_len={len(text)}"
                    )
                    return text, confidence, detections

            except Exception as e:
                logger.debug(f"OCR attempt failed using {backend}: {e}")

        # Second pass: fallback backend only if preferred backend failed to produce usable text.
        best_preferred_score = max((item[0] for item in attempts), default=0.0)
        should_try_fallback = best_preferred_score < 120.0
        if should_try_fallback:
            for variant in variants[:2]:
                try:
                    if fallback_backend == "easyocr":
                        if self._get_easyocr_reader() is None:
                            continue
                        result = self._extract_easyocr(variant)
                    else:
                        if not self._tesseract_available:
                            continue
                        result = self._extract_tesseract(variant)

                    text, confidence, detections = result
                    score = self._result_score(text, confidence, detections)
                    attempts.append((score, text, confidence, detections, fallback_backend))
                except Exception as e:
                    logger.debug(f"OCR attempt failed using {fallback_backend}: {e}")

        if attempts:
            attempts.sort(key=lambda item: item[0], reverse=True)
            best = attempts[0]
            if best[1].strip():
                logger.info(
                    f"OCR selected {best[4]} result with score={best[0]:.2f}, confidence={best[2]:.3f}, text_len={len(best[1])}"
                )
                return best[1], best[2], best[3]

        logger.error("All OCR backends failed or returned empty text.")
        return "", 0.0, []

    def extract_text_from_file(
        self, file_path: str, backend: Optional[str] = None
    ) -> Tuple[str, float, List[Dict]]:
        """Convenience: load file → extract text."""
        from backend.extraction.preprocessor import ImagePreprocessor
        
        preprocessor = ImagePreprocessor()
        processed = preprocessor.preprocess(file_path)
        return self.extract_text(processed, backend)
