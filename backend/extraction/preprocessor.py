"""
Image Preprocessor — denoising, binarisation, deskew, and resizing
to improve OCR accuracy on scanned invoices.
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, List
from loguru import logger


# ============================
# Multi-Language OCR Support
# ============================

SUPPORTED_LANGS = {
    "hindi": ["hi", "en"],
    "tamil": ["ta", "en"],
    "telugu": ["te", "en"],
    "kannada": ["kn", "en"],
    "malayalam": ["ml", "en"],
    "bengali": ["bn", "en"],
    "marathi": ["mr", "en"],
    "gujarati": ["gu", "en"],
    "default": ["en"],
}


def detect_language_hint(text_sample: str = "") -> List[str]:
    """
    Detect language hint for EasyOCR from a text sample.
    Returns a list of language codes to pass to EasyOCR reader.
    Falls back to English-only if detection fails.
    """
    if not text_sample:
        return SUPPORTED_LANGS["default"]

    # Simple heuristic: check for Unicode ranges of Indian scripts
    devanagari = any('\u0900' <= ch <= '\u097F' for ch in text_sample)
    tamil_chars = any('\u0B80' <= ch <= '\u0BFF' for ch in text_sample)
    telugu_chars = any('\u0C00' <= ch <= '\u0C7F' for ch in text_sample)
    bengali_chars = any('\u0980' <= ch <= '\u09FF' for ch in text_sample)
    gujarati_chars = any('\u0A80' <= ch <= '\u0AFF' for ch in text_sample)
    kannada_chars = any('\u0C80' <= ch <= '\u0CFF' for ch in text_sample)

    if devanagari:
        return SUPPORTED_LANGS["hindi"]
    if tamil_chars:
        return SUPPORTED_LANGS["tamil"]
    if telugu_chars:
        return SUPPORTED_LANGS["telugu"]
    if bengali_chars:
        return SUPPORTED_LANGS["bengali"]
    if gujarati_chars:
        return SUPPORTED_LANGS["gujarati"]
    if kannada_chars:
        return SUPPORTED_LANGS["kannada"]

    return SUPPORTED_LANGS["default"]


class ImagePreprocessor:
    """
    Applies a sequence of image transformations to optimise
    scanned / photographed invoices for OCR extraction.
    """

    @staticmethod
    def load_image(source: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Load an image from various source types into a NumPy array (BGR).
        
        Args:
            source: File path string, Path object, NumPy array, or PIL Image.
            
        Returns:
            NumPy array in BGR colour space (OpenCV default).
        """
        if isinstance(source, np.ndarray):
            return source
        if isinstance(source, Image.Image):
            return cv2.cvtColor(np.array(source), cv2.COLOR_RGB2BGR)
        # Use Unicode-safe loading
        from backend.extraction.document_loader import _imread_unicode
        return _imread_unicode(str(source))

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convert BGR image to grayscale."""
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def denoise(image: np.ndarray, strength: int = 10) -> np.ndarray:
        """
        Apply Non-Local Means Denoising.
        Works on both grayscale and colour images.
        """
        if len(image.shape) == 2:
            return cv2.fastNlMeansDenoising(image, None, strength, 7, 21)
        return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)

    @staticmethod
    def binarize(image: np.ndarray, block_size: int = 15, c: int = 8) -> np.ndarray:
        """
        Adaptive threshold binarisation for text images.
        Handles uneven lighting better than global thresholding.
        """
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size, c,
        )

    @staticmethod
    def deskew(image: np.ndarray) -> np.ndarray:
        """
        Correct skew by detecting dominant text orientation.
        Uses the minimum-area rotated rectangle of non-zero pixels.

        Note: np.where returns (row, col) = (y, x), but minAreaRect
        expects (x, y) points.  We flip the columns before passing.
        """
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Invert so text is white (non-zero)
        inverted = cv2.bitwise_not(gray)
        coords = np.column_stack(np.where(inverted > 0))
        
        if len(coords) < 50:
            logger.warning("Too few text pixels to deskew — returning original.")
            return image

        # np.where gives (row, col) = (y, x); minAreaRect wants (x, y)
        coords_xy = np.flip(coords, axis=1)
        angle = cv2.minAreaRect(coords_xy)[-1]
        
        # Normalize angle
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        # Skip negligible skew (< 0.5°) and refuse large angles (> 15°)
        if abs(angle) < 0.5:
            return image
        if abs(angle) > 15:
            return image

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, rotation_matrix, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        logger.debug(f"Deskewed image by {angle:.2f}°")
        return rotated

    @staticmethod
    def resize(image: np.ndarray, target_width: int = 2000) -> np.ndarray:
        """
        Resize image to a target width while preserving aspect ratio.
        Upscaling improves OCR on small / low-DPI documents.
        """
        h, w = image.shape[:2]
        if w >= target_width:
            return image
        scale = target_width / w
        new_dim = (target_width, int(h * scale))
        return cv2.resize(image, new_dim, interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def sharpen(image: np.ndarray) -> np.ndarray:
        """Apply unsharp-mask sharpening to improve edge definition."""
        blurred = cv2.GaussianBlur(image, (0, 0), 3)
        return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

    def preprocess(
        self,
        source: Union[str, Path, np.ndarray, Image.Image],
        do_denoise: bool = True,
        do_deskew: bool = True,
        do_binarize: bool = False,
        target_width: int = 2000,
    ) -> np.ndarray:
        """
        Run the full preprocessing pipeline.
        
        Args:
            source:       Image source (path, array, or PIL Image).
            do_denoise:   Apply denoising.
            do_deskew:    Apply skew correction.
            do_binarize:  Apply adaptive thresholding.
            target_width: Target width for resize.
            
        Returns:
            Preprocessed grayscale NumPy array ready for OCR.
        """
        img = self.load_image(source)
        logger.info(f"Loaded image: {img.shape}")

        # Resize first for better downstream processing
        img = self.resize(img, target_width)

        if do_denoise:
            img = self.denoise(img)

        # Convert to grayscale
        img = self.to_grayscale(img)

        if do_deskew:
            img = self.deskew(img)

        # Sharpen
        img = self.sharpen(img)

        if do_binarize:
            img = self.binarize(img)

        logger.info(f"Preprocessing complete: {img.shape}")
        return img

    def preprocess_to_pil(self, source, **kwargs) -> Image.Image:
        """Preprocess and return as a PIL Image (for EasyOCR / Transformers)."""
        arr = self.preprocess(source, **kwargs)
        if len(arr.shape) == 2:
            return Image.fromarray(arr)
        return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
