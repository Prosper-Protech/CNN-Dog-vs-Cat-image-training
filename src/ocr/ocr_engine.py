"""
OCR Engine using EasyOCR for real handwritten and printed text extraction.
Supports handwriting recognition, multi-line grouping, and detailed bounding box extraction.
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
from PIL import Image

from src.ocr.image_enhancement import preprocess_handwriting_image, load_as_cv2

logger = logging.getLogger("OCR")

_reader_instance: Optional[Any] = None


def get_ocr_reader():
    """
    Lazy loads the singleton EasyOCR Reader.
    Uses English model by default with CPU execution.
    """
    global _reader_instance
    if _reader_instance is not None:
        return _reader_instance

    try:
        import easyocr
        logger.info("Initializing EasyOCR Reader (English, CPU mode)...")
        _reader_instance = easyocr.Reader(['en'], gpu=False, quantize=False, verbose=False)
        logger.info("EasyOCR Reader initialized successfully.")
        return _reader_instance
    except Exception as e:
        logger.error(f"Failed to initialize EasyOCR reader: {e}")
        return None


def extract_text(image_input: Any, bbox: Optional[List[int]] = None) -> Dict[str, Any]:
    """
    Extracts text from an image or a specific cropped bounding box region.

    Args:
        image_input: Image path, PIL Image, or NumPy array.
        bbox: Optional [x1, y1, x2, y2] to crop before OCR.

    Returns:
        dict with 'text', 'confidence', 'word_count', and 'character_count'.
    """
    reader = get_ocr_reader()
    if reader is None:
        return {
            "text": "OCR Engine is initializing or EasyOCR is not available.",
            "confidence": 0.0,
            "word_count": 0,
            "character_count": 0,
        }

    try:
        # Preprocess input image for optimal handwriting / document OCR
        processed_img = preprocess_handwriting_image(image_input)

        if bbox:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = processed_img.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            target = processed_img[y1:y2, x1:x2]
            if target.size == 0:
                return {"text": "", "confidence": 0.0, "word_count": 0, "character_count": 0}
        else:
            target = processed_img

        results = reader.readtext(target, detail=1, paragraph=False)
        if not results:
            return {"text": "", "confidence": 0.0, "word_count": 0, "character_count": 0}

        lines = []
        confidences = []
        for (_, text, conf) in results:
            clean_text = text.strip()
            if clean_text:
                lines.append(clean_text)
                confidences.append(float(conf))

        full_text = "\n".join(lines)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        words = len(full_text.split())

        return {
            "text": full_text,
            "confidence": round(avg_conf, 4),
            "word_count": words,
            "character_count": len(full_text),
        }

    except Exception as e:
        logger.error(f"OCR inference exception: {e}")
        return {"text": f"Error during OCR extraction: {str(e)}", "confidence": 0.0, "word_count": 0, "character_count": 0}
