"""
Document Builder — uses EasyOCR and image preprocessing for handwriting recognition,
reconstructs structural layout (headings, paragraphs, lists), and generates Markdown & JSON payloads.
"""

import logging
import numpy as np
from PIL import Image
from typing import Dict, Any, List

from src.ocr.ocr_engine import get_ocr_reader
from src.ocr.image_enhancement import preprocess_handwriting_image

logger = logging.getLogger("OCR_DocumentBuilder")


def build_document(image_path: str) -> Dict[str, Any]:
    """
    Reads an image or preprocessed PDF page, executes EasyOCR handwriting extraction,
    and structures the text into Markdown, line elements, and detailed document metrics.

    Args:
        image_path: Absolute path to the document image file.

    Returns:
        {
            "markdown": str,
            "raw_data": list[dict],
            "average_confidence": float,
            "word_count": int,
            "character_count": int,
            "line_count": int,
            "pages": int,
        }
    """
    try:
        image = Image.open(image_path)
    except Exception as e:
        logger.error(f"Failed to open image file {image_path}: {e}")
        return {
            "markdown": "❌ Error: Could not open the image file.",
            "raw_data": [],
            "average_confidence": 0.0,
            "word_count": 0,
            "character_count": 0,
            "line_count": 0,
            "pages": 0,
        }

    # Preprocess image for handwriting optimization
    try:
        processed_rgb = preprocess_handwriting_image(image)
    except Exception as prep_err:
        logger.warning(f"Preprocessing fallback to raw image: {prep_err}")
        if image.mode != "RGB":
            image = image.convert("RGB")
        processed_rgb = np.array(image)

    # EasyOCR Reader Singleton
    reader = get_ocr_reader()
    if reader is None:
        return {
            "markdown": "⚠️ OCR engine loading or dependencies missing.",
            "raw_data": [],
            "average_confidence": 0.0,
            "word_count": 0,
            "character_count": 0,
            "line_count": 0,
            "pages": 1,
        }

    try:
        raw_results = reader.readtext(
            processed_rgb, 
            detail=1, 
            paragraph=False,
            mag_ratio=2.0,           # Magnify image for better cursive/handwriting recognition
            contrast_ths=0.1,        # Sensitivity for contrast
            adjust_contrast=0.7,     # High contrast adjustment for faint strokes
            text_threshold=0.6,      # Lower threshold to catch faint handwriting
            link_threshold=0.4       # Help group cursive letters together
        )
    except Exception as e:
        logger.error(f"EasyOCR inference error: {e}")
        return {
            "markdown": f"❌ OCR Processing Error: {e}",
            "raw_data": [],
            "average_confidence": 0.0,
            "word_count": 0,
            "character_count": 0,
            "line_count": 0,
            "pages": 1,
        }

    if not raw_results:
        return {
            "markdown": "*(No handwritten or printed text detected in this document)*",
            "raw_data": [],
            "average_confidence": 0.0,
            "word_count": 0,
            "character_count": 0,
            "line_count": 0,
            "pages": 1,
        }

    # Sort results by vertical top position Y-coordinate, then horizontal X-coordinate
    def bbox_center_y(pts):
        ys = [p[1] for p in pts]
        return sum(ys) / len(ys)

    def bbox_min_x(pts):
        return min(p[0] for p in pts)

    # Sort lines into natural reading order
    raw_results.sort(key=lambda item: (bbox_center_y(item[0]) // 25, bbox_min_x(item[0])))

    document_elements = []
    markdown_lines = []
    confidences = []
    total_characters = 0
    total_words = 0

    for idx, (bbox_pts, text, conf) in enumerate(raw_results):
        clean_text = text.strip()
        if not clean_text:
            continue

        conf_float = float(conf)
        confidences.append(conf_float)
        
        # Bounding box as rectangle [x1, y1, x2, y2]
        xs = [int(p[0]) for p in bbox_pts]
        ys = [int(p[1]) for p in bbox_pts]
        rect_bbox = [min(xs), min(ys), max(xs), max(ys)]

        elem_type = "Text"
        if len(clean_text) < 50 and (clean_text.isupper() or clean_text.endswith(":")):
            elem_type = "Header"
            markdown_lines.append(f"## {clean_text}\n")
        elif clean_text.startswith(("-", "*", "•", "1.", "2.", "3.")):
            elem_type = "List"
            markdown_lines.append(f"{clean_text}\n")
        else:
            markdown_lines.append(f"{clean_text}\n")

        document_elements.append({
            "id": idx + 1,
            "type": elem_type,
            "text": clean_text,
            "confidence": round(conf_float, 4),
            "bbox": rect_bbox,
        })

        total_characters += len(clean_text)
        total_words += len(clean_text.split())

    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    markdown_output = "\n".join(markdown_lines)

    return {
        "markdown": markdown_output,
        "raw_data": document_elements,
        "average_confidence": round(avg_conf, 4),
        "word_count": total_words,
        "character_count": total_characters,
        "line_count": len(document_elements),
        "pages": 1,
    }
