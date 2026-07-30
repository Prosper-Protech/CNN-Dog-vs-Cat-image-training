"""
Layout Detection Module.
Detects document layout blocks (headings, text lines, paragraphs) using OpenCV morphological operations,
contour analysis, and reading-order sorting.
"""

import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Any
import logging

logger = logging.getLogger("OCR_Layout")


def detect_layout(image: Image.Image) -> List[Dict[str, Any]]:
    """
    Detects document text blocks, headings, and lines using OpenCV contour analysis.
    Returns a list of layout blocks sorted in top-to-bottom reading order:
        [{"type": "Text"/"Title", "bbox": [x1, y1, x2, y2], "score": 1.0}, ...]
    """
    try:
        w, h = image.size
        img_np = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        # Otsu thresholding
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Morphological dilation to combine nearby text characters into blocks/lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9))
        dilated = cv2.dilate(thresh, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        blocks = []
        min_area = (w * h) * 0.0005  # Filter out microscopic noise dots

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < min_area:
                continue

            # Classify block type by size/aspect ratio heuristic
            is_heading = (bh > h * 0.04) and (bw < w * 0.8) and (y < h * 0.3)
            block_type = "Title" if is_heading else "Text"

            blocks.append({
                "type": block_type,
                "bbox": [x, y, x + bw, y + bh],
                "score": 0.95
            })

        # Sort blocks by vertical position Y-coordinate, then horizontal X-coordinate
        blocks.sort(key=lambda b: (b["bbox"][1] // 30, b["bbox"][0]))

        if not blocks:
            return [{"type": "Text", "bbox": [0, 0, w, h], "score": 1.0}]

        return blocks

    except Exception as e:
        logger.warning(f"Layout detection failed: {e}. Falling back to full page layout.")
        w, h = image.size
        return [{"type": "Text", "bbox": [0, 0, w, h], "score": 1.0}]
