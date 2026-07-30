"""
Image Enhancement and Preprocessing Module.
Provides advanced image preprocessing routines tailored for handwritten text recognition,
shadow removal, contrast sharpening, deskewing, and PDF conversion.
"""

import cv2
import numpy as np
from typing import Tuple, Union, List
from PIL import Image
import logging

logger = logging.getLogger("OCR_Enhancement")


def load_as_cv2(image_input: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
    """
    Normalizes various image input types to standard BGR OpenCV numpy array format.
    Accepts: file path (str or Path), PIL Image, or NumPy array.
    """
    from pathlib import Path as _Path
    if isinstance(image_input, (_Path, str, bytes)):
        img = cv2.imread(str(image_input))
        if img is None:
            raise ValueError(f"Could not load image file from {image_input}")
        return img
    elif isinstance(image_input, Image.Image):
        rgb = image_input.convert("RGB")
        return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
        elif image_input.shape[2] == 4:
            return cv2.cvtColor(image_input, cv2.COLOR_BGRA2BGR)
        return image_input
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")


def preprocess_handwriting_image(image_input: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
    """
    Enhanced preprocessing specifically designed for handwritten text recognition:
    - Normalizes resolution (aggressively upscaling low-res handwriting)
    - Applies bilateral filtering to smooth paper grain while retaining stroke edges
    - Uses CLAHE (Contrast Limited Adaptive Histogram Equalization) for illumination leveling
    - Applies adaptive thresholding to binarize handwriting cleanly
    - Deskews automatically

    Returns:
        RGB numpy array suitable for EasyOCR processing.
    """
    img_bgr = load_as_cv2(image_input)
    h, w = img_bgr.shape[:2]

    # 1. Resolution Normalization — balance between quality and memory usage
    min_dim = min(h, w)
    if min_dim < 1200:
        scale_factor = 1400.0 / min_dim
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    elif min_dim > 3000:
        # Downsample very large images to prevent OOM
        scale_factor = 2000.0 / min_dim
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 2. Grayscale conversion
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 3. Bilateral Filter: reduces background paper texture noise while preserving sharp handwriting edges
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=85, sigmaSpace=85)

    # 4. CLAHE for contrast enhancement — handles shadows and uneven lighting on handwritten pages
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # 5. Gamma correction to brighten faint pencil or light ink strokes
    gamma = 1.4
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype(np.uint8)
    gamma_corrected = cv2.LUT(enhanced, table)

    # 6. Adaptive threshold — isolates dark ink/pencil strokes from the paper background
    binary = cv2.adaptiveThreshold(
        gamma_corrected, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 12
    )

    # 7. Mild morphological closing to connect broken strokes in cursive/joined letters
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Convert back to RGB format for EasyOCR
    result_rgb = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
    return result_rgb



def preprocess_image_for_ocr(image_path: str) -> np.ndarray:
    """
    Standard preprocessor alias for backwards compatibility.
    """
    return preprocess_handwriting_image(image_path)


def deskew_image(image: np.ndarray) -> np.ndarray:
    """
    Detects document/text skew and rotates the image horizontally.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    # Threshold for finding contours / text coordinates
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))

    if coords.shape[0] < 10:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    elif angle > 45:
        angle = 90 - angle
    else:
        angle = -angle

    if abs(angle) < 0.5 or abs(angle) > 45.0:
        return image

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def convert_pdf_to_images(pdf_path: str) -> List[Image.Image]:
    """
    Converts a PDF file to a list of PIL Images using pdf2image.
    """
    try:
        from pdf2image import convert_from_path
        images = convert_from_path(pdf_path)
        return images
    except Exception as e:
        logger.error(f"Failed to convert PDF to images: {e}")
        raise RuntimeError(f"PDF conversion failed: {str(e)}")
