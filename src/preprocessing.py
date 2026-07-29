"""
Image Preprocessing and Data Augmentation Pipeline.
"""

from typing import Tuple, Union
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, Sequential

from config import config
from src.logger import get_logger
from src.utils import is_valid_image

logger = get_logger("Preprocessing")


def build_data_augmentation() -> Sequential:
    """
    Build a TensorFlow Keras Sequential data augmentation pipeline.
    
    Includes:
    - Random horizontal flip
    - Random rotation
    - Random zoom
    - Random translation (width and height shifts)
    - Random contrast (brightness/contrast adjustment)
    
    Returns:
        Sequential: Keras Sequential model representing data augmentation layers.
    """
    data_augmentation = Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(config.AUG_ROTATION_FACTOR),
            layers.RandomZoom(config.AUG_ZOOM_FACTOR),
            layers.RandomTranslation(
                height_factor=config.AUG_HEIGHT_FACTOR,
                width_factor=config.AUG_WIDTH_FACTOR
            ),
            layers.RandomContrast(config.AUG_CONTRAST_FACTOR),
        ],
        name="data_augmentation"
    )
    return data_augmentation


def preprocess_image_for_inference(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    target_size: Tuple[int, int] = config.IMAGE_SIZE
) -> np.ndarray:
    """
    Preprocesses a single image for model inference.
    
    Steps:
    1. Load image if path string or Path object is given.
    2. Convert to RGB mode.
    3. Resize to target size (150x150).
    4. Convert to float32 NumPy array.
    5. Rescale pixel values to range [0, 1].
    6. Expand dimensions to shape (1, height, width, 3).

    Args:
        image_input (Union[str, Path, Image.Image, np.ndarray]): Input image path, PIL Image, or array.
        target_size (Tuple[int, int]): Desired (height, width) dimensions.

    Returns:
        np.ndarray: Preprocessed image tensor ready for model input, shape (1, H, W, C).
    """
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not is_valid_image(path):
            raise ValueError(f"Invalid or corrupted image file: {path}")
        img = Image.open(path)
    elif isinstance(image_input, Image.Image):
        img = image_input
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    # Ensure RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize image
    img = img.resize(target_size, Image.Resampling.BILINEAR)

    # Convert to array and normalize [0, 1]
    img_array = np.array(img, dtype=np.float32) / 255.0

    # Expand batch dimension (1, 150, 150, 3)
    tensor = np.expand_dims(img_array, axis=0)
    return tensor
