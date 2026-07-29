"""
Utility Functions for Image Validation, Data Handling, and File Operations.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Union, Tuple, Optional
import numpy as np
from PIL import Image

from config import config
from src.logger import get_logger

logger = get_logger("Utils")


def is_valid_image(file_path: Union[str, Path]) -> bool:
    """
    Check if a file exists, has a valid extension, and can be opened as a non-corrupted image.

    Args:
        file_path (Union[str, Path]): Path to image file.

    Returns:
        bool: True if image is valid and readable, False otherwise.
    """
    path = Path(file_path)
    if not path.is_file():
        return False

    extension = path.suffix.lower().lstrip(".")
    if extension not in config.ALLOWED_EXTENSIONS:
        return False

    try:
        with Image.open(path) as img:
            img.verify()  # Verify image integrity
        # Re-open after verify() as verify alters image state
        with Image.open(path) as img:
            img.load()
        return True
    except Exception as e:
        logger.warning(f"Corrupted or invalid image file ignored: {path} - Error: {e}")
        return False


def save_json(data: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """Save dictionary to JSON file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Saved JSON data to {path}")


def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Load dictionary from JSON file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_confidence(probability: float) -> Tuple[str, float]:
    """
    Convert sigmoid raw prediction output (0.0 to 1.0) to class prediction label and confidence percentage.

    Args:
        probability (float): Sigmoid probability output (higher value -> Dog).

    Returns:
        Tuple[str, float]: (Label ("Dog" or "Cat"), Confidence percentage float).
    """
    prob = float(probability)
    if prob >= 0.5:
        label = "Dog"
        confidence = prob * 100.0
    else:
        label = "Cat"
        confidence = (1.0 - prob) * 100.0
    return label, round(confidence, 2)


def check_gpu_availability() -> bool:
    """Check if TensorFlow can detect any physical GPU devices."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            logger.info(f"GPU Acceleration Active: {len(gpus)} GPU device(s) found.")
            for gpu in gpus:
                logger.info(f"  -> {gpu}")
            return True
        else:
            logger.info("No GPU detected. Running on CPU.")
            return False
    except Exception as e:
        logger.warning(f"GPU check error: {e}. Defaulting to CPU.")
        return False


def create_synthetic_dataset(num_per_class: int = 50) -> None:
    """
    Generates synthetic cat and dog placeholder images if the dataset directory is empty.
    Creates colored geometric patterns distinguishing synthetic cats (warm tones) and dogs (cool tones).

    Args:
        num_per_class (int): Number of synthetic images to generate per class.
    """
    config.ensure_directories()
    
    # Check if dataset already has images
    existing_train_cats = list((config.TRAIN_DIR / "cats").glob("*.*"))
    existing_train_dogs = list((config.TRAIN_DIR / "dogs").glob("*.*"))
    
    if len(existing_train_cats) > 0 and len(existing_train_dogs) > 0:
        logger.info("Dataset directories already contain images. Skipping synthetic creation.")
        return

    logger.info(f"Generating {num_per_class} synthetic sample images per class for immediate training & testing...")
    
    np.random.seed(config.RANDOM_SEED)

    for split, dir_map in [
        ("train", {"cats": config.TRAIN_DIR / "cats", "dogs": config.TRAIN_DIR / "dogs"}),
        ("validation", {"cats": config.VAL_DIR / "cats", "dogs": config.VAL_DIR / "dogs"}),
        ("test", {"cats": config.TEST_DIR / "cats", "dogs": config.TEST_DIR / "dogs"}),
    ]:
        n = num_per_class if split == "train" else max(10, num_per_class // 4)
        
        # Cats: Warm synthetic patterns (Red/Yellow hue variations)
        for i in range(n):
            img_data = np.zeros((150, 150, 3), dtype=np.uint8)
            img_data[:, :, 0] = np.random.randint(180, 255, (150, 150), dtype=np.uint8)  # R
            img_data[:, :, 1] = np.random.randint(50, 150, (150, 150), dtype=np.uint8)   # G
            img_data[:, :, 2] = np.random.randint(50, 100, (150, 150), dtype=np.uint8)   # B
            img = Image.fromarray(img_data)
            img.save(dir_map["cats"] / f"synth_cat_{split}_{i:03d}.jpg")

        # Dogs: Cool synthetic patterns (Blue/Cyan hue variations)
        for i in range(n):
            img_data = np.zeros((150, 150, 3), dtype=np.uint8)
            img_data[:, :, 0] = np.random.randint(20, 80, (150, 150), dtype=np.uint8)    # R
            img_data[:, :, 1] = np.random.randint(80, 180, (150, 150), dtype=np.uint8)   # G
            img_data[:, :, 2] = np.random.randint(180, 255, (150, 150), dtype=np.uint8)  # B
            img = Image.fromarray(img_data)
            img.save(dir_map["dogs"] / f"synth_dog_{split}_{i:03d}.jpg")

    logger.info("Synthetic dataset creation complete.")
