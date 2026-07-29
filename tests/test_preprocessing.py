"""
Unit Tests for Image Preprocessing and Augmentation Pipeline.
"""

import pytest
import numpy as np
from PIL import Image
from src.preprocessing import preprocess_image_for_inference, build_data_augmentation
from config import config


def test_preprocess_image_from_pil():
    # Create dummy 200x200 RGB image
    img = Image.new("RGB", (200, 200), color=(128, 64, 32))
    tensor = preprocess_image_for_inference(img)

    assert isinstance(tensor, np.ndarray)
    assert tensor.shape == (1, config.IMAGE_SIZE[0], config.IMAGE_SIZE[1], 3)
    assert tensor.dtype == np.float32
    assert 0.0 <= tensor.min() <= 1.0
    assert 0.0 <= tensor.max() <= 1.0


def test_preprocess_image_grayscale_conversion():
    # Create dummy grayscale L mode image
    img = Image.new("L", (100, 100), color=120)
    tensor = preprocess_image_for_inference(img)

    assert tensor.shape == (1, 150, 150, 3)
    # Check RGB channels are equal
    assert np.allclose(tensor[0, :, :, 0], tensor[0, :, :, 1])


def test_build_data_augmentation_layers():
    aug = build_data_augmentation()
    assert aug is not None
    assert len(aug.layers) >= 4
