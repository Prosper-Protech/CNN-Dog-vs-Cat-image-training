"""
Unit Tests for CNN Model Architectures.
"""

import pytest
import tensorflow as tf
from src.cnn import build_custom_cnn, build_transfer_learning_model
from config import config


def test_build_custom_cnn():
    model = build_custom_cnn()
    assert isinstance(model, tf.keras.Model)
    assert model.input_shape == (None, 150, 150, 3)
    assert model.output_shape == (None, 1)

    # Test dummy forward pass
    dummy_input = tf.zeros((2, 150, 150, 3))
    output = model(dummy_input)
    assert output.shape == (2, 1)


def test_build_transfer_learning_model():
    model = build_transfer_learning_model()
    assert isinstance(model, tf.keras.Model)
    assert model.input_shape == (None, 150, 150, 3)
    assert model.output_shape == (None, 1)
