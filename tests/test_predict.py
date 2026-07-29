"""
Unit Tests for Single and Batch Image Prediction.
"""

import pytest
from PIL import Image
from src.predict import DogCatPredictor
from config import config


def test_prediction_pipeline():
    # Ensure model exists (train if necessary)
    if not config.BEST_MODEL_PATH.exists() and not config.LAST_MODEL_PATH.exists():
        from src.train import run_training
        run_training(epochs=1, batch_size=16)

    predictor = DogCatPredictor()
    dummy_img = Image.new("RGB", (150, 150), color=(200, 50, 50))
    res = predictor.predict_single(dummy_img)

    assert "prediction" in res
    assert res["prediction"] in ["Dog", "Cat"]
    assert "confidence" in res
    assert 0.0 <= res["confidence"] <= 100.0
    assert "raw_probability" in res
    assert 0.0 <= res["raw_probability"] <= 1.0
