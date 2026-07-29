"""
Unit Tests for Model Training Pipeline.
"""

import pytest
from src.train import run_training
from config import config


def test_quick_training_run():
    # Run training for 1 epoch on synthetic data
    history = run_training(epochs=1, batch_size=16, learning_rate=0.001)
    
    assert "loss" in history
    assert "accuracy" in history
    assert len(history["accuracy"]) == 1
    assert config.BEST_MODEL_PATH.exists() or config.LAST_MODEL_PATH.exists()
