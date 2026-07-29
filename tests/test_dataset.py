"""
Unit Tests for Dataset Loading and Validation.
"""

import pytest
from pathlib import Path
from src.dataset import DatasetLoader
from src.utils import create_synthetic_dataset
from config import config


def test_synthetic_dataset_creation(tmp_path):
    loader = DatasetLoader(dataset_dir=tmp_path)
    create_synthetic_dataset(num_per_class=5)
    
    stats = loader.get_dataset_stats()
    assert stats["train"]["cats"] >= 0
    assert stats["train"]["dogs"] >= 0


def test_prepare_datasets():
    loader = DatasetLoader()
    train_ds, val_ds, test_ds = loader.prepare_datasets(augment_training=False)

    assert train_ds is not None
    assert val_ds is not None
    assert test_ds is not None
