"""
Centralized Configuration Module for Dog vs Cat Image Classification System.
Contains hyper-parameters, file paths, model parameters, and runtime settings.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple

# Base Project Directory
BASE_DIR = Path(__file__).resolve().parent

@dataclass
class Config:
    # Directory Paths
    BASE_DIR: Path = BASE_DIR
    DATASET_DIR: Path = BASE_DIR / "dataset"
    TRAIN_DIR: Path = DATASET_DIR / "train"
    VAL_DIR: Path = DATASET_DIR / "validation"
    TEST_DIR: Path = DATASET_DIR / "test"
    
    MODEL_DIR: Path = BASE_DIR / "models"
    BEST_MODEL_PATH: Path = MODEL_DIR / "best_model.keras"
    LAST_MODEL_PATH: Path = MODEL_DIR / "last_model.keras"
    
    HISTORY_DIR: Path = BASE_DIR / "history"
    REPORT_DIR: Path = BASE_DIR / "reports"
    PLOT_DIR: Path = BASE_DIR / "plots"
    LOG_DIR: Path = BASE_DIR / "logs"
    LOG_FILE: Path = LOG_DIR / "app.log"
    
    STATIC_DIR: Path = BASE_DIR / "static"
    UPLOAD_DIR: Path = STATIC_DIR / "uploads"
    OCR_UPLOAD_DIR: Path = STATIC_DIR / "ocr_uploads"
    OCR_EXPORT_DIR: Path = STATIC_DIR / "ocr_exports"
    OCR_ALLOWED_EXTENSIONS: set = field(default_factory=lambda: {"jpg", "jpeg", "png", "bmp", "tiff", "pdf"})
    
    # Image & Dataset Parameters
    IMAGE_SIZE: Tuple[int, int] = (150, 150)
    CHANNELS: int = 3
    INPUT_SHAPE: Tuple[int, int, int] = (150, 150, 3)
    CLASS_NAMES: List[str] = field(default_factory=lambda: ["cats", "dogs"])
    NUM_CLASSES: int = 1  # Binary classification with Sigmoid
    
    # Training Hyperparameters
    BATCH_SIZE: int = 32
    EPOCHS: int = 20
    LEARNING_RATE: float = 1e-3
    RANDOM_SEED: int = 42
    VALIDATION_SPLIT: float = 0.2
    TEST_SPLIT: float = 0.1
    
    # Early Stopping & Callbacks
    PATIENCE: int = 5
    REDUCE_LR_PATIENCE: int = 3
    REDUCE_LR_FACTOR: float = 0.5
    MIN_LR: float = 1e-6
    
    # Data Augmentation Parameters
    AUG_ROTATION_FACTOR: float = 0.15
    AUG_WIDTH_FACTOR: float = 0.1
    AUG_HEIGHT_FACTOR: float = 0.1
    AUG_ZOOM_FACTOR: float = 0.1
    AUG_CONTRAST_FACTOR: float = 0.1
    
    # Flask & Server Config
    FLASK_HOST: str = "127.0.0.1"
    FLASK_PORT: int = 5000
    FLASK_DEBUG: bool = True
    MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024  # 16 MB max file upload size
    ALLOWED_EXTENSIONS: set = field(default_factory=lambda: {"jpg", "jpeg", "png", "bmp"})

    def ensure_directories(self) -> None:
        """Create required project directories if they do not exist."""
        directories = [
            self.DATASET_DIR,
            self.TRAIN_DIR / "cats",
            self.TRAIN_DIR / "dogs",
            self.VAL_DIR / "cats",
            self.VAL_DIR / "dogs",
            self.TEST_DIR / "cats",
            self.TEST_DIR / "dogs",
            self.MODEL_DIR,
            self.HISTORY_DIR,
            self.REPORT_DIR,
            self.PLOT_DIR,
            self.LOG_DIR,
            self.UPLOAD_DIR,
            self.OCR_UPLOAD_DIR,
            self.OCR_EXPORT_DIR,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

# Instantiate global config object
config = Config()
config.ensure_directories()
