"""
Dataset Loading, Validation, Statistics, and tf.data Pipeline Module.
"""

import os
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import tensorflow as tf

from config import config
from src.logger import get_logger
from src.utils import is_valid_image, create_synthetic_dataset
from src.preprocessing import build_data_augmentation

logger = get_logger("Dataset")


class DatasetLoader:
    """
    Handles scanning, verifying, statistics calculation, and constructing tf.data pipelines for Cat/Dog classification.
    """

    def __init__(self, dataset_dir: Optional[Path] = None):
        self.dataset_dir = Path(dataset_dir) if dataset_dir else config.DATASET_DIR
        self.train_dir = self.dataset_dir / "train"
        self.val_dir = self.dataset_dir / "validation"
        self.test_dir = self.dataset_dir / "test"
        
        config.ensure_directories()

    def validate_and_clean_directory(self, target_dir: Path) -> Dict[str, int]:
        """
        Scans a directory for 'cats' and 'dogs' subfolders, removing or logging invalid/corrupted files.

        Args:
            target_dir (Path): Path to directory containing class subdirectories.

        Returns:
            Dict[str, int]: Clean image counts for 'cats' and 'dogs'.
        """
        counts = {"cats": 0, "dogs": 0}
        for category in ["cats", "dogs"]:
            category_dir = target_dir / category
            if not category_dir.exists():
                category_dir.mkdir(parents=True, exist_ok=True)
                continue

            valid_count = 0
            for item in list(category_dir.glob("*.*")):
                if is_valid_image(item):
                    valid_count += 1
                else:
                    logger.warning(f"Removing invalid/corrupted image file: {item}")
                    try:
                        item.unlink()
                    except Exception as e:
                        logger.error(f"Failed to delete corrupted file {item}: {e}")

            counts[category] = valid_count

        return counts

    def get_dataset_stats(self) -> Dict[str, Dict[str, int]]:
        """
        Gathers complete statistics across train, validation, and test splits.

        Returns:
            Dict[str, Dict[str, int]]: Nested statistics dictionary.
        """
        stats = {
            "train": self.validate_and_clean_directory(self.train_dir),
            "validation": self.validate_and_clean_directory(self.val_dir),
            "test": self.validate_and_clean_directory(self.test_dir),
        }
        
        total_cats = sum(stats[split]["cats"] for split in stats)
        total_dogs = sum(stats[split]["dogs"] for split in stats)
        total_images = total_cats + total_dogs

        logger.info("=== Dataset Statistics Summary ===")
        logger.info(f"Total Cats: {total_cats} | Total Dogs: {total_dogs} | Total Images: {total_images}")
        for split, counts in stats.items():
            logger.info(f"  [{split.capitalize()}] Cats: {counts['cats']}, Dogs: {counts['dogs']}, Total: {sum(counts.values())}")
        logger.info("=================================")

        return stats

    def prepare_datasets(
        self,
        augment_training: bool = True
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Builds optimized tf.data.Dataset instances for train, validation, and test splits.
        Automatically generates synthetic data if directories are empty.

        Args:
            augment_training (bool): If True, applies data augmentation to the training dataset.

        Returns:
            Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]: (train_ds, val_ds, test_ds)
        """
        stats = self.get_dataset_stats()
        train_total = sum(stats["train"].values())

        if train_total == 0:
            logger.info("No training images found in dataset directory. Creating synthetic dataset...")
            create_synthetic_dataset(num_per_class=50)
            stats = self.get_dataset_stats()

        logger.info("Constructing tf.data.Dataset pipelines...")

        # Load train dataset
        train_ds = tf.keras.utils.image_dataset_from_directory(
            self.train_dir,
            labels="inferred",
            label_mode="binary",
            class_names=config.CLASS_NAMES,
            color_mode="rgb",
            batch_size=config.BATCH_SIZE,
            image_size=config.IMAGE_SIZE,
            shuffle=True,
            seed=config.RANDOM_SEED,
        )

        # Load validation dataset
        val_total = sum(stats["validation"].values())
        if val_total > 0:
            val_ds = tf.keras.utils.image_dataset_from_directory(
                self.val_dir,
                labels="inferred",
                label_mode="binary",
                class_names=config.CLASS_NAMES,
                color_mode="rgb",
                batch_size=config.BATCH_SIZE,
                image_size=config.IMAGE_SIZE,
                shuffle=False,
            )
        else:
            logger.info("Validation directory empty. Splitting validation from train dataset...")
            val_size = int(0.2 * len(train_ds))
            val_ds = train_ds.take(val_size)
            train_ds = train_ds.skip(val_size)

        # Load test dataset
        test_total = sum(stats["test"].values())
        if test_total > 0:
            test_ds = tf.keras.utils.image_dataset_from_directory(
                self.test_dir,
                labels="inferred",
                label_mode="binary",
                class_names=config.CLASS_NAMES,
                color_mode="rgb",
                batch_size=config.BATCH_SIZE,
                image_size=config.IMAGE_SIZE,
                shuffle=False,
            )
        else:
            logger.info("Test directory empty. Using validation set as test set.")
            test_ds = val_ds

        # Normalization layer
        normalization_layer = tf.keras.layers.Rescaling(1.0 / 255.0)

        # Data augmentation
        augmentation_layer = build_data_augmentation() if augment_training else None

        def process_train(x, y):
            x = normalization_layer(x)
            if augmentation_layer:
                x = augmentation_layer(x, training=True)
            return x, y

        def process_eval(x, y):
            x = normalization_layer(x)
            return x, y

        # Apply transformations, caching, and prefetching
        train_ds = train_ds.map(process_train, num_parallel_calls=tf.data.AUTOTUNE)
        train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        val_ds = val_ds.map(process_eval, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        test_ds = test_ds.map(process_eval, num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        logger.info("Dataset pipelines successfully constructed.")
        return train_ds, val_ds, test_ds
