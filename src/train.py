"""
Training Pipeline for Dog vs Cat CNN Model.
"""

import time
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import tensorflow as tf

from config import config
from src.logger import get_logger
from src.utils import save_json, check_gpu_availability
from src.dataset import DatasetLoader
from src.cnn import build_custom_cnn, build_transfer_learning_model

logger = get_logger("Trainer")


def run_training(
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    model_type: str = "custom",
    resume: bool = False
) -> Dict[str, Any]:
    """
    Executes complete training loop with callbacks, history persistence, and checkpointing.

    Args:
        epochs (int): Number of training epochs.
        batch_size (int): Training batch size.
        learning_rate (float): Learning rate.
        model_type (str): "custom" or "transfer".
        resume (bool): Resume training from best_model.keras if available.

    Returns:
        Dict[str, Any]: Saved training history dictionary.
    """
    config.ensure_directories()
    check_gpu_availability()

    logger.info(f"Starting training run: epochs={epochs}, batch_size={batch_size}, lr={learning_rate}, type={model_type}")

    # Load dataset
    loader = DatasetLoader()
    train_ds, val_ds, _ = loader.prepare_datasets(augment_training=True)

    # Initialize or load model
    if resume and config.BEST_MODEL_PATH.exists():
        logger.info(f"Resuming training from checkpoint: {config.BEST_MODEL_PATH}")
        try:
            model = tf.keras.models.load_model(config.BEST_MODEL_PATH)
        except Exception as e:
            logger.error(f"Failed to load checkpoint {config.BEST_MODEL_PATH}: {e}. Building new model.")
            model = build_transfer_learning_model(learning_rate=learning_rate) if model_type == "transfer" else build_custom_cnn(learning_rate=learning_rate)
    else:
        if model_type == "transfer":
            model = build_transfer_learning_model(learning_rate=learning_rate)
        else:
            model = build_custom_cnn(learning_rate=learning_rate)

    model.summary(print_fn=lambda x: logger.info(x))

    # Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.BEST_MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.MIN_LR,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(config.LOG_DIR / "tensorboard"),
            histogram_freq=1
        )
    ]

    start_time = time.time()
    
    try:
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
    except Exception as e:
        logger.error(f"Error encountered during model training: {e}")
        raise e

    elapsed_time = time.time() - start_time
    logger.info(f"Training completed in {elapsed_time:.2f} seconds.")

    # Save last model state
    model.save(config.LAST_MODEL_PATH)
    logger.info(f"Last model state saved to {config.LAST_MODEL_PATH}")

    # Process and save history metrics
    history_dict = {
        key: [float(val) for val in values]
        for key, values in history.history.items()
    }
    history_dict["elapsed_seconds"] = elapsed_time

    history_file = config.HISTORY_DIR / f"training_history_{int(time.time())}.json"
    save_json(history_dict, history_file)
    # Also save as latest history
    save_json(history_dict, config.HISTORY_DIR / "latest_history.json")

    return history_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Dog vs Cat CNN Model")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Learning rate")
    parser.add_argument("--model-type", type=str, choices=["custom", "transfer"], default="custom", help="Model type")
    parser.add_argument("--resume", action="store_true", help="Resume from best model checkpoint")
    
    args = parser.parse_args()
    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        model_type=args.model_type,
        resume=args.resume
    )
