"""
Evaluation Module for Dog vs Cat Classification Model.
Generates metrics, classification reports, and visual training/performance plots.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plot generation
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_fscore_support
)
import tensorflow as tf

from config import config
from src.logger import get_logger
from src.utils import save_json, load_json
from src.dataset import DatasetLoader

logger = get_logger("Evaluator")


def plot_training_curves(history_file: Optional[Path] = None) -> None:
    """
    Plots Loss vs Epoch and Accuracy vs Epoch from training history JSON file.
    Saves plots into config.PLOT_DIR.
    """
    config.PLOT_DIR.mkdir(parents=True, exist_ok=True)
    target_history = history_file or (config.HISTORY_DIR / "latest_history.json")

    if not target_history.exists():
        logger.warning(f"History file {target_history} not found. Skipping curve plotting.")
        return

    history = load_json(target_history)
    epochs = range(1, len(history.get("accuracy", [])) + 1)

    # Style configuration for dark modern plots
    plt.style.use("ggplot")

    # 1. Accuracy vs Epoch
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.get("accuracy", []), "b-o", label="Training Accuracy", linewidth=2)
    plt.plot(epochs, history.get("val_accuracy", []), "r--s", label="Validation Accuracy", linewidth=2)
    plt.title("Model Accuracy vs Epoch", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    acc_path = config.PLOT_DIR / "accuracy_vs_epoch.png"
    plt.savefig(acc_path, dpi=300)
    plt.close()
    logger.info(f"Accuracy vs Epoch plot saved to {acc_path}")

    # 2. Loss vs Epoch
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.get("loss", []), "b-o", label="Training Loss", linewidth=2)
    plt.plot(epochs, history.get("val_loss", []), "r--s", label="Validation Loss", linewidth=2)
    plt.title("Model Loss vs Epoch", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_path = config.PLOT_DIR / "loss_vs_epoch.png"
    plt.savefig(loss_path, dpi=300)
    plt.close()
    logger.info(f"Loss vs Epoch plot saved to {loss_path}")


def evaluate_model(model_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Evaluates saved Keras model on the test dataset.
    Computes precision, recall, F1, confusion matrix, ROC curve, and saves reports & plots.

    Args:
        model_path (Optional[Path]): Model file path. Defaults to config.BEST_MODEL_PATH.

    Returns:
        Dict[str, Any]: Dictionary containing evaluation metrics.
    """
    config.ensure_directories()
    target_model_path = model_path or config.BEST_MODEL_PATH

    if not target_model_path.exists():
        raise FileNotFoundError(f"Model file not found at {target_model_path}. Train the model first.")

    logger.info(f"Loading model from {target_model_path} for evaluation...")
    model = tf.keras.models.load_model(target_model_path)

    loader = DatasetLoader()
    _, _, test_ds = loader.prepare_datasets(augment_training=False)

    y_true = []
    y_pred_probs = []

    logger.info("Gathering predictions on test dataset...")
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().flatten())
        y_pred_probs.extend(probs.flatten())

    y_true = np.array(y_true, dtype=int)
    y_pred_probs = np.array(y_pred_probs, dtype=float)
    y_pred_binary = (y_pred_probs >= 0.5).astype(int)

    # Calculate metrics
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred_binary, average="binary", zero_division=0)
    accuracy = float(np.mean(y_true == y_pred_binary))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_binary)

    # ROC & AUC
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = float(auc(fpr, tpr))

    # Classification Report Text
    cls_report = classification_report(y_true, y_pred_binary, target_names=config.CLASS_NAMES, zero_division=0)

    # Plot 1: Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.colorbar()
    tick_marks = np.arange(len(config.CLASS_NAMES))
    plt.xticks(tick_marks, config.CLASS_NAMES, fontsize=11)
    plt.yticks(tick_marks, config.CLASS_NAMES, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14, fontweight="bold"
            )

    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    cm_plot_path = config.PLOT_DIR / "confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    logger.info(f"Confusion Matrix plot saved to {cm_plot_path}")

    # Plot 2: ROC Curve
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("Receiver Operating Characteristic (ROC)", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_plot_path = config.PLOT_DIR / "roc_curve.png"
    plt.savefig(roc_plot_path, dpi=300)
    plt.close()
    logger.info(f"ROC Curve plot saved to {roc_plot_path}")

    # Plot Loss & Accuracy curves
    plot_training_curves()

    # Save Reports
    metrics_summary = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "confusion_matrix": cm.tolist(),
        "total_test_samples": int(len(y_true))
    }

    save_json(metrics_summary, config.REPORT_DIR / "evaluation_metrics.json")
    
    with open(config.REPORT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("=== Dog vs Cat CNN Classification Report ===\n\n")
        f.write(cls_report)
        f.write("\nSummary Metrics:\n")
        for k, v in metrics_summary.items():
            f.write(f"  {k}: {v}\n")
            
    logger.info("Evaluation complete. Metrics and plots successfully generated.")
    return metrics_summary


if __name__ == "__main__":
    evaluate_model()
