"""
Flask Web Application and REST API Gateway for Dog vs Cat Image Classifier.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import cv2
cv2.setNumThreads(0)
import torch
torch.set_num_threads(1)

import time
from pathlib import Path
from typing import Dict, Any
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from config import config
from src.logger import get_logger
from src.utils import is_valid_image, create_synthetic_dataset
from src.utils import is_valid_image, create_synthetic_dataset
from src.dataset import DatasetLoader
from src.auth import require_api_key, get_internal_key

logger = get_logger("FlaskServer")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

from src.ocr.routes import ocr_bp
app.register_blueprint(ocr_bp)

# Global Predictor Instance Lazy-loaded
_predictor: Any = None


def get_predictor() -> Any:
    """Lazy load predictor singleton."""
    global _predictor
    if _predictor is None:
        try:
            from src.predict import DogCatPredictor
            _predictor = DogCatPredictor()
        except Exception as e:
            logger.error(f"Failed to load predictor: {e}")
            _predictor = None
    return _predictor


@app.route("/")
def index():
    """Render main web dashboard."""
    return render_template("index.html", internal_api_key=get_internal_key())


@app.route("/plots/<filename>")
def serve_plot(filename):
    """Serve plot images from PLOT_DIR."""
    return send_from_directory(config.PLOT_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    """Web upload endpoint for single image prediction."""
    if "file" not in request.files:
        return jsonify({"error": "No file parameter provided in request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file."}), 400

    filename = secure_filename(file.filename)
    save_path = config.UPLOAD_DIR / f"{int(time.time())}_{filename}"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    file.save(save_path)

    if not is_valid_image(save_path):
        save_path.unlink(missing_ok=True)
        return jsonify({"error": "Invalid or corrupted image format. Please upload a valid JPG, PNG, JPEG, or BMP file."}), 400

    try:
        predictor = get_predictor()
        if predictor is None:
            return jsonify({"error": "No trained model found. Please run model training pipeline first."}), 503

        result = predictor.predict_single(save_path)
        result["filename"] = filename
        return jsonify(result)
    except Exception as e:
        logger.error(f"Prediction exception: {e}")
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500


@app.route("/api/v1/predict", methods=["POST"])
@require_api_key
def api_predict():
    """REST API endpoint for single or batch prediction."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided in request."}), 400

    files = request.files.getlist("file")
    predictor = get_predictor()
    if predictor is None:
        return jsonify({"error": "Model not available."}), 503

    results = []
    for file in files:
        if file.filename == "":
            continue
        filename = secure_filename(file.filename)
        save_path = config.UPLOAD_DIR / f"api_{int(time.time())}_{filename}"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        file.save(save_path)

        if is_valid_image(save_path):
            res = predictor.predict_single(save_path)
            res["filename"] = filename
            results.append(res)
        else:
            save_path.unlink(missing_ok=True)
            results.append({"filename": filename, "error": "Invalid image format"})

    return jsonify({"predictions": results, "count": len(results)})


@app.route("/api/v1/health", methods=["GET"])
def healthcheck():
    """Healthcheck endpoint."""
    model_loaded = (config.BEST_MODEL_PATH.exists() or config.LAST_MODEL_PATH.exists())
    return jsonify({
        "status": "healthy",
        "model_available": model_loaded,
        "gpu_available": False,
        "version": "1.0.0"
    })


@app.route("/api/v1/stats", methods=["GET"])
def dataset_stats():
    """Dataset and system stats API."""
    loader = DatasetLoader()
    stats = loader.get_dataset_stats()
    return jsonify({
        "dataset_statistics": stats,
        "model_best_exists": config.BEST_MODEL_PATH.exists(),
        "model_last_exists": config.LAST_MODEL_PATH.exists()
    })


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle oversized file uploads."""
    return jsonify({"error": "Uploaded file exceeds maximum limit of 16 MB."}), 413


if __name__ == "__main__":
    config.ensure_directories()
    logger.info(f"Starting Flask Server on http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.FLASK_DEBUG, threaded=False, use_reloader=False)
