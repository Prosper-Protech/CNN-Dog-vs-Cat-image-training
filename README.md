# 🐶🐱 Dog vs Cat AI Image Classification System (TensorFlow & CNN)

A complete, production-grade Artificial Intelligence application built with **Python 3.13**, **TensorFlow 2.x**, and **Flask** that classifies images as either **Dog** or **Cat** using a Convolutional Neural Network (CNN).

Designed with software engineering best practices: modular architecture, data augmentation, automatic dataset validation, evaluation reports, unit test suite, and a modern glassmorphism web UI.

---

## 🌟 Key Features

- **Custom CNN Architecture**: 3-block Conv2D + BatchNorm + MaxPool + Dense(512) + Dropout with Sigmoid binary classification.
- **Transfer Learning Support**: Modular design supports instant swapping to `MobileNetV2` backbone for fine-tuning.
- **Robust Dataset Loader**: Automatic folder validation, corrupted image filtering, dataset statistics display, and `tf.data.Dataset` caching & prefetching.
- **Data Augmentation**: Built-in horizontal flips, random rotation, zoom, translation, and contrast adjustments.
- **Model Checkpointing & Early Stopping**: Saves `best_model.keras` and `last_model.keras`, reduces learning rate on plateau, and tracks training history.
- **Comprehensive Evaluation**: Computes Accuracy, Precision, Recall, F1 Score, Confusion Matrix, and ROC Curve. Automatically generates PNG plots in `plots/` and reports in `reports/`.
- **Modern Web Dashboard**: Glassmorphism UI with drag-and-drop uploader, instant image preview, progress animations, prediction history, and dark/light theme switch.
- **REST API Endpoints**: Production-ready endpoints for single and batch predictions (`/api/v1/predict`), health check (`/api/v1/health`), and statistics (`/api/v1/stats`).
- **Complete Test Suite**: Automated unit tests built with `pytest`.

### 📄 Intelligent OCR & Document AI (New Module)
- **Advanced OCR Engine**: Powered by PaddleOCR for high-accuracy text extraction from printed and handwritten documents.
- **Layout Reconstruction**: Automatically detects paragraphs, headings, and lists using LayoutParser and computer vision.
- **Rich Text Editor**: A built-in live editable preview of the reconstructed document before exporting.
- **Multi-Format Export**: Export reconstructed documents directly to Word (`.docx`), PDF (`.pdf`), Markdown (`.md`), HTML (`.html`), and Plain Text (`.txt`).
- **PDF & Image Support**: Accepts multi-page PDFs, scanned images, and camera photos.

---

## 📁 Directory Structure

```text
DogCatCNN/
├── app.py                     # Flask Web Server & REST API Gateway
├── config.py                  # Centralized Configuration & Hyperparameters
├── requirements.txt           # Project Dependencies
├── README.md                  # Comprehensive Documentation
│
├── src/                       # Core AI & Business Logic
│   ├── __init__.py
│   ├── logger.py              # Structured Dual Console/File Logging
│   ├── utils.py               # Image Verification, JSON I/O, Utilities
│   ├── preprocessing.py       # Resizing, Normalization, Data Augmentation
│   ├── dataset.py             # Dataset Loader, Cleaner, tf.data Pipelines
│   ├── cnn.py                 # Custom CNN & MobileNetV2 Architecture Definitions
│   ├── train.py               # Complete Model Training Pipeline
│   ├── evaluate.py            # Metrics Evaluation & Plot Generation
│   ├── predict.py             # Single & Batch Image Inference Wrapper
│   └── ocr/                   # Intelligent OCR & Document Reconstruction Module
│       ├── __init__.py
│       ├── image_enhancement.py # OpenCV Preprocessing & Deskewing
│       ├── layout_detection.py  # LayoutParser Bounding Box Detection
│       ├── ocr_engine.py        # PaddleOCR Text Extraction Engine
│       ├── document_builder.py  # Markdown Formatting & Reconstruction
│       ├── exporters.py         # Export to DOCX, PDF, HTML, etc.
│       └── routes.py            # Flask API Endpoints for OCR
│
├── dataset/                   # Dataset Directory
│   ├── train/ (cats/, dogs/)
│   ├── validation/ (cats/, dogs/)
│   └── test/ (cats/, dogs/)
│
├── models/                    # Saved Checkpoint Models (.keras)
│   ├── best_model.keras
│   └── last_model.keras
│
├── history/                   # Training History Logs (JSON)
├── reports/                   # Text & JSON Evaluation Reports
├── plots/                     # High-Resolution Evaluation Graphs (PNG)
├── logs/                      # Application Execution Logs
│
├── templates/
│   └── index.html             # Dashboard UI Template
│
├── static/
│   ├── css/style.css          # Design System & Theme Styles
│   ├── js/main.js             # Drag-and-Drop & AJAX Logic
│   └── uploads/               # Temporary Image Upload Cache
│
└── tests/                     # Unit Tests Suite
    ├── test_preprocessing.py
    ├── test_dataset.py
    ├── test_cnn.py
    ├── test_train.py
    ├── test_predict.py
    └── test_app.py
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Virtual Environment

Ensure you have **Python 3.11+** installed.

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate virtual environment (Linux/macOS)
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📊 Dataset Setup

Place your training, validation, and test images into `dataset/` following this structure:

```text
dataset/
├── train/
│   ├── cats/  (cat_01.jpg, cat_02.jpg, ...)
│   └── dogs/  (dog_01.jpg, dog_02.jpg, ...)
├── validation/
│   ├── cats/
│   └── dogs/
└── test/
    ├── cats/
    └── dogs/
```

> **Note**: If `dataset/` is empty when training begins, the system will automatically generate synthetic sample dataset images so you can test training out-of-the-box immediately!

---

## ⚙️ Training, Evaluation & Prediction CLI

### Train CNN Model

Run complete model training with default hyperparameters:

```bash
python -m src.train --epochs 20 --batch-size 32 --lr 0.001 --model-type custom
```

Options:
- `--epochs`: Number of training epochs (default: `20`)
- `--batch-size`: Batch size (default: `32`)
- `--lr`: Learning rate (default: `0.001`)
- `--model-type`: Architecture type (`custom` or `transfer`)
- `--resume`: Resume training from `models/best_model.keras`

### Evaluate Performance

Run evaluation on test dataset and generate visual diagnostic plots:

```bash
python -m src.evaluate
```

Generates:
- `plots/accuracy_vs_epoch.png`
- `plots/loss_vs_epoch.png`
- `plots/confusion_matrix.png`
- `plots/roc_curve.png`
- `reports/evaluation_metrics.json`
- `reports/classification_report.txt`

### Single Image Prediction CLI

Classify any local image file from the command line:

```bash
python -m src.predict --image path/to/sample_dog.jpg
```

Output Example:
```text
========================================
      DOG vs CAT PREDICTION RESULT
========================================
Prediction:   Dog
Confidence:   99.42%
Probability:  0.9942
========================================
```

---

## 🌐 Running the Web Application

Launch the Flask server:

```bash
python app.py
```

Open your browser and navigate to:
```text
http://127.0.0.1:5000
```

---

## 🔌 REST API Documentation

### 1. Predict Image Endpoint

- **URL**: `POST /api/v1/predict`
- **Content-Type**: `multipart/form-data`
- **Body**: `file` (Image file)
- **Response**:
```json
{
  "count": 1,
  "predictions": [
    {
      "filename": "my_dog.jpg",
      "prediction": "Dog",
      "confidence": 99.42,
      "raw_probability": 0.9942
    }
  ]
}
```

### 2. System Healthcheck

- **URL**: `GET /api/v1/health`
- **Response**:
```json
{
  "status": "healthy",
  "model_available": true,
  "gpu_available": false,
  "version": "1.0.0"
}
```

### 3. Dataset Statistics

- **URL**: `GET /api/v1/stats`

---

## 🧪 Running Unit Tests

Execute the automated pytest suite:

```bash
pytest tests/ -v
```

---

## ❓ FAQ & Troubleshooting

- **Q: What image formats are supported?**
  - **A**: JPG, JPEG, PNG, and BMP image formats. Corrupted or invalid files are automatically skipped.
- **Q: Can I use GPU acceleration?**
  - **A**: Yes! If CUDA and `tensorflow-gpu` drivers are installed, TensorFlow will automatically detect physical GPU devices.
- **Q: How do I tune hyperparameters?**
  - **A**: Modify [config.py](file:///e:/CNN/config.py) to customize image resolutions, batch size, learning rates, or dropout probability.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
