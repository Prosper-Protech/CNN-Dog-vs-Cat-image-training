import time
from pathlib import Path
from flask import Blueprint, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os

from config import config
from src.logger import get_logger
from src.utils import is_valid_image
from src.ocr.image_enhancement import preprocess_image_for_ocr, convert_pdf_to_images
from src.ocr.document_builder import build_document
from src.ocr import exporters
from src.auth import require_api_key, get_internal_key

logger = get_logger("OCR_Routes")

ocr_bp = Blueprint('ocr', __name__)


@ocr_bp.route("/ocr")
def ocr_index():
    """Render OCR Dashboard."""
    return render_template("ocr.html", internal_api_key=get_internal_key())


@ocr_bp.route("/api/v1/ocr/process", methods=["POST"])
@require_api_key
def process_document():
    """Endpoint for uploading and processing a document image or PDF."""
    if "file" not in request.files:
        return jsonify({"error": "No file parameter provided."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file."}), 400

    config.OCR_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    filename = secure_filename(file.filename)
    ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''

    if ext not in config.OCR_ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported format '.{ext}'. Upload JPG, PNG, BMP, TIFF, or PDF."}), 400

    save_path = config.OCR_UPLOAD_DIR / f"{int(time.time())}_{filename}"
    file.save(save_path)

    try:
        if ext == 'pdf':
            try:
                images = convert_pdf_to_images(str(save_path))
                if not images:
                    return jsonify({"error": "Could not extract pages from PDF."}), 400

                # Process first page for instant preview
                temp_image_path = str(config.OCR_UPLOAD_DIR / f"{int(time.time())}_pdf_page1.png")
                images[0].save(temp_image_path)
                process_path = temp_image_path
            except Exception as pdf_err:
                return jsonify({"error": f"PDF processing requires Poppler tool. Detail: {pdf_err}"}), 400
        else:
            if not is_valid_image(save_path):
                save_path.unlink(missing_ok=True)
                return jsonify({"error": "Invalid or corrupted image file format."}), 400
            process_path = str(save_path)

        logger.info(f"Starting OCR document processing for: {process_path}")
        start_time = time.time()
        result = build_document(process_path)
        elapsed_time = time.time() - start_time

        return jsonify({
            "status": "success",
            "markdown": result.get("markdown", ""),
            "raw_data": result.get("raw_data", []),
            "confidence": round(result.get("average_confidence", 0.0) * 100, 2),
            "word_count": result.get("word_count", 0),
            "character_count": result.get("character_count", 0),
            "line_count": result.get("line_count", 0),
            "pages": result.get("pages", 1),
            "elapsed_seconds": round(elapsed_time, 2)
        })

    except Exception as e:
        logger.error(f"OCR processing failed: {e}")
        return jsonify({"error": f"OCR processing failure: {str(e)}"}), 500


@ocr_bp.route("/api/v1/ocr/export", methods=["POST"])
@require_api_key
def export_document():
    """Endpoint for downloading reconstructed document in DOCX, PDF, TXT, HTML, MD, or JSON."""
    data = request.json
    if not data or 'content' not in data or 'format' not in data:
        return jsonify({"error": "Content and format are required parameters."}), 400

    content = data['content']
    fmt = data['format'].lower()
    raw_data = data.get('raw_data', [])

    config.OCR_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"export_{int(time.time())}.{fmt}"
    output_path = config.OCR_EXPORT_DIR / filename

    try:
        if fmt == 'docx':
            exporters.export_to_docx(content, str(output_path))
        elif fmt == 'pdf':
            exporters.export_to_pdf(content, str(output_path))
        elif fmt == 'html':
            exporters.export_to_html(content, str(output_path))
        elif fmt == 'txt':
            exporters.export_to_txt(content, str(output_path))
        elif fmt == 'md':
            exporters.export_to_markdown(content, str(output_path))
        elif fmt == 'json':
            exporters.export_to_json(content, str(output_path), raw_data=raw_data)
        else:
            return jsonify({"error": f"Unsupported export format: {fmt}"}), 400

        return jsonify({
            "status": "success",
            "format": fmt,
            "filename": filename,
            "download_url": f"/api/v1/ocr/download/{filename}"
        })

    except Exception as e:
        logger.error(f"Export execution failed for format {fmt}: {e}")
        return jsonify({"error": f"Export failed: {str(e)}"}), 500


@ocr_bp.route("/api/v1/ocr/download/<filename>")
def download_export(filename):
    """Serves the exported document file."""
    safe_filename = secure_filename(filename)
    file_path = config.OCR_EXPORT_DIR / safe_filename
    if file_path.exists():
        return send_file(file_path, as_attachment=True)
    return jsonify({"error": "Export file not found."}), 404
