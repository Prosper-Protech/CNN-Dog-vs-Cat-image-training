/**
 * JavaScript Client Logic for Dog vs Cat AI Application.
 */

document.addEventListener("DOMContentLoaded", () => {
    // UI Elements
    const dropzone = document.getElementById("dropzone");
    const imageInput = document.getElementById("imageInput");
    const dropzoneContent = document.getElementById("dropzoneContent");
    const previewContainer = document.getElementById("imagePreviewContainer");
    const imagePreview = document.getElementById("imagePreview");
    const removeImageBtn = document.getElementById("removeImageBtn");
    const uploadForm = document.getElementById("uploadForm");
    const predictBtn = document.getElementById("predictBtn");

    const placeholderState = document.getElementById("placeholderState");
    const loadingState = document.getElementById("loadingState");
    const resultState = document.getElementById("resultState");

    const predictionClass = document.getElementById("predictionClass");
    const confidenceText = document.getElementById("confidenceText");
    const confidenceBar = document.getElementById("confidenceBar");
    const rawProbText = document.getElementById("rawProbText");
    const inferenceTimeText = document.getElementById("inferenceTimeText");
    const dimensionsText = document.getElementById("dimensionsText");
    const topPredictionsList = document.getElementById("topPredictionsList");
    const downloadResultBtn = document.getElementById("downloadResultBtn");

    const historyTableBody = document.getElementById("historyTableBody");
    const clearHistoryBtn = document.getElementById("clearHistoryBtn");
    const downloadHistoryBtn = document.getElementById("downloadHistoryBtn");

    let selectedFile = null;
    let currentResultData = null;
    let predictionHistory = JSON.parse(localStorage.getItem("dogcat_history") || "[]");

    // Drag and Drop Events
    dropzone.addEventListener("click", (e) => {
        if (e.target !== removeImageBtn && !removeImageBtn.contains(e.target)) {
            imageInput.click();
        }
    });

    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("dragover");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("dragover");
        }, false);
    });

    dropzone.addEventListener("drop", (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelection(files[0]);
        }
    });

    imageInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    removeImageBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        clearFileSelection();
    });

    function handleFileSelection(file) {
        if (!file.type.startsWith("image/")) {
            alert("Please select a valid image file (JPG, PNG, JPEG, BMP).");
            return;
        }

        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropzoneContent.classList.add("hidden");
            previewContainer.classList.remove("hidden");
            predictBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    function clearFileSelection() {
        selectedFile = null;
        imageInput.value = "";
        imagePreview.src = "";
        previewContainer.classList.add("hidden");
        dropzoneContent.classList.remove("hidden");
        predictBtn.disabled = true;

        placeholderState.classList.remove("hidden");
        loadingState.classList.add("hidden");
        resultState.classList.add("hidden");
    }

    // Submit Form Handler
    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (!selectedFile) return;

        placeholderState.classList.add("hidden");
        resultState.classList.add("hidden");
        loadingState.classList.remove("hidden");

        const formData = new FormData();
        formData.append("file", selectedFile);

        const startTime = performance.now();

        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData
            });

            const elapsedSec = ((performance.now() - startTime) / 1000).toFixed(2);
            const data = await response.json();

            loadingState.classList.add("hidden");

            if (!response.ok || data.error) {
                alert(`Error: ${data.error || "Failed to analyze image."}`);
                placeholderState.classList.remove("hidden");
                return;
            }

            currentResultData = { ...data, elapsedSec };
            renderResult(data, elapsedSec);
            addHistoryRecord(data);

        } catch (err) {
            loadingState.classList.add("hidden");
            placeholderState.classList.remove("hidden");
            alert("Network or server error while predicting image.");
            console.error(err);
        }
    });

    function renderResult(data, elapsedSec) {
        resultState.classList.remove("hidden");

        predictionClass.textContent = data.prediction;
        confidenceText.textContent = `${data.confidence.toFixed(2)}%`;
        confidenceBar.style.width = `${data.confidence}%`;

        rawProbText.textContent = data.raw_probability.toFixed(4);
        inferenceTimeText.textContent = `${elapsedSec}s`;

        if (dimensionsText && data.dimensions) {
            dimensionsText.textContent = data.dimensions;
        }

        if (topPredictionsList && data.top_predictions) {
            topPredictionsList.innerHTML = data.top_predictions.map(p => `
                <li>
                    <span>${p.label}</span>
                    <strong>${p.confidence.toFixed(2)}%</strong>
                </li>
            `).join('');
        }
    }

    // Prediction History Logic
    function addHistoryRecord(data) {
        const record = {
            timestamp: new Date().toLocaleTimeString(),
            prediction: data.prediction,
            confidence: data.confidence,
            rawProb: data.raw_probability
        };
        predictionHistory.unshift(record);
        if (predictionHistory.length > 10) predictionHistory.pop(); // Keep last 10
        localStorage.setItem("dogcat_history", JSON.stringify(predictionHistory));
        renderHistory();
    }

    function renderHistory() {
        if (predictionHistory.length === 0) {
            historyTableBody.innerHTML = `
                <tr class="empty-row">
                    <td colspan="5" class="text-center">NO DATA</td>
                </tr>`;
            return;
        }

        historyTableBody.innerHTML = predictionHistory.map((item, idx) => `
            <tr>
                <td><strong>${idx + 1}</strong></td>
                <td>${item.timestamp}</td>
                <td>
                    <span class="badge badge-primary">
                        ${item.prediction.toUpperCase()}
                    </span>
                </td>
                <td><strong>${item.confidence.toFixed(2)}%</strong></td>
                <td><span class="badge badge-success">OK</span></td>
            </tr>
        `).join("");
    }

    clearHistoryBtn.addEventListener("click", () => {
        predictionHistory = [];
        localStorage.removeItem("dogcat_history");
        renderHistory();
    });

    if (downloadResultBtn) {
        downloadResultBtn.addEventListener("click", () => {
            if (!currentResultData) return;
            const text = `PET CLASSIFIER - ANALYSIS REPORT\n` +
                         `================================\n` +
                         `Timestamp: ${new Date().toLocaleString()}\n` +
                         `Filename: ${currentResultData.filename || 'Unknown'}\n\n` +
                         `PREDICTION: ${currentResultData.prediction}\n` +
                         `CATEGORY: ${currentResultData.base_category}\n` +
                         `CONFIDENCE: ${currentResultData.confidence.toFixed(2)}%\n` +
                         `LATENCY: ${currentResultData.elapsedSec}s\n` +
                         `DIMENSIONS: ${currentResultData.dimensions}\n\n` +
                         `TOP ALTERNATIVES:\n` +
                         (currentResultData.top_predictions ? currentResultData.top_predictions.map(p => `- ${p.label}: ${p.confidence.toFixed(2)}%`).join('\n') : "N/A") +
                         `\n\nSYSTEM ONLINE`;
            
            const blob = new Blob([text], { type: 'text/plain' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `analysis_${Date.now()}.txt`;
            a.click();
            URL.revokeObjectURL(url);
        });
    }

    if (downloadHistoryBtn) {
        downloadHistoryBtn.addEventListener("click", () => {
            if (predictionHistory.length === 0) {
                alert("No history to download.");
                return;
            }
            let text = `PET CLASSIFIER - HISTORY LOG\n================================\n\n`;
            predictionHistory.forEach((item, idx) => {
                text += `[${idx+1}] ${item.timestamp} | ${item.prediction} | Conf: ${item.confidence.toFixed(2)}%\n`;
            });
            const blob = new Blob([text], { type: 'text/plain' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `history_log.txt`;
            a.click();
            URL.revokeObjectURL(url);
        });
    }

    renderHistory();
});
