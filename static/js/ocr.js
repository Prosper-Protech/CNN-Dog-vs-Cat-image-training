document.addEventListener("DOMContentLoaded", () => {
    const dropzone = document.getElementById("ocrDropzone");
    const imageInput = document.getElementById("ocrImageInput");
    const dropzoneContent = document.getElementById("ocrDropzoneContent");
    const previewContainer = document.getElementById("ocrPreviewContainer");
    const imagePreview = document.getElementById("ocrImagePreview");
    const pdfPreview = document.getElementById("ocrPdfPreview");
    const pdfName = document.getElementById("pdfName");
    const removeImageBtn = document.getElementById("ocrRemoveImageBtn");
    const uploadForm = document.getElementById("ocrUploadForm");
    const processBtn = document.getElementById("ocrProcessBtn");

    const placeholderState = document.getElementById("ocrPlaceholderState");
    const loadingState = document.getElementById("ocrLoadingState");
    const resultState = document.getElementById("ocrResultState");

    const confidenceText = document.getElementById("ocrConfidenceText");
    const wordCountText = document.getElementById("ocrWordCountText");
    const lineCountText = document.getElementById("ocrLineCountText");
    const latencyText = document.getElementById("ocrLatencyText");

    let selectedFile = null;
    let currentRawData = [];

    // Initialize Quill editor
    var quill = new Quill('#editor-container', {
        theme: 'snow',
        placeholder: 'Reconstructed handwritten or printed text will appear here...',
        modules: {
            toolbar: [
                [{ 'header': [1, 2, 3, false] }],
                ['bold', 'italic', 'underline'],
                [{ 'list': 'ordered'}, { 'list': 'bullet' }],
                ['clean']
            ]
        }
    });

    // Global document exporter function
    window.exportDocument = async function(format) {
        const htmlContent = quill.root.innerHTML;

        const apiKey = document.querySelector('meta[name="api-key"]')?.content || "";

        try {
            const res = await fetch('/api/v1/ocr/export', {
                method: 'POST',
                headers: { 
                    'Content-Type': 'application/json',
                    'X-API-Key': apiKey 
                },
                body: JSON.stringify({
                    content: htmlContent,
                    format: format,
                    raw_data: currentRawData
                })
            });

            const data = await res.json();
            if (data.error) {
                alert("Export error: " + data.error);
                return;
            }
            if (data.download_url) {
                window.location.href = data.download_url;
            }
        } catch (e) {
            alert("Export network request failed.");
            console.error(e);
        }
    };

    // Drag & Drop event handling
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
        if (files.length > 0) handleFileSelection(files[0]);
    });

    imageInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) handleFileSelection(e.target.files[0]);
    });

    removeImageBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        clearFileSelection();
    });

    function handleFileSelection(file) {
        selectedFile = file;
        const isPdf = file.type === "application/pdf";

        dropzoneContent.classList.add("hidden");
        previewContainer.classList.remove("hidden");
        processBtn.disabled = false;

        if (isPdf) {
            imagePreview.classList.add("hidden");
            pdfPreview.classList.remove("hidden");
            pdfName.textContent = file.name;
        } else {
            pdfPreview.classList.add("hidden");
            imagePreview.classList.remove("hidden");
            const reader = new FileReader();
            reader.onload = (e) => { imagePreview.src = e.target.result; };
            reader.readAsDataURL(file);
        }
    }

    function clearFileSelection() {
        selectedFile = null;
        currentRawData = [];
        imageInput.value = "";
        imagePreview.src = "";
        previewContainer.classList.add("hidden");
        dropzoneContent.classList.remove("hidden");
        processBtn.disabled = true;

        placeholderState.classList.remove("hidden");
        loadingState.classList.add("hidden");
        resultState.classList.add("hidden");
    }

    // Process document form submission
    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (!selectedFile) return;

        placeholderState.classList.add("hidden");
        resultState.classList.add("hidden");
        loadingState.classList.remove("hidden");

        const formData = new FormData();
        formData.append("file", selectedFile);
        
        const apiKey = document.querySelector('meta[name="api-key"]')?.content || "";

        try {
            const response = await fetch("/api/v1/ocr/process", {
                method: "POST",
                headers: {
                    'X-API-Key': apiKey
                },
                body: formData
            });

            const data = await response.json();
            loadingState.classList.add("hidden");

            if (!response.ok || data.error) {
                alert(`Error: ${data.error || "Failed to process document."}`);
                placeholderState.classList.remove("hidden");
                return;
            }

            // Populate Editor & Metrics
            resultState.classList.remove("hidden");
            confidenceText.textContent = `${data.confidence.toFixed(1)}%`;
            if (wordCountText) wordCountText.textContent = data.word_count || 0;
            if (lineCountText) lineCountText.textContent = data.line_count || 0;
            latencyText.textContent = `${data.elapsed_seconds}s`;

            currentRawData = data.raw_data || [];

            // Convert markdown from backend to HTML to render inside Quill editor
            const htmlContent = window.marked ? marked.parse(data.markdown) : data.markdown;
            quill.clipboard.dangerouslyPasteHTML(htmlContent);

        } catch (err) {
            loadingState.classList.add("hidden");
            placeholderState.classList.remove("hidden");
            alert("Network error while processing document.");
            console.error(err);
        }
    });
});
