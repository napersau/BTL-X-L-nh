const canvas = document.getElementById('drawingCanvas');
const ctx = canvas.getContext('2d');
let isDrawing = false;
let currentMode = 'digit'; // 'digit' or 'shape'

// Setup Canvas
ctx.fillStyle = "black";
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = "white"; // Vẽ nét trắng
ctx.lineWidth = 15;
ctx.lineCap = "round";

// Events Drawing
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing);

function startDrawing(e) {
    isDrawing = true;
    draw(e);
}

function draw(e) {
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
}

function stopDrawing() {
    isDrawing = false;
    ctx.beginPath();
}

function clearCanvas() {
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    // Reset kết quả
    document.getElementById('finalResult').innerText = "---";
    document.getElementById('stepsContainer').innerHTML = "";
    document.getElementById('confidence').innerText = "";
    // Xóa dữ liệu ảnh upload
    uploadedImageData = null;
    document.getElementById('uploadInput').value = "";
}

// Upload Image Logic - XỬ LÝ RIÊNG KHÔNG QUA CANVAS
let uploadedImageData = null;

document.getElementById('uploadInput').addEventListener('change', function (e) {
    const file = e.target.files[0];
    const reader = new FileReader();

    reader.onload = function (event) {
        const img = new Image();
        img.onload = function () {
            // Tạo canvas tạm để lấy dữ liệu ảnh gốc
            const tempCanvas = document.createElement('canvas');
            const tempCtx = tempCanvas.getContext('2d');
            
            // Giữ nguyên kích thước gốc của ảnh (không thêm viền)
            tempCanvas.width = img.width;
            tempCanvas.height = img.height;
            
            // Vẽ ảnh gốc vào canvas tạm
            tempCtx.drawImage(img, 0, 0);
            
            // Lưu dữ liệu ảnh để xử lý riêng
            uploadedImageData = tempCanvas.toDataURL('image/png');
            
            // Hiển thị preview trên canvas chính
            ctx.fillStyle = "black";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            
            const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
            const w = img.width * scale;
            const h = img.height * scale;
            const x = (canvas.width - w) / 2;
            const y = (canvas.height - h) / 2;
            
            ctx.drawImage(img, x, y, w, h);
        }
        img.src = event.target.result;
    }
    reader.readAsDataURL(file);
});

// Switch Tab
function switchTab(mode) {
    currentMode = mode;
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    event.target.classList.add('active');
    clearCanvas();

    // SỬA ĐOẠN NÀY: Tăng độ dày nét vẽ
    if (mode === 'digit') {
        ctx.lineWidth = 18; // Dày hơn cho số
    } else {
        ctx.lineWidth = 12; // Dày hơn cho hình (trước là 8, hơi mỏng)
    }
}

// Predict API Call - TÁCH RIÊNG XỬ LÝ CHO UPLOAD VÀ CANVAS
async function predict() {
    const btn = document.getElementById('predictBtn');
    btn.innerText = "Đang xử lý...";
    btn.disabled = true;

    try {
        let endpoint, dataURL;
        
        // Kiểm tra xem có ảnh upload không
        if (uploadedImageData) {
            // XỬ LÝ ẢNH UPLOAD - Dùng endpoint riêng
            dataURL = uploadedImageData;
            endpoint = currentMode === 'digit' ? '/predict_digit_upload' : '/predict_shape_upload';
        } else {
            // XỬ LÝ VẼ CANVAS - Dùng endpoint cũ
            dataURL = canvas.toDataURL('image/png');
            endpoint = currentMode === 'digit' ? '/predict_digit' : '/predict_shape';
        }

        const response = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: dataURL })
        });

        const data = await response.json();

        // Hiển thị kết quả
        document.getElementById('finalResult').innerText = data.result;
        
        // Hiển thị confidence chính
        if (data.details) {
            document.getElementById('confidence').innerText = data.details;
        }
        
        // Hiển thị Top 3 predictions
        if (data.top_predictions) {
            let topHtml = '<div class="top-predictions"><h4>Top 3 Dự Đoán:</h4>';
            data.top_predictions.forEach((predictions, idx) => {
                if (data.top_predictions.length > 1) {
                    topHtml += `<div class="prediction-group"><strong>Đối tượng ${idx + 1}:</strong><ul>`;
                } else {
                    topHtml += '<ul>';
                }
                predictions.forEach((pred, i) => {
                    const icon = i === 0 ? '🥇' : i === 1 ? '🥈' : '🥉';
                    topHtml += `<li>${icon} <strong>${pred.label}</strong>: ${(pred.confidence * 100).toFixed(1)}%</li>`;
                });
                topHtml += data.top_predictions.length > 1 ? '</ul></div>' : '</ul>';
            });
            topHtml += '</div>';
            document.getElementById('confidence').innerHTML += topHtml;
        }

        // Hiển thị các bước xử lý
        const stepsContainer = document.getElementById('stepsContainer');
        stepsContainer.innerHTML = "";

        data.steps.forEach(step => {
            const div = document.createElement('div');
            div.className = 'step-item';
            div.innerHTML = `
                <p><strong>${step[0]}</strong></p>
                <img src="${step[1]}" />
            `;
            stepsContainer.appendChild(div);
        });

    } catch (error) {
        alert("Có lỗi xảy ra: " + error);
    } finally {
        btn.innerText = "NHẬN DIỆN NGAY";
        btn.disabled = false;
    }
}