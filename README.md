# 🎯 AI Vision Hub - Nhận Dạng Chữ Số & Hình Học 2D

Ứng dụng web AI nhận dạng **chữ số viết tay (0-9)** và **8 hình học 2D** bằng Deep Learning CNN.

## 👥 Thành Viên Nhóm

| Họ tên | Mã sinh viên | % Đóng góp |
|--------|--------------|------------|
| Lưu Minh Hiến | B22DCCN290 | 34% |
| Nguyễn Đức Khôi | B22DCCN470 | 33% |
| Nguyễn Đức Đạt | B22DCCN194 | 33% |

---

## ✨ Tính Năng
- Vẽ trực tiếp hoặc upload ảnh
- Top 3 dự đoán với xác suất
- Trực quan hóa quy trình xử lý
- Xử lý nhiều đối tượng cùng lúc

## 🛠️ Tech Stack
**Backend:** Flask, TensorFlow/Keras, NumPy, Pillow, SciPy  
**Frontend:** HTML5 Canvas, JavaScript, CSS3  
**ML:** CNN với Image Processing (Sobel, Histogram Equalization)

---

## 📁 Cấu Trúc Thư Mục

```
BTL-XLA/
├── 📄 app.py                                    # Flask web server - 4 API endpoints
├── 🛠️ utils.py                                  # Image processing & preprocessing pipelines
├── 🤖 mnist_model.py                            # MNIST CNN training script (30 epochs)
├── 🤖 geometric_shapes_model.py                 # Shapes CNN training script (30 epochs)
│
├── 📊 BTL XLA Nhóm 18.pdf                       # Báo cáo chi tiết dự án
├── 📊 Xử lý ảnh.pptx                            # Slide thuyết trình đầy đủ
├── 📈 mnist_training_history.png                # Biểu đồ training MNIST
├── 📈 training_history.png                      # Biểu đồ training Shapes
├── 🖼️ mnist_predictions.png                     # Demo kết quả nhận dạng
│
├── models/
│   ├── mnist_final_model.h5                   # ⚙️ MNIST Model (99% accuracy)
│   └── geometric_shapes_model_optimized.h5    # ⚙️ Shapes Model (95% accuracy)
│
├── static/
│   ├── css/
│   │   └── style.css                          # 🎨 UI styling + animations
│   └── js/
│       └── main.js                            # ⚡ Canvas, upload, API calls
│
├── templates/
│   └── index.html                             # 🌐 Single-page application
│
└── README.md                                    # 📖 Tài liệu này
```

---

## 🚀 Quick Start

### 1. Cài Đặt
```bash
pip install -r requirements.txt
```

### 2. Training (Tùy chọn - đã có models sẵn)

**MNIST:**
```bash
python mnist_model.py  # Tự động tải dataset
```

**Shapes:** Chuẩn bị dataset theo cấu trúc:
```
DATA_XLA/
├── train/[circle, kite, parallelogram, rectangle, rhombus, square, trapezoid, triangle]/
├── val/[...]/
└── test/[...]/
```
Sửa `DATA_DIR` trong `geometric_shapes_model.py`, sau đó:
```bash
python geometric_shapes_model.py
```

### 3. Chạy App
```bash
python app.py
```
Mở: **http://127.0.0.1:5000**

---

## 📖 Sử Dụng
1. Chọn tab (MNIST hoặc Shapes)
2. Vẽ trên canvas hoặc upload ảnh
3. Click "NHẬN DIỆN NGAY"
4. Xem kết quả + Top 3 dự đoán + quy trình xử lý

---

## 🧠 Chi Tiết Kỹ Thuật

### Pipeline Xử Lý MNIST

```python
1. Input Raw         → Ảnh gốc từ canvas/upload
2. Segmentation      → Tách từng chữ số riêng biệt
3. Resize & Padding  → 20x20 → pad vào 28x28
4. Centering         → Căn giữa theo center of mass
5. Normalize         → [0, 1] (nền đen=0, chữ trắng=1)
6. Predict           → CNN model (28x28x1)
```

### Pipeline Xử Lý Hình Học

```python
1. Input Raw         → Ảnh gốc
2. Crop Border       → Loại bỏ viền thừa
3. Thicken Lines     → Binary dilation (2 iterations)
4. Invert Colors     → Nền trắng (255), nét đen (0)
5. Resize            → 64x64 với aspect ratio
6. Sobel Enhancement → Edge detection + enhance (α=0.3)
7. Normalize         → [0, 1]
8. Predict           → CNN model (64x64x1)
```

### Model Architecture

**MNIST Model:**
```
Conv2D(32) → MaxPool → Dropout(0.2)
Conv2D(64) → MaxPool → Dropout(0.3)
Conv2D(128) → MaxPool → Dropout(0.4)
Flatten → Dense(256) → Dropout(0.5)
Dense(10, softmax)
```

**Shapes Model:**
```
Conv2D(32) → BatchNorm → MaxPool → Dropout(0.2)
Conv2D(64) → BatchNorm → MaxPool → Dropout(0.3)
Conv2D(128) → BatchNorm → MaxPool → Dropout(0.4)
Flatten → Dense(256) → BatchNorm → Dropout(0.5)
Dense(8, softmax)
```

---

## 🎯 Độ Chính Xác

| Model | Training Accuracy | Validation Accuracy |
|-------|------------------|-------------------|
| MNIST Digits | ~99% | ~98% |
| Geometric Shapes | ~95% | ~92% |

---

## 📊 Hyperparameters & Training Config

### MNIST Model
```python
Optimizer: Adam (lr=0.001)
Batch Size: 128
Epochs: 30 (với early stopping)
Loss: Sparse Categorical Crossentropy
Data Augmentation:
  - Rotation: ±15°
  - Width/Height Shift: ±10%
  - Zoom: ±10%
```

### Geometric Shapes Model
```python
Optimizer: Adam (lr=0.002)
Batch Size: 64
Epochs: 30 (với early stopping)
Loss: Sparse Categorical Crossentropy
Data Augmentation:
  - Horizontal Flip
  - Rotation: 90°, 180°
Early Stopping: patience=8, monitor='val_loss'
ReduceLROnPlateau: patience=4, factor=0.5
```

---

## 🔧 API Endpoints

### POST `/predict_digit`
Nhận dạng chữ số từ canvas (có segment)

**Request:**
```json
{
  "image": "data:image/png;base64,..."
}
```

**Response:**
```json
{
  "result": "9",
  "details": "9 (99.9%)",
  "top_predictions": [[
    {"label": 9, "confidence": 0.999},
    {"label": 4, "confidence": 0.0005},
    {"label": 7, "confidence": 0.0003}
  ]],
  "steps": [["1. INPUT RAW", "data:image/..."], ...]
}
```

### POST `/predict_digit_upload`
Nhận dạng chữ số từ ảnh upload (auto-crop viền)

### POST `/predict_shape`
Nhận dạng hình học từ canvas

### POST `/predict_shape_upload`
Nhận dạng hình học từ ảnh upload

---

## 🐛 Troubleshooting

| Vấn đề | Giải pháp |
|--------|-----------|
| Model load lỗi | `pip install tensorflow==2.13.0` |
| Training chậm | Giảm batch size/epochs, dùng GPU |
| Nhận dạng sai | Retrain với data đa dạng hơn |

---

## 🎓 Kiến Thức Liên Quan

### **Image Processing:**
- Sobel edge detection
- Binary dilation (morphological operations)
- Connected components labeling
- Center of mass calculation

### **Deep Learning:**
- Convolutional layers (feature extraction)
- Batch normalization (training stability)
- Dropout (overfitting prevention)
- Data augmentation (generalization)

### **Web Development:**
- Flask REST API
- HTML5 Canvas API
- AJAX với Fetch API
- Base64 image encoding

---


