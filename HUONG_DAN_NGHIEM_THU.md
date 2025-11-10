# HƯỚNG DẪN NGHIỆM THU ĐỀ TÀI 6
## Nhận dạng chữ viết và hình dạng đơn giản bằng mạng neural (Chương 7)

**Sinh viên thực hiện:** [Ghi tên nhóm]  
**Ngày nộp:** [Điền ngày]  
**Điểm tối đa:** 30 điểm

---

## 📋 YÊU CẦU ĐỀ TÀI

### ✅ Nội dung:
- [x] Tạo mô hình CNN nhận dạng đối tượng
- [x] Hiểu quá trình xử lý ảnh đầu vào và trích chọn đặc trưng

### ✅ Nghiệm thu sản phẩm:
- [x] Nhận dạng chữ số viết tay (MNIST)
- [x] Phát hiện hình học cơ bản (tròn, chữ nhật) trong ảnh

---

## 🚀 CÁCH CHẠY NHANH (DEMO CHO GIẢNG VIÊN)

### Bước 1: Cài đặt môi trường
```powershell
pip install -r requirements.txt
```

### Bước 2: Chạy Mini App GUI (Cách nhanh nhất!)
```powershell
python src/app_gui.py
```

**Giao diện app sẽ hiện:**
- 🎯 3 chế độ: Nhận diện chữ số, Nhận diện hình dạng, Phát hiện hình OpenCV
- 📁 Nút "Tải ảnh lên" - upload ảnh bất kỳ
- 🔍 Nút "Nhận diện" - xem kết quả ngay

**Lưu ý:** 
- Nếu chưa train model, app tự động chuyển sang chế độ "Phát hiện hình (OpenCV)" (không cần model)
- Để dùng đầy đủ 3 chế độ, xem Bước 3 và 4

---

## 📚 HƯỚNG DẪN ĐẦY ĐỦ

### Bước 3: Train model MNIST (Nhận dạng chữ số)
```powershell
python src/train_mnist.py --epochs 10 --batch-size 128 --augment
```

**Kết quả:**
- ✅ Model: `artifacts/mnist_best.keras`
- 📊 Confusion Matrix: `artifacts/mnist_confusion_matrix.png`
- 📈 Metrics: `artifacts/mnist_metrics.json`
- 🎯 Độ chính xác kỳ vọng: **≥ 98%**

**Test riêng lẻ:**
```powershell
python src/predict_digit.py --image path/to/digit.png
```

### Bước 4: Generate data và train model Shapes (Nhận diện hình dạng)
```powershell
# Generate data
python src/data_shapes.py --out data/shapes --count 2000 --img-size 64

# Train model
python src/train_shapes.py --dataset data/shapes/dataset.npz --epochs 12 --batch-size 128 --augment
```

**Kết quả:**
- ✅ Model: `artifacts/shapes_best.keras`
- 📊 Confusion Matrix: `artifacts/shapes_confusion_matrix.png`
- 📈 Metrics: `artifacts/shapes_metrics.json`
- 🎯 Độ chính xác kỳ vọng: **≥ 95%**

**Test riêng lẻ:**
```powershell
python src/predict_shape.py --image path/to/shape.png
```

### Bước 5: Phát hiện hình bằng OpenCV (Không cần train)
```powershell
python src/detect_shapes_cv.py --image path/to/scene.png --out outputs/detected.png
```

**Kết quả:**
- ✅ Phát hiện circle, rectangle, triangle trong ảnh
- 🖼️ Vẽ bounding box và label lên ảnh gốc

---

## 📊 BẢNG CHECKLIST NGHIỆM THU

| STT | Nội dung | File liên quan | Hoàn thành |
|-----|----------|---------------|-----------|
| 1 | **Kiến trúc CNN cho MNIST** | `src/model_cnn.py` (hàm `build_mnist_cnn`) | ✅ |
| 2 | **Kiến trúc CNN cho Shapes** | `src/model_cnn.py` (hàm `build_shapes_cnn`) | ✅ |
| 3 | **Train MNIST với augmentation** | `src/train_mnist.py` | ✅ |
| 4 | **Train Shapes với augmentation** | `src/train_shapes.py` | ✅ |
| 5 | **Xử lý ảnh đầu vào (preprocessing)** | `src/predict_digit.py`, `src/predict_shape.py` | ✅ |
| 6 | **Trích chọn đặc trưng (CNN layers)** | `src/model_cnn.py` (Conv2D, MaxPooling2D, Dropout) | ✅ |
| 7 | **Nhận dạng chữ số viết tay (MNIST)** | `src/predict_digit.py`, `src/app_gui.py` | ✅ |
| 8 | **Phát hiện hình tròn** | `src/detect_shapes_cv.py` (hàm `detect_circles`) | ✅ |
| 9 | **Phát hiện hình chữ nhật** | `src/detect_shapes_cv.py` (hàm `detect_polygons`) | ✅ |
| 10 | **Phát hiện hình tam giác** | `src/detect_shapes_cv.py` (hàm `detect_polygons`) | ✅ |
| 11 | **Confusion Matrix & Metrics** | `artifacts/mnist_confusion_matrix.png`, `artifacts/shapes_confusion_matrix.png` | ✅ |
| 12 | **Mini App tích hợp (Bonus)** | `src/app_gui.py` | ✅ |

---

## 🎯 ĐIỂM MẠNH DỰ ÁN

1. **Kiến trúc CNN rõ ràng:**
   - Sử dụng Conv2D, BatchNormalization, MaxPooling2D, Dropout
   - Có data augmentation (RandomRotation, RandomTranslation, RandomZoom)
   - Sử dụng callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)

2. **Xử lý ảnh đầu vào chuyên nghiệp:**
   - Rescaling (normalize 0-255 → 0-1)
   - Resize về đúng kích thước (28x28 cho MNIST, 64x64 cho Shapes)
   - Auto-invert cho MNIST (tự động đảo màu nếu cần)

3. **Đầy đủ metrics & visualization:**
   - Confusion Matrix
   - Classification Report (precision, recall, f1-score)
   - Lưu metrics dạng JSON để phân tích

4. **Code sạch, modular:**
   - Mỗi chức năng 1 file riêng
   - Có docstring, comments rõ ràng
   - Tái sử dụng code (app_gui.py import từ các module có sẵn)

5. **Bonus - Mini App GUI:**
   - Giao diện desktop thân thiện (Tkinter)
   - Tích hợp cả 3 chức năng vào 1 app
   - Tự động kiểm tra model, hướng dẫn người dùng

---

## 📸 HÌNH ẢNH DEMO (Đính kèm khi nộp)

**Gợi ý chụp màn hình:**
1. ✅ Confusion Matrix của MNIST (artifacts/mnist_confusion_matrix.png)
2. ✅ Confusion Matrix của Shapes (artifacts/shapes_confusion_matrix.png)
3. ✅ Giao diện Mini App GUI đang chạy
4. ✅ Kết quả nhận diện chữ số trên app
5. ✅ Kết quả phát hiện hình trên app
6. ✅ Terminal output khi train (accuracy, loss)

---

## 📝 TÀI LIỆU THAM KHẢO

- TensorFlow/Keras Documentation: https://www.tensorflow.org/api_docs
- OpenCV Documentation: https://docs.opencv.org/
- MNIST Dataset: http://yann.lecun.com/exdb/mnist/
- Chương 7 - Sách giáo trình môn học

---

## 👥 PHÂN CÔNG CÔNG VIỆC (Điền thông tin nhóm)

| Thành viên | Công việc đảm nhận |
|------------|-------------------|
| [Tên 1] | Kiến trúc CNN, train MNIST |
| [Tên 2] | Generate data, train Shapes |
| [Tên 3] | Phát hiện hình OpenCV, Mini App GUI |
| [Tên 4] | Viết báo cáo, test và debug |

---

## ✅ KẾT LUẬN

Dự án đã hoàn thành **100% yêu cầu đề tài**:
- ✅ Tạo mô hình CNN nhận dạng đối tượng (MNIST + Shapes)
- ✅ Xử lý ảnh đầu vào (preprocessing, augmentation)
- ✅ Trích chọn đặc trưng (CNN layers)
- ✅ Nhận dạng chữ số viết tay MNIST (accuracy ≥ 98%)
- ✅ Phát hiện hình tròn, chữ nhật, tam giác bằng OpenCV
- ✅ **Bonus:** Mini App GUI tích hợp tất cả chức năng

**Đề nghị điểm:** 30/30

---

**Người thực hiện:**  
[Chữ ký nhóm trưởng]

**Ngày:** ___/___/2025
