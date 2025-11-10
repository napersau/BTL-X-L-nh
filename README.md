# Nhận dạng chữ viết và hình dạng đơn giản bằng mạng neural (Chương 7)

Dự án này cung cấp mã nguồn **kỹ**, dễ chạy bằng **TensorFlow/Keras** và **OpenCV**, gồm:
1. **CNN nhận dạng chữ số viết tay (MNIST)**.
2. **CNN phân loại hình học cơ bản** (tròn, chữ nhật, tam giác) trên ảnh đơn giản + **phát hiện hình** bằng OpenCV truyền thống.

> Bạn có thể chạy trên **Google Colab** hoặc máy cá nhân (CPU/GPU đều được).

---

## 1) Cài đặt môi trường

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> Nếu máy không có GPU, giữ `tensorflow==2.15.0`. Nếu có GPU phù hợp, thay bằng `tensorflow[and-cuda]==2.15.0` (xem tài liệu TensorFlow).

---

## 2) Thư mục dự án

```
cnn_recognition_project/
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ model_cnn.py               # Kiến trúc CNN chung cho MNIST & Shapes
│  ├─ train_mnist.py             # Huấn luyện MNIST + lưu mô hình/metrics/CM
│  ├─ eval_mnist.py              # Đánh giá lại hoặc chấm điểm bổ sung
│  ├─ predict_digit.py           # Dự đoán chữ số từ ảnh bất kỳ
│  ├─ data_shapes.py             # Sinh bộ dữ liệu hình học tổng hợp
│  ├─ train_shapes.py            # Huấn luyện bộ phân loại hình học
│  ├─ eval_shapes.py             # Đánh giá bộ phân loại hình học
│  ├─ predict_shape.py           # Dự đoán nhãn hình học cho 1 ảnh
│  ├─ detect_shapes_cv.py        # Phát hiện hình (circle/rectangle/triangle) bằng OpenCV
│  ├─ app_gui.py                 # 🎨 Mini App GUI Desktop (Tkinter) - Tích hợp tất cả
│  ├─ tflite_export.py           # Xuất mô hình Keras -> TFLite
│  └─ utils/
│     ├─ seed.py                 # Thiết lập hạt giống tái lập
│     └─ plots.py                # Vẽ confusion matrix
├─ artifacts/                    # Mô hình & biểu đồ, sinh sau khi train
├─ data/                         # Dữ liệu (shapes) sinh ra tại đây
└─ outputs/                      # Ảnh kết quả phát hiện / dự đoán
```

---

## 3) Huấn luyện MNIST (CNN)

```bash
python src/train_mnist.py --epochs 10 --batch-size 128 --augment
```

- Mô hình tốt nhất được lưu ở: `artifacts/mnist_best.keras`
- Confusion matrix: `artifacts/mnist_confusion_matrix.png`
- Báo cáo chi tiết (JSON): `artifacts/mnist_metrics.json`

Đánh giá lại (hoặc chỉ muốn in báo cáo):
```bash
python src/eval_mnist.py
```

Dự đoán chữ số cho ảnh tuỳ ý:
```bash
python src/predict_digit.py --image path/to/digit.png
```

> Ảnh đầu vào có thể là chữ đen nền trắng hoặc ngược lại; script tự xử lý.
> Kết quả in ra xác suất cho 10 lớp (0..9).

---

## 4) Dữ liệu & Huấn luyện phân loại hình học

Sinh dữ liệu tổng hợp (mặc định 2,000 ảnh mỗi lớp, kích thước 64x64):

```bash
python src/data_shapes.py --out data/shapes --count 2000 --img-size 64 --classes circle rectangle triangle
```

Huấn luyện bộ phân loại hình học:

```bash
python src/train_shapes.py --dataset data/shapes/dataset.npz --epochs 12 --batch-size 128 --augment
```

- Mô hình tốt nhất: `artifacts/shapes_best.keras`
- Confusion matrix: `artifacts/shapes_confusion_matrix.png`
- Báo cáo chi tiết (JSON): `artifacts/shapes_metrics.json`

Đánh giá lại:
```bash
python src/eval_shapes.py --dataset data/shapes/dataset.npz
```

Dự đoán nhãn cho 1 ảnh chứa **một** hình cơ bản (64x64, nền đơn giản):
```bash
python src/predict_shape.py --image path/to/shape.png
```

---

## 5) Phát hiện hình học trong ảnh (OpenCV)

Phát hiện **tròn / chữ nhật / tam giác** bằng kỹ thuật cổ điển (cạnh, đường tròn Hough, xấp xỉ đa giác):

```bash
python src/detect_shapes_cv.py --image path/to/scene.png --out outputs/detected.png
```

- Ảnh đầu ra vẽ bounding box & nhãn.
- Phù hợp các ảnh nền đơn giản, tương phản tương đối tốt.

> **Gợi ý mở rộng** (ngoài phạm vi mặc định): tạo **detector CNN** bằng cách:
> (1) sinh ảnh chứa nhiều hình + nhãn hộp, (2) huấn luyện YOLO/SSD nhỏ hoặc làm sliding-window + NMS. Tôi đã thiết kế kiến trúc phân loại đủ nhỏ để tái dùng cho sliding-window nếu bạn muốn thử.

---

## 6) Mini App GUI Desktop (Tkinter) 🎨

**Ứng dụng giao diện desktop** tích hợp tất cả tính năng nhận diện vào 1 cửa sổ popup dễ dùng!

### Chạy app:
```bash
python src/app_gui.py
```

### Tính năng:
- ✅ **Nhận diện chữ số (MNIST)**: Upload ảnh chữ số viết tay, nhận kết quả 0-9
- ✅ **Nhận diện hình dạng (Shape)**: Phân loại circle, rectangle, triangle
- ✅ **Phát hiện hình (OpenCV)**: Tự động detect và vẽ bounding box trên ảnh
- ✅ **Tự động kiểm tra model**: Nếu chưa train, app tự chuyển sang chế độ OpenCV (không cần model)
- ✅ **Giao diện thân thiện**: Popup đẹp, tiếng Việt, dễ sử dụng

### Module được sử dụng:
App **tái sử dụng 100%** các module có sẵn:
- `predict_digit.py` - Logic nhận diện chữ số
- `predict_shape.py` - Logic nhận diện hình dạng
- `detect_shapes_cv.py` - Logic phát hiện hình OpenCV

### Lưu ý:
- Nếu chưa train model, chọn chế độ **"Phát hiện hình (OpenCV)"** để test ngay
- Để dùng đầy đủ 3 chế độ, hãy train model trước (xem mục 3 và 4)

---

## 7) Xuất mô hình sang TFLite (tuỳ chọn)

```bash
python src/tflite_export.py --model artifacts/mnist_best.keras --out artifacts/mnist_best.tflite
python src/tflite_export.py --model artifacts/shapes_best.keras --out artifacts/shapes_best.tflite
```

---

## 8) Tiêu chí nghiệm thu & kỳ vọng

| Hạng mục | Mục tiêu |
|---|---|
| **MNIST** | Độ chính xác ≥ 98% trên test với 8–12 epochs (Colab GPU/CPU nhanh). |
| **Shapes (64x64)** | Độ chính xác ≥ 95% (tròn/chữ nhật/tam giác) với 10–15 epochs. |
| **Xử lý ảnh** | Chuẩn hoá, augmentation, callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint). |
| **Báo cáo** | Confusion matrix + classification report JSON, mã sạch có docstring. |

---

## 9) Khắc phục lỗi thường gặp

- **TensorFlow không nhận GPU**: đảm bảo đúng phiên bản CUDA/cuDNN theo yêu cầu TensorFlow. Chạy CPU vẫn OK cho project này.
- **OpenCV không đọc ảnh Unicode path**: dùng đường dẫn ASCII hoặc tiền xử lý với `os.fsencode/os.fsdecode`.
- **Ảnh dự đoán MNIST bị ngược nền**: script tự phát hiện và đảo màu nếu cần; vẫn nên dùng nền trắng chữ đen để ổn định.
- **Sai kích thước ảnh cho shape**: cần 64x64, ảnh xám. Script sẽ resize & chuyển xám nhưng ảnh nền phức tạp có thể làm giảm độ chính xác.

Chúc bạn học tốt và triển khai suôn sẻ! ✨
