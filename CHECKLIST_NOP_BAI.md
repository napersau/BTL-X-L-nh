# ✅ CHECKLIST TRƯỚC KHI NỘP BÀI

## 📦 File cần có

- [ ] `README.md` - Hướng dẫn đầy đủ
- [ ] `HUONG_DAN_NGHIEM_THU.md` - Hướng dẫn cho giảng viên
- [ ] `requirements.txt` - Danh sách thư viện
- [ ] `.gitignore` - Loại trừ file không cần thiết
- [ ] Thư mục `src/` với tất cả file Python
- [ ] Thư mục `artifacts/` (có thể trống, sẽ sinh ra khi train)
- [ ] Thư mục `data/` (có thể trống, sẽ sinh ra khi generate)
- [ ] Thư mục `outputs/` (có thể trống, sẽ sinh ra khi detect)

## 🔧 Test chức năng

### 1. Test Mini App GUI (Nhanh nhất!)
```powershell
python src/app_gui.py
```
- [ ] App mở cửa sổ popup thành công
- [ ] Hiển thị cảnh báo "không có model" và tự chuyển sang OpenCV mode
- [ ] Upload ảnh thành công
- [ ] Chế độ "Phát hiện hình (OpenCV)" hoạt động

### 2. Test train MNIST (Nếu có thời gian)
```powershell
python src/train_mnist.py --epochs 2 --batch-size 128
```
- [ ] Train chạy không lỗi
- [ ] Sinh file `artifacts/mnist_best.keras`
- [ ] Sinh file `artifacts/mnist_confusion_matrix.png`
- [ ] Sinh file `artifacts/mnist_metrics.json`

### 3. Test predict MNIST (Sau khi train)
```powershell
python src/predict_digit.py --image [path/to/digit.png]
```
- [ ] Nhận diện đúng chữ số
- [ ] In ra xác suất các lớp

### 4. Test generate shapes data
```powershell
python src/data_shapes.py --out data/shapes --count 100
```
- [ ] Sinh thư mục `data/shapes/images/`
- [ ] Sinh file `data/shapes/dataset.npz`
- [ ] Sinh file `data/shapes/labels.json`

### 5. Test train Shapes (Sau khi generate data)
```powershell
python src/train_shapes.py --dataset data/shapes/dataset.npz --epochs 2
```
- [ ] Train chạy không lỗi
- [ ] Sinh file `artifacts/shapes_best.keras`
- [ ] Sinh file `artifacts/shapes_confusion_matrix.png`
- [ ] Sinh file `artifacts/shapes_metrics.json`

### 6. Test detect shapes với OpenCV
```powershell
python src/detect_shapes_cv.py --image [path/to/image.png] --out outputs/detected.png
```
- [ ] Phát hiện được hình
- [ ] Sinh ảnh output với bounding box

## 📸 Hình ảnh cần chụp

- [ ] Screenshot giao diện Mini App GUI
- [ ] Screenshot kết quả nhận diện chữ số
- [ ] Screenshot kết quả phát hiện hình
- [ ] Confusion Matrix của MNIST (nếu đã train)
- [ ] Confusion Matrix của Shapes (nếu đã train)
- [ ] Terminal output khi train (accuracy/loss)

## 📄 Báo cáo (Nếu cần nộp Word/PDF)

- [ ] Giới thiệu đề tài
- [ ] Mô tả kiến trúc CNN (có thể dùng ảnh model.summary())
- [ ] Giải thích quá trình xử lý ảnh (preprocessing)
- [ ] Giải thích trích chọn đặc trưng (Conv2D, Pooling)
- [ ] Kết quả thí nghiệm (accuracy, confusion matrix)
- [ ] Hình ảnh demo ứng dụng
- [ ] Kết luận và hướng phát triển
- [ ] Phân công công việc nhóm

## 🎯 Điểm cộng (Bonus)

- [ ] Mini App GUI hoạt động tốt (Đã có ✅)
- [ ] Code sạch, có docstring, comments
- [ ] Tái sử dụng module (app_gui.py import từ các file khác)
- [ ] Data augmentation (RandomRotation, RandomTranslation, RandomZoom)
- [ ] Callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)
- [ ] Export model sang TFLite (optional)

## 🚨 Lưu ý quan trọng

1. **Không commit file model (.keras, .h5) lên Git** - File quá lớn
2. **Nếu nộp qua USB/email**: Nén cả thư mục, bao gồm cả `artifacts/` nếu đã train
3. **Nếu nộp qua Git**: Push code, giảng viên sẽ chạy train lại
4. **Demo trực tiếp**: Mở app GUI, load ảnh test, cho giảng viên xem kết quả
5. **Giải thích code**: Sẵn sàng giải thích từng phần (CNN architecture, preprocessing, augmentation)

## 📞 Liên hệ hỗ trợ

Nếu có lỗi khi chạy, kiểm tra:
- [ ] Đã cài đủ thư viện trong `requirements.txt`
- [ ] Python version ≥ 3.8
- [ ] Đường dẫn file đúng (dùng absolute path hoặc relative path từ root)
- [ ] Đọc phần "Khắc phục lỗi thường gặp" trong README.md

---

**Chúc nhóm đạt điểm cao! 🎉**
