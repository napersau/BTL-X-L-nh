import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import matplotlib.pyplot as plt
from sklearn.utils import shuffle

# ============================================================================
# PHẦN 1: XỬ LÝ ẢNH THỦ CÔNG (Tối ưu hóa performance)
# ============================================================================

class ImageProcessor:
    """Xử lý ảnh thủ công với NumPy - Tối ưu cho tốc độ"""
    
    @staticmethod
    def read_image(path):
        """Đọc ảnh từ file"""
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=3)
        return img.numpy()
    
    @staticmethod
    def rgb_to_grayscale(img):
        """
        Chuyển RGB sang Grayscale
        Công thức chuẩn ITU-R BT.601: Gray = 0.299*R + 0.587*G + 0.114*B
        """
        # Sử dụng weighted sum thay vì loop
        weights = np.array([0.299, 0.587, 0.114])
        gray = np.dot(img, weights)
        return gray.astype(np.float32)
    
    @staticmethod
    def normalize(img):
        """
        Chuẩn hóa giá trị pixel về [0, 1]
        Giúp model học nhanh hơn và ổn định hơn
        """
        return img / 255.0
    
    @staticmethod
    def resize_bilinear(img, target_size=(64, 64)):
        """
        Resize ảnh bằng Bilinear Interpolation thủ công
        Giải thích: Tính giá trị pixel mới bằng trung bình có trọng số của 4 pixel lân cận
        """
        h, w = img.shape
        target_h, target_w = target_size
        
        # Tỉ lệ scale
        scale_h = (h - 1) / (target_h - 1) if target_h > 1 else 0
        scale_w = (w - 1) / (target_w - 1) if target_w > 1 else 0
        
        # Tạo lưới tọa độ cho ảnh mới
        resized = np.zeros((target_h, target_w), dtype=np.float32)
        
        for i in range(target_h):
            for j in range(target_w):
                # Tọa độ trong ảnh gốc (số thực)
                orig_i = i * scale_h
                orig_j = j * scale_w
                
                # Tọa độ pixel gần nhất (số nguyên)
                i0 = int(np.floor(orig_i))
                i1 = min(i0 + 1, h - 1)
                j0 = int(np.floor(orig_j))
                j1 = min(j0 + 1, w - 1)
                
                # Trọng số cho bilinear interpolation
                di = orig_i - i0
                dj = orig_j - j0
                
                # Tính giá trị pixel mới (weighted average của 4 pixel)
                resized[i, j] = (
                    img[i0, j0] * (1 - di) * (1 - dj) +
                    img[i1, j0] * di * (1 - dj) +
                    img[i0, j1] * (1 - di) * dj +
                    img[i1, j1] * di * dj
                )
        
        return resized
    
    @staticmethod
    def gaussian_kernel(size=5, sigma=1.0):
        """
        Tạo Gaussian kernel thủ công
        Giải thích: Gaussian blur giúp giảm noise và làm mượt ảnh
        Công thức: G(x,y) = (1/2πσ²) * e^(-(x²+y²)/2σ²)
        """
        k = size // 2
        kernel = np.zeros((size, size))
        
        for i in range(size):
            for j in range(size):
                x, y = i - k, j - k
                kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        
        # Normalize để tổng = 1
        kernel = kernel / np.sum(kernel)
        return kernel
    
    @staticmethod
    def convolve2d(img, kernel):
        """
        Convolution 2D thủ công
        Giải thích: Trượt kernel qua ảnh và tính tổng có trọng số
        """
        h, w = img.shape
        k_h, k_w = kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        
        # Padding ảnh
        padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
        result = np.zeros_like(img)
        
        # Convolution
        for i in range(h):
            for j in range(w):
                window = padded[i:i+k_h, j:j+k_w]
                result[i, j] = np.sum(window * kernel)
        
        return result
    
    @staticmethod
    def denoise_gaussian(img, kernel_size=5):
        """
        Giảm noise bằng Gaussian blur
        Giải thích: Làm mượt ảnh để loại bỏ nhiễu ngẫu nhiên
        """
        kernel = ImageProcessor.gaussian_kernel(kernel_size, sigma=1.0)
        return ImageProcessor.convolve2d(img, kernel)
    
    @staticmethod
    def edge_detection_sobel(img):
        """
        Phát hiện cạnh bằng Sobel operator
        Giải thích: 
        - Sobel X: Phát hiện cạnh dọc (gradient theo x)
        - Sobel Y: Phát hiện cạnh ngang (gradient theo y)
        - Magnitude: Kết hợp 2 gradient
        """
        # Sobel kernels
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8.0
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) / 8.0
        
        # Tính gradient
        grad_x = ImageProcessor.convolve2d(img, sobel_x)
        grad_y = ImageProcessor.convolve2d(img, sobel_y)
        
        # Magnitude của gradient
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        return magnitude
    
    @staticmethod
    def enhance_edges(img, alpha=0.5):
        """
        Tăng cường cạnh
        Giải thích: Cộng edges vào ảnh gốc để làm nổi bật đường viền
        """
        edges = ImageProcessor.edge_detection_sobel(img)
        enhanced = img + alpha * edges
        enhanced = np.clip(enhanced, 0, 1)
        return enhanced
    
    @staticmethod
    def histogram_equalization(img):
        """
        Cân bằng histogram thủ công
        Giải thích: Tăng độ tương phản bằng cách phân bố lại giá trị pixel
        """
        # Chuyển về [0, 255]
        img_int = (img * 255).astype(np.uint8)
        
        # Tính histogram
        hist, bins = np.histogram(img_int.flatten(), 256, [0, 256])
        
        # Tính CDF (Cumulative Distribution Function)
        cdf = hist.cumsum()
        
        # Normalize CDF
        cdf_normalized = cdf * 255 / cdf[-1]
        
        # Map giá trị mới
        img_equalized = np.interp(img_int.flatten(), bins[:-1], cdf_normalized)
        img_equalized = img_equalized.reshape(img.shape)
        
        return img_equalized / 255.0
    
    @staticmethod
    def augment_image(img, num_augmentations=3):
        """
        Data Augmentation thủ công (giảm số lượng để tránh overfitting)
        Giải thích: Tạo thêm dữ liệu từ ảnh gốc bằng biến đổi hình học
        """
        augmented = [img]  # Ảnh gốc
        
        if num_augmentations >= 1:
            # Flip ngang
            augmented.append(np.fliplr(img))
        
        if num_augmentations >= 2:
            # Rotate 90 độ
            augmented.append(np.rot90(img, k=1))
        
        if num_augmentations >= 3:
            # Rotate 180 độ
            augmented.append(np.rot90(img, k=2))
        
        return augmented
    
    @staticmethod
    def process_image(img_path, augment=False, num_augmentations=3):
        """
        Pipeline xử lý ảnh hoàn chỉnh
        
        Các bước:
        1. Đọc ảnh RGB
        2. Chuyển sang Grayscale (giảm số chiều)
        3. Normalize về [0,1] (chuẩn hóa)
        4. Resize về 64x64 (bilinear interpolation)
        5. Denoise (Gaussian blur)
        6. Enhance edges (Sobel + tăng cường)
        7. Histogram equalization (tăng tương phản)
        8. Augmentation (nếu cần)
        """
        # Bước 1: Đọc ảnh
        img = ImageProcessor.read_image(img_path)
        
        # Bước 2: RGB → Grayscale
        gray = ImageProcessor.rgb_to_grayscale(img)
        
        # Bước 3: Normalize
        normalized = ImageProcessor.normalize(gray)
        
        # Bước 4: Resize
        resized = ImageProcessor.resize_bilinear(normalized, target_size=(64, 64))
        
        # Bước 5: Denoise
        denoised = ImageProcessor.denoise_gaussian(resized, kernel_size=3)
        
        # Bước 6: Edge enhancement
        enhanced = ImageProcessor.enhance_edges(denoised, alpha=0.3)
        
        # Bước 7: Histogram equalization
        equalized = ImageProcessor.histogram_equalization(enhanced)
        
        # Bước 8: Augmentation
        if augment:
            return ImageProcessor.augment_image(equalized, num_augmentations)
        
        return [equalized]


# ============================================================================
# PHẦN 2: TẢI DỮ LIỆU NHANH (Vectorized processing)
# ============================================================================

def load_dataset(data_dir, augment_train=True, num_augmentations=2):
    """
    Tải dataset với xử lý tối ưu
    """
    X_train, X_val, X_test = [], [], []
    y_train, y_val, y_test = [], [], []
    
    train_dir = os.path.join(data_dir, 'train')
    class_names = sorted([d for d in os.listdir(train_dir) 
                         if os.path.isdir(os.path.join(train_dir, d))])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    print("="*60)
    print("BẮT ĐẦU XỬ LÝ DATASET")
    print("="*60)
    print(f"Số classes: {len(class_names)}")
    print(f"Classes: {class_names}")
    
    def load_split(split_name, augment=False):
        X, y = [], []
        split_dir = os.path.join(data_dir, split_name)
        
        if not os.path.exists(split_dir):
            return X, y
        
        print(f"\n>>> {split_name.upper()} SET")
        
        for class_name in class_names:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            
            image_files = [f for f in os.listdir(class_dir) 
                          if f.endswith(('.png', '.jpg', '.jpeg'))]
            
            for img_file in image_files:
                img_path = os.path.join(class_dir, img_file)
                try:
                    processed_imgs = ImageProcessor.process_image(
                        img_path, 
                        augment=augment,
                        num_augmentations=num_augmentations
                    )
                    
                    for proc_img in processed_imgs:
                        X.append(proc_img)
                        y.append(class_to_idx[class_name])
                except Exception as e:
                    print(f"✗ Lỗi {img_file}: {e}")
                    continue
            
            total = len(image_files) * (num_augmentations + 1) if augment else len(image_files)
            print(f"  ✓ {class_name}: {total} ảnh")
        
        return X, y
    
    # Load từng split
    X_train, y_train = load_split('train', augment=augment_train)
    X_val, y_val = load_split('val', augment=False)
    X_test, y_test = load_split('test', augment=False)
    
    # Shuffle train set
    X_train, y_train = shuffle(X_train, y_train, random_state=42)
    
    # Convert to numpy
    X_train = np.array(X_train).reshape(-1, 64, 64, 1)
    X_val = np.array(X_val).reshape(-1, 64, 64, 1)
    X_test = np.array(X_test).reshape(-1, 64, 64, 1) if len(X_test) > 0 else None
    
    y_train = np.array(y_train)
    y_val = np.array(y_val)
    y_test = np.array(y_test) if len(y_test) > 0 else None
    
    print(f"\n{'='*60}")
    print("✓ HOÀN TẤT")
    print(f"{'='*60}")
    print(f"Train: {X_train.shape[0]:,} | Val: {X_val.shape[0]:,}", end='')
    if X_test is not None:
        print(f" | Test: {X_test.shape[0]:,}")
    else:
        print()
    
    return X_train, X_val, X_test, y_train, y_val, y_test, class_names


# ============================================================================
# PHẦN 3: MODEL CNN TỐI ƯU (Chống overfitting)
# ============================================================================

def build_optimized_model(num_classes):
    """
    Model CNN với kiến trúc tối ưu:
    - Ít layers hơn → train nhanh hơn
    - Nhiều regularization → chống overfitting
    - Batch Normalization → ổn định training
    """
    model = keras.Sequential([
        # Block 1: Feature extraction cơ bản
        layers.Conv2D(32, (3, 3), padding='same', input_shape=(64, 64, 1)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 2: Feature extraction sâu hơn
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 3: High-level features
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


# ============================================================================
# PHẦN 4: TRAINING NHANH VÀ HIỆU QUẢ
# ============================================================================

def train_model(model, X_train, y_train, X_val, y_val, epochs=30):
    """
    Training với:
    - Learning rate cao hơn ban đầu
    - Batch size lớn hơn (train nhanh)
    - Early stopping thông minh
    """
    
    # Compile với optimizer tối ưu
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.002),  # LR cao hơn
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        # Early stopping dựa trên val_loss (chống overfitting)
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            mode='min',
            verbose=1
        ),
        
        # Giảm LR khi val_loss không cải thiện
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1
        ),
        
        # Lưu model tốt nhất
        keras.callbacks.ModelCheckpoint(
            'best_model.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        )
    ]
    
    print("\n" + "="*60)
    print("BẮT ĐẦU TRAINING")
    print("="*60)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=64,  # Batch size lớn hơn → nhanh hơn
        callbacks=callbacks,
        verbose=1
    )
    
    return history


# ============================================================================
# PHẦN 5: ĐÁNH GIÁ & VISUALIZATION
# ============================================================================

def plot_training_history(history):
    """Vẽ biểu đồ đẹp và dễ hiểu"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs_range = range(1, len(history.history['accuracy']) + 1)
    
    # Accuracy
    axes[0].plot(epochs_range, history.history['accuracy'], 
                 'b-', linewidth=2, label='Train Accuracy')
    axes[0].plot(epochs_range, history.history['val_accuracy'], 
                 'r-', linewidth=2, label='Val Accuracy')
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(loc='lower right', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Loss
    axes[1].plot(epochs_range, history.history['loss'], 
                 'b-', linewidth=2, label='Train Loss')
    axes[1].plot(epochs_range, history.history['val_loss'], 
                 'r-', linewidth=2, label='Val Loss')
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(loc='upper right', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()
    
    print("\n✓ Biểu đồ đã được lưu: training_history.png")


def evaluate_model(model, X, y, class_names, set_name="Validation"):
    """Đánh giá chi tiết"""
    predictions = model.predict(X, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    print(f"\n{'='*60}")
    print(f"{set_name.upper()} SET - CHI TIẾT")
    print(f"{'='*60}")
    
    for idx, class_name in enumerate(class_names):
        mask = y == idx
        if np.sum(mask) > 0:
            correct = np.sum(predicted_classes[mask] == y[mask])
            total = np.sum(mask)
            acc = correct / total * 100
            print(f"{class_name:12s}: {acc:6.2f}%  ({correct:3d}/{total:3d})")
    
    overall_acc = np.mean(predicted_classes == y) * 100
    print(f"\n{'TỔNG QUÁT':12s}: {overall_acc:6.2f}%")
    
    return overall_acc / 100


# ============================================================================
# PHẦN 6: MAIN FUNCTION
# ============================================================================

def main(data_dir):
    """Pipeline hoàn chỉnh"""
    
    print("="*60)
    print("GEOMETRIC SHAPES CLASSIFICATION")
    print("="*60)
    
    # 1. Load dataset (với ít augmentation hơn)
    X_train, X_val, X_test, y_train, y_val, y_test, class_names = load_dataset(
        data_dir, augment_train=True, num_augmentations=2  # Giảm từ 4→2
    )
    
    # 2. Build model
    print(f"\n{'='*60}")
    print("XÂY DỰNG MODEL")
    print(f"{'='*60}")
    model = build_optimized_model(num_classes=len(class_names))
    model.summary()
    
    # 3. Training
    history = train_model(
        model, X_train, y_train, X_val, y_val, 
        epochs=30  # Giảm từ 50→30
    )
    
    # 4. Đánh giá
    val_acc = evaluate_model(model, X_val, y_val, class_names, "Validation")
    
    if X_test is not None and len(X_test) > 0:
        test_acc = evaluate_model(model, X_test, y_test, class_names, "Test")
    else:
        test_acc = None
    
    # 5. Visualization
    plot_training_history(history)
    
    # 6. Lưu model
    model.save('geometric_shapes_model_optimized.h5')
    print("\n✓ Model đã lưu: geometric_shapes_model_optimized.h5")
    
    # 7. Tóm tắt
    print(f"\n{'='*60}")
    print("KẾT QUẢ CUỐI CÙNG")
    print(f"{'='*60}")
    print(f"Train Accuracy:      {history.history['accuracy'][-1]*100:.2f}%")
    print(f"Validation Accuracy: {val_acc*100:.2f}%")
    if test_acc:
        print(f"Test Accuracy:       {test_acc*100:.2f}%")
    print(f"Số epochs thực tế:   {len(history.history['accuracy'])}")
    print(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    
    return model, history, val_acc, test_acc


# ============================================================================
# CHẠY CHƯƠNG TRÌNH
# ============================================================================

if __name__ == "__main__":
    DATA_DIR = r"C:\Users\Admin\Desktop\DATA_XLA"
    
    if not os.path.exists(DATA_DIR):
        print(f"✗ KHÔNG TÌM THẤY: {DATA_DIR}")
    else:
        print(f"✓ Dataset path: {DATA_DIR}\n")
        model, history, val_acc, test_acc = main(DATA_DIR)
        
        print(f"\n{'='*60}")
        print("HOÀN THÀNH!")
        print(f"{'='*60}")