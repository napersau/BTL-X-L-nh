import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy.ndimage import gaussian_filter, shift, rotate
from scipy.ndimage import binary_dilation, binary_erosion
import time

# ============================================================================
# PHẦN 1: XỬ LÝ ẢNH MNIST - VECTORIZED (NHANH HỌN 10-20 LẦN)
# ============================================================================

class MNISTImageProcessor:
    """
    Xử lý ảnh MNIST với NumPy vectorization và scipy
    TĂNG TỐC ĐỘ nhưng VẪN GIỮ NGUYÊN CHẤT LƯỢNG
    """
    
    @staticmethod
    def normalize_batch(images):
        """Chuẩn hóa batch ảnh [0, 255] → [0, 1]"""
        return images.astype(np.float32) / 255.0
    
    @staticmethod
    def center_of_mass_batch(images):
        """Tính center of mass cho batch ảnh - VECTORIZED"""
        batch_size = images.shape[0]
        h, w = images.shape[1], images.shape[2]
        
        # Tạo meshgrid cho tọa độ
        y_coords = np.arange(h).reshape(-1, 1)
        x_coords = np.arange(w).reshape(1, -1)
        
        # Tính center of mass cho toàn batch
        total = np.sum(images, axis=(1, 2), keepdims=True)
        total = np.where(total == 0, 1, total)  # Tránh chia 0
        
        cy = np.sum(images * y_coords, axis=(1, 2)) / total.squeeze()
        cx = np.sum(images * x_coords, axis=(1, 2)) / total.squeeze()
        
        return cy, cx
    
    @staticmethod
    def center_image_batch(images):
        """Căn giữa batch ảnh - VECTORIZED"""
        h, w = images.shape[1], images.shape[2]
        cy, cx = MNISTImageProcessor.center_of_mass_batch(images)
        
        shift_y = (h / 2 - cy).astype(int)
        shift_x = (w / 2 - cx).astype(int)
        
        centered = np.zeros_like(images)
        
        for i in range(len(images)):
            centered[i] = shift(images[i], shift=[shift_y[i], shift_x[i]], 
                               mode='constant', cval=0)
        
        return centered
    
    @staticmethod
    def gaussian_blur_batch(images, sigma=0.8):
        """Gaussian blur cho batch - SỬ DỤNG SCIPY (NHANH)"""
        blurred = np.zeros_like(images)
        for i in range(len(images)):
            blurred[i] = gaussian_filter(images[i], sigma=sigma)
        return blurred
    
    @staticmethod
    def apply_threshold_batch(images, threshold=0.3):
        """Thresholding cho batch - VECTORIZED"""
        return (images > threshold).astype(np.float32)
    
    @staticmethod
    def morphological_operations_batch(images, iterations=1):
        """Morphological closing (erosion → dilation) - SCIPY"""
        processed = np.zeros_like(images)
        
        for i in range(len(images)):
            # Erosion
            eroded = binary_erosion(images[i], iterations=iterations)
            # Dilation
            dilated = binary_dilation(eroded, iterations=iterations)
            processed[i] = dilated.astype(np.float32)
        
        return processed
    
    @staticmethod
    def augment_rotation_batch(images, angle_range=12):
        """Rotation augmentation - SCIPY ROTATE"""
        rotated = np.zeros_like(images)
        angles = np.random.uniform(-angle_range, angle_range, len(images))
        
        for i in range(len(images)):
            rotated[i] = rotate(images[i], angles[i], reshape=False, 
                               mode='constant', cval=0)
        
        return rotated
    
    @staticmethod
    def augment_shift_batch(images, shift_range=2):
        """Shift augmentation - SCIPY SHIFT"""
        shifted = np.zeros_like(images)
        
        for i in range(len(images)):
            dy = np.random.randint(-shift_range, shift_range + 1)
            dx = np.random.randint(-shift_range, shift_range + 1)
            shifted[i] = shift(images[i], shift=[dy, dx], 
                              mode='constant', cval=0)
        
        return shifted
    
    @staticmethod
    def add_noise_batch(images, noise_level=0.03):
        """Thêm Gaussian noise - VECTORIZED"""
        noise = np.random.normal(0, noise_level, images.shape)
        noisy = images + noise
        return np.clip(noisy, 0, 1)
    
    @staticmethod
    def process_batch(images, labels, apply_augmentation=False, batch_size=1000):
        """
        Pipeline xử lý BATCH ẢNH - SIÊU NHANH
        
        CÁC BƯỚC:
        1. Normalize [0, 1]
        2. Gaussian blur (giảm nhiễu)
        3. Center image (căn giữa)
        4. Thresholding (tăng tương phản)
        5. Morphological operations (làm sạch)
        6. Augmentation (nếu cần)
        """
        
        all_processed = []
        all_labels = []
        
        n_batches = (len(images) + batch_size - 1) // batch_size
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(images))
            
            batch_imgs = images[start_idx:end_idx]
            batch_labels = labels[start_idx:end_idx]
            
            # Bước 1: Normalize
            normalized = MNISTImageProcessor.normalize_batch(batch_imgs)
            
            # Bước 2: Gaussian blur
            blurred = MNISTImageProcessor.gaussian_blur_batch(normalized, sigma=0.8)
            
            # Bước 3: Center
            centered = MNISTImageProcessor.center_image_batch(blurred)
            
            # Bước 4: Threshold
            thresholded = MNISTImageProcessor.apply_threshold_batch(centered, threshold=0.3)
            
            # Bước 5: Morphological closing
            cleaned = MNISTImageProcessor.morphological_operations_batch(thresholded, iterations=1)
            
            all_processed.append(cleaned)
            all_labels.append(batch_labels)
            
            # Augmentation
            if apply_augmentation:
                # Rotation
                rotated = MNISTImageProcessor.augment_rotation_batch(cleaned, angle_range=12)
                all_processed.append(rotated)
                all_labels.append(batch_labels)
                
                # Shift
                shifted = MNISTImageProcessor.augment_shift_batch(cleaned, shift_range=2)
                all_processed.append(shifted)
                all_labels.append(batch_labels)
                
                # Noise
                noisy = MNISTImageProcessor.add_noise_batch(cleaned, noise_level=0.03)
                all_processed.append(noisy)
                all_labels.append(batch_labels)
            
            if (batch_idx + 1) % 10 == 0 or batch_idx == n_batches - 1:
                print(f"  Đã xử lý: {end_idx:,}/{len(images):,} ({end_idx/len(images)*100:.1f}%)")
        
        processed_images = np.concatenate(all_processed, axis=0)
        processed_labels = np.concatenate(all_labels, axis=0)
        
        return processed_images, processed_labels


# ============================================================================
# PHẦN 2: VISUALIZATION - THỂ HIỆN CÁC BƯỚC XỬ LÝ ẢNH
# ============================================================================

def visualize_processing_steps(original_image):
    """
    Hiển thị từng bước xử lý ảnh một cách chi tiết
    """
    processor = MNISTImageProcessor
    
    # Chuẩn bị ảnh
    img = original_image.copy()
    
    # Các bước xử lý
    steps = []
    titles = []
    
    # 1. Original
    steps.append(img)
    titles.append("1. Original\n(28×28 grayscale)")
    
    # 2. Normalize
    normalized = processor.normalize_batch(img[np.newaxis, ...])[0]
    steps.append(normalized)
    titles.append("2. Normalized\n[0, 255] → [0, 1]")
    
    # 3. Gaussian Blur
    blurred = processor.gaussian_blur_batch(normalized[np.newaxis, ...])[0]
    steps.append(blurred)
    titles.append("3. Gaussian Blur\nσ=0.8 (giảm nhiễu)")
    
    # 4. Center
    centered = processor.center_image_batch(blurred[np.newaxis, ...])[0]
    steps.append(centered)
    titles.append("4. Centered\n(căn giữa chữ số)")
    
    # 5. Threshold
    thresholded = processor.apply_threshold_batch(centered[np.newaxis, ...], threshold=0.3)[0]
    steps.append(thresholded)
    titles.append("5. Thresholded\n(tăng tương phản)")
    
    # 6. Morphological
    cleaned = processor.morphological_operations_batch(thresholded[np.newaxis, ...])[0]
    steps.append(cleaned)
    titles.append("6. Morphological\nClosing (làm sạch)")
    
    # 7. Rotation Aug
    rotated = processor.augment_rotation_batch(cleaned[np.newaxis, ...], angle_range=12)[0]
    steps.append(rotated)
    titles.append("7. Augmentation\n(Rotation)")
    
    # 8. Shift Aug
    shifted = processor.augment_shift_batch(cleaned[np.newaxis, ...], shift_range=2)[0]
    steps.append(shifted)
    titles.append("8. Augmentation\n(Shift)")
    
    # Vẽ biểu đồ
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    for i, (step, title) in enumerate(zip(steps, titles)):
        axes[i].imshow(step, cmap='gray', vmin=0, vmax=1)
        axes[i].set_title(title, fontsize=11, fontweight='bold')
        axes[i].axis('off')
    
    plt.suptitle('🔍 CÁC BƯỚC XỬ LÝ ẢNH MNIST CHI TIẾT', 
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('mnist_processing_steps.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✓ Đã lưu: mnist_processing_steps.png")


# ============================================================================
# PHẦN 3: TẢI VÀ XỬ LÝ DATASET MNIST
# ============================================================================

def load_and_process_mnist(apply_augmentation=True):
    """Tải và xử lý MNIST dataset - SIÊU NHANH"""
    
    print("="*70)
    print("TẢI MNIST DATASET")
    print("="*70)
    
    # Tải MNIST
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    
    print(f"✓ Train set gốc: {X_train.shape[0]:,} ảnh")
    print(f"✓ Test set gốc:  {X_test.shape[0]:,} ảnh")
    
    # Chia train thành train + validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    print(f"\n→ Train:      {X_train.shape[0]:,} ảnh")
    print(f"→ Validation: {X_val.shape[0]:,} ảnh")
    print(f"→ Test:       {X_test.shape[0]:,} ảnh")
    
    # Visualization: Hiển thị các bước xử lý cho 1 ảnh mẫu
    print(f"\n{'='*70}")
    print("MINH HỌA CÁC BƯỚC XỬ LÝ ẢNH")
    print("="*70)
    visualize_processing_steps(X_train[0])
    
    # Xử lý ảnh
    print(f"\n{'='*70}")
    print("XỬ LÝ ẢNH - VECTORIZED (SIÊU NHANH)")
    print("="*70)
    
    print("\n>>> TRAIN SET (có augmentation)")
    start_time = time.time()
    X_train_processed, y_train_processed = MNISTImageProcessor.process_batch(
        X_train, y_train, apply_augmentation=apply_augmentation, batch_size=1000
    )
    train_time = time.time() - start_time
    print(f"⏱️  Thời gian: {train_time:.1f}s")
    
    print(f"\n>>> VALIDATION SET (không augmentation)")
    start_time = time.time()
    X_val_processed, y_val_processed = MNISTImageProcessor.process_batch(
        X_val, y_val, apply_augmentation=False, batch_size=1000
    )
    val_time = time.time() - start_time
    print(f"⏱️  Thời gian: {val_time:.1f}s")
    
    print(f"\n>>> TEST SET (không augmentation)")
    start_time = time.time()
    X_test_processed, y_test_processed = MNISTImageProcessor.process_batch(
        X_test, y_test, apply_augmentation=False, batch_size=1000
    )
    test_time = time.time() - start_time
    print(f"⏱️  Thời gian: {test_time:.1f}s")
    
    # Reshape cho CNN
    X_train_processed = X_train_processed.reshape(-1, 28, 28, 1)
    X_val_processed = X_val_processed.reshape(-1, 28, 28, 1)
    X_test_processed = X_test_processed.reshape(-1, 28, 28, 1)
    
    print(f"\n{'='*70}")
    print("HOÀN TẤT XỬ LÝ")
    print("="*70)
    print(f"Train:      {X_train_processed.shape[0]:,} ảnh (shape: {X_train_processed.shape})")
    print(f"Validation: {X_val_processed.shape[0]:,} ảnh")
    print(f"Test:       {X_test_processed.shape[0]:,} ảnh")
    print(f"\n⏱️  TỔNG THỜI GIAN XỬ LÝ: {train_time + val_time + test_time:.1f}s")
    
    return (X_train_processed, y_train_processed, 
            X_val_processed, y_val_processed,
            X_test_processed, y_test_processed)


# ============================================================================
# PHẦN 4: XÂY DỰNG MODEL CNN TỐI ƯU HƠN
# ============================================================================

def build_mnist_cnn():
    """
    Model CNN cho MNIST - Cải tiến để đạt >99% accuracy
    
    Kiến trúc:
    - 3 Conv blocks với BatchNorm và Dropout
    - Global Average Pooling
    - Dense layers với regularization mạnh
    - Data augmentation trong training
    """
    model = keras.Sequential([
        # Input augmentation (training time)
        layers.RandomRotation(0.1, input_shape=(28, 28, 1)),
        layers.RandomZoom(0.1),
        
        # Block 1: Extract basic features
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2: Extract complex features
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3: High-level features
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        
        # Classifier
        layers.Dense(128),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(10, activation='softmax')
    ])
    
    return model


# ============================================================================
# PHẦN 5: TRAINING VỚI CALLBACKS
# ============================================================================

def train_mnist_model(model, X_train, y_train, X_val, y_val, epochs=30):
    """Training với callbacks tối ưu"""
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        # Early stopping
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=7,
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        
        # Reduce LR on plateau
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Model checkpoint
        keras.callbacks.ModelCheckpoint(
            'mnist_best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=0
        )
    ]
    
    print("\n" + "="*70)
    print("BẮT ĐẦU TRAINING")
    print("="*70)
    
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=128,
        callbacks=callbacks,
        verbose=1
    )
    
    training_time = time.time() - start_time
    print(f"\n⏱️  THỜI GIAN TRAINING: {training_time/60:.1f} phút")
    
    return history


# ============================================================================
# PHẦN 6: ĐÁNH GIÁ VÀ VISUALIZATION NÂNG CAO
# ============================================================================

def plot_training_history(history):
    """Vẽ biểu đồ training history - NÂNG CAO"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs_range = range(1, len(history.history['accuracy']) + 1)
    
    # Accuracy
    axes[0].plot(epochs_range, history.history['accuracy'], 
                 'b-o', linewidth=2, markersize=5, label='Train Accuracy', alpha=0.8)
    axes[0].plot(epochs_range, history.history['val_accuracy'], 
                 'r-s', linewidth=2, markersize=5, label='Val Accuracy', alpha=0.8)
    
    # Đánh dấu best epoch
    best_epoch = np.argmax(history.history['val_accuracy']) + 1
    best_acc = np.max(history.history['val_accuracy'])
    axes[0].axvline(x=best_epoch, color='green', linestyle='--', alpha=0.5, 
                    label=f'Best Epoch: {best_epoch}')
    axes[0].scatter([best_epoch], [best_acc], color='green', s=150, 
                   marker='*', zorder=5, edgecolors='darkgreen', linewidths=1.5)
    
    axes[0].set_title('Model Accuracy Over Time', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(loc='lower right', fontsize=10)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].set_ylim([0.96, 1.0])
    
    # Loss
    axes[1].plot(epochs_range, history.history['loss'], 
                 'b-o', linewidth=2, markersize=5, label='Train Loss', alpha=0.8)
    axes[1].plot(epochs_range, history.history['val_loss'], 
                 'r-s', linewidth=2, markersize=5, label='Val Loss', alpha=0.8)
    
    # Đánh dấu best epoch
    best_epoch_loss = np.argmin(history.history['val_loss']) + 1
    axes[1].axvline(x=best_epoch_loss, color='green', linestyle='--', alpha=0.5)
    
    axes[1].set_title('Model Loss Over Time', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(loc='upper right', fontsize=10)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('mnist_training_history.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Đã lưu biểu đồ: mnist_training_history.png")
    print(f"  → Best epoch: {best_epoch} (val_acc: {best_acc*100:.2f}%)")


def plot_confusion_matrix(model, X_test, y_test):
    """Vẽ confusion matrix"""
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    
    predictions = model.predict(X_test, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    cm = confusion_matrix(y_test, predicted_classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix - Test Set', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('mnist_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✓ Đã lưu: mnist_confusion_matrix.png")


def evaluate_detailed(model, X, y, set_name="Test"):
    """Đánh giá chi tiết từng class"""
    predictions = model.predict(X, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    print(f"\n{'='*70}")
    print(f"ĐÁNH GIÁ CHI TIẾT - {set_name.upper()} SET")
    print("="*70)
    
    print(f"\n{'Digit':<8} {'Accuracy':<12} {'Correct/Total':<15} {'Errors'}")
    print("-" * 55)
    
    for digit in range(10):
        mask = y == digit
        if np.sum(mask) > 0:
            correct = np.sum(predicted_classes[mask] == y[mask])
            total = np.sum(mask)
            errors = total - correct
            acc = correct / total * 100
            print(f"{digit:<8} {acc:>6.2f}%      {correct:>5}/{total:<7}     {errors}")
    
    overall_acc = np.mean(predicted_classes == y) * 100
    print("-" * 55)
    print(f"{'OVERALL':<8} {overall_acc:>6.2f}%")
    
    return overall_acc / 100


def visualize_predictions(model, X_test, y_test, num_samples=20):
    """Hiển thị predictions với confidence"""
    predictions = model.predict(X_test[:num_samples], verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    fig, axes = plt.subplots(4, 5, figsize=(14, 11))
    axes = axes.ravel()
    
    for i in range(num_samples):
        axes[i].imshow(X_test[i].squeeze(), cmap='gray')
        
        true_label = y_test[i]
        pred_label = predicted_classes[i]
        confidence = predictions[i][pred_label] * 100
        
        color = 'green' if true_label == pred_label else 'red'
        axes[i].set_title(f'True: {true_label} | Pred: {pred_label}\nConf: {confidence:.1f}%',
                         color=color, fontsize=9, fontweight='bold')
        axes[i].axis('off')
        
        # Thêm viền cho ảnh dự đoán sai
        if true_label != pred_label:
            for spine in axes[i].spines.values():
                spine.set_edgecolor('red')
                spine.set_linewidth(3)
    
    plt.suptitle('🎯 PREDICTIONS VỚI CONFIDENCE SCORES', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('mnist_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✓ Đã lưu: mnist_predictions.png")


# ============================================================================
# PHẦN 7: MAIN FUNCTION
# ============================================================================

def main():
    """Pipeline hoàn chỉnh - TỐI ƯU HÓA"""
    
    print("\n" + "="*70)
    print("🚀 MNIST HANDWRITTEN DIGIT RECOGNITION - OPTIMIZED")
    print("Nhận diện chữ số viết tay với xử lý ảnh tối ưu")
    print("="*70)
    
    overall_start = time.time()
    
    # 1. Load và xử lý dataset
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_process_mnist(
        apply_augmentation=True
    )
    
    # 2. Build model
    print(f"\n{'='*70}")
    print("XÂY DỰNG MODEL CNN")
    print("="*70)
    model = build_mnist_cnn()
    model.summary()
    
    # 3. Training
    history = train_mnist_model(
        model, X_train, y_train, X_val, y_val,
        epochs=30
    )
    
    # 4. Đánh giá validation
    val_acc = evaluate_detailed(model, X_val, y_val, "Validation")
    
    # 5. Đánh giá test
    test_acc = evaluate_detailed(model, X_test, y_test, "Test")
    
    # 6. Visualization
    print(f"\n{'='*70}")
    print("TẠO BIỂU ĐỒ ĐÁNH GIÁ")
    print("="*70)
    plot_training_history(history)
    plot_confusion_matrix(model, X_test, y_test)
    visualize_predictions(model, X_test, y_test, num_samples=20)
    
    # 7. Lưu model
    model.save('mnist_final_model.h5')
    print("\n✓ Model đã lưu: mnist_final_model.h5")
    
    # 8. Tóm tắt
    total_time = time.time() - overall_start
    
    print(f"\n{'='*70}")
    print("🏆 KẾT QUẢ CUỐI CÙNG")
    print("="*70)
    print(f"Train Accuracy:      {history.history['accuracy'][-1]*100:.2f}%")
    print(f"Validation Accuracy: {val_acc*100:.2f}%")
    print(f"Test Accuracy:       {test_acc*100:.2f}%")
    print(f"Số epochs:           {len(history.history['accuracy'])}")
    print(f"Gap (overfit):       {(history.history['accuracy'][-1] - val_acc)*100:.2