import numpy as np
from PIL import Image, ImageOps
import io
import base64
from scipy.ndimage import label, find_objects, center_of_mass, shift, binary_dilation, sobel, generate_binary_structure
import tensorflow as tf

def base64_to_image(base64_string):
    if "base64," in base64_string:
        base64_string = base64_string.split(",")[1]
    img_data = base64.b64decode(base64_string)
    img = Image.open(io.BytesIO(img_data)).convert('L')
    return np.array(img)

def image_to_base64(numpy_img):
    if numpy_img.dtype != np.uint8:
        if np.max(numpy_img) <= 1.0:
            numpy_img = (numpy_img * 255).astype(np.uint8)
        else:
            numpy_img = numpy_img.astype(np.uint8)
    img = Image.fromarray(numpy_img)
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode()

def smart_resize_pad(img, target_size, bg_color=0):
    """
    Resize giữ tỉ lệ.
    bg_color: 0 cho nền đen (MNIST), 255 cho nền trắng (Shapes)
    """
    h, w = img.shape
    target_h, target_w = target_size
    
    scale = min(target_h/h, target_w/w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    pil_img = Image.fromarray(img)
    pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized = np.array(pil_img)
    
    # Tạo nền theo màu chỉ định
    final_img = np.full(target_size, bg_color, dtype=np.uint8)
    
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    
    final_img[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    
    return final_img

def segment_objects(binary_img, threshold=0.3, min_size=10):
    labeled_array, num_features = label(binary_img > (threshold * 255))
    objects = find_objects(labeled_array)
    segments = []
    objects.sort(key=lambda x: x[1].start)
    for slice_y, slice_x in objects:
        roi = binary_img[slice_y, slice_x]
        if roi.shape[0] < min_size or roi.shape[1] < min_size: continue
        segments.append(roi)
    return segments

# --- MNIST: Giữ nguyên logic Nền Đen - Chữ Trắng ---
def process_mnist_input(img_array):
    steps = []
    # MNIST input luôn cần nền đen chữ trắng
    if np.mean(img_array) > 127: img_array = 255 - img_array
    steps.append(("1. Input Raw", image_to_base64(img_array)))

    chars = segment_objects(img_array)
    processed_chars = []
    vis_segments = []
    
    if not chars: return np.array([]), steps

    for char in chars:
        vis_segments.append(smart_resize_pad(char, (50, 50), bg_color=0))
        # Resize về 20x20 rồi pad vào 28x28
        padded = smart_resize_pad(char, (20, 20), bg_color=0)
        final_char = np.zeros((28, 28), dtype=np.uint8)
        
        cy, cx = center_of_mass(padded)
        shift_y, shift_x = 14 - (cy + 4), 14 - (cx + 4)
        
        final_char[4:24, 4:24] = padded
        final_char = shift(final_char, shift=[shift_y, shift_x], mode='constant', cval=0)
        processed_chars.append(final_char)

    if vis_segments: steps.append(("2. Segmented", image_to_base64(np.hstack(vis_segments))))
    if processed_chars:
        combined = np.hstack(processed_chars)
        steps.append(("3. Center & Pad (28x28)", image_to_base64(combined)))

    return np.array(processed_chars).astype(np.float32).reshape(-1, 28, 28, 1) / 255.0, steps

# --- MNIST UPLOAD: Xử lý ảnh upload trực tiếp (không có viền) ---
def process_mnist_upload(img_array):
    """
    Xử lý ảnh upload cho MNIST - giả định ảnh đã được crop sẵn
    Không có viền đen, xử lý trực tiếp toàn bộ ảnh
    """
    steps = []
    
    # Chuẩn hóa: nền đen chữ trắng
    if np.mean(img_array) > 127:
        img_array = 255 - img_array
    steps.append(("1. INPUT RAW", image_to_base64(img_array)))
    
    # Tìm bounding box của nội dung (loại bỏ viền thừa)
    binary = img_array > 30
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        return np.array([]), steps
    
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    # Thêm padding nhỏ
    pad = 5
    rmin = max(0, rmin - pad)
    rmax = min(img_array.shape[0], rmax + pad)
    cmin = max(0, cmin - pad)
    cmax = min(img_array.shape[1], cmax + pad)
    
    cropped = img_array[rmin:rmax+1, cmin:cmax+1]
    steps.append(("2. CROPPED (Remove Border)", image_to_base64(cropped)))
    
    # Xem có nhiều chữ số không (segment nếu cần)
    chars = segment_objects(cropped, threshold=0.2, min_size=15)
    
    if len(chars) == 0:
        # Xử lý như 1 ảnh duy nhất
        chars = [cropped]
    
    processed_chars = []
    vis_segments = []
    
    for char in chars:
        vis_segments.append(smart_resize_pad(char, (50, 50), bg_color=0))
        
        # Resize về 20x20 rồi pad vào 28x28
        padded = smart_resize_pad(char, (20, 20), bg_color=0)
        final_char = np.zeros((28, 28), dtype=np.uint8)
        
        cy, cx = center_of_mass(padded)
        shift_y, shift_x = 14 - (cy + 4), 14 - (cx + 4)
        
        final_char[4:24, 4:24] = padded
        final_char = shift(final_char, shift=[shift_y, shift_x], mode='constant', cval=0)
        processed_chars.append(final_char)
    
    if len(chars) > 1:
        steps.append(("3. SEGMENTED", image_to_base64(np.hstack(vis_segments))))
    
    if processed_chars:
        combined = np.hstack(processed_chars)
        steps.append(("4. CENTER & PAD (28x28)", image_to_base64(combined)))
    
    return np.array(processed_chars).astype(np.float32).reshape(-1, 28, 28, 1) / 255.0, steps

# --- SHAPES: KHỚP CHÍNH XÁC VỚI TRAINING PIPELINE ---
def process_shape_input(img_array):
    steps = []
    
    # B1: Chuẩn hóa input đầu vào (nền đen nét trắng để cắt hình)
    if np.mean(img_array) > 127: img_array = 255 - img_array
    steps.append(("1. Input Raw (Canvas)", image_to_base64(img_array)))
    
    # B2: Cắt hình
    shapes = segment_objects(img_array, threshold=0.2)
    processed_shapes = []
    
    vis_thick = []
    vis_inverted = []
    vis_final = []
    
    if not shapes: return np.array([]), steps
    
    for shape in shapes:
        # B3: Làm đậm nét vẽ
        struct = generate_binary_structure(2, 1)
        thickened = binary_dilation(shape, structure=struct, iterations=2).astype(np.uint8) * 255
        vis_thick.append(smart_resize_pad(thickened, (64, 64), bg_color=0))
        
        # B4: ĐẢO NGƯỢC MÀU: Nền Trắng (255) - Nét Đen (0)
        inverted_shape = 255 - thickened
        resized = smart_resize_pad(inverted_shape, (64, 64), bg_color=255)
        vis_inverted.append(resized)
        
        # B5: KHỚP VỚI TRAINING PIPELINE
        # Normalize về [0,1] (Nền=1.0, Nét=0)
        img_float = resized.astype(np.float32) / 255.0
        
        # Sobel edge detection (giống training)
        sx = sobel(img_float, axis=0, mode='constant')
        sy = sobel(img_float, axis=1, mode='constant')
        sob = np.hypot(sx, sy)
        
        # Edge enhancement (alpha=0.3 như training)
        enhanced = img_float + 0.3 * sob  # Đổi từ 0.5 → 0.3
        enhanced = np.clip(enhanced, 0, 1)
        
        processed_shapes.append(enhanced)
        vis_final.append((enhanced * 255).astype(np.uint8))

    if vis_thick:
        steps.append(("2. Thicken Lines", image_to_base64(np.hstack(vis_thick))))
    if vis_inverted:
        steps.append(("3. Invert (White BG, Black Line)", image_to_base64(np.hstack(vis_inverted))))
    if vis_final:
        steps.append(("4. Enhanced (Sobel α=0.3)", image_to_base64(np.hstack(vis_final))))
        
    final_input = np.array(processed_shapes).reshape(-1, 64, 64, 1)
    return final_input, steps

# --- SHAPES UPLOAD: KHỚP CHÍNH XÁC VỚI TRAINING ---
def process_shape_upload(img_array):
    """
    Xử lý ảnh upload cho hình học - khớp 100% với training pipeline
    """
    steps = []
    
    # Chuẩn hóa: nền đen nét trắng
    if np.mean(img_array) > 127:
        img_array = 255 - img_array
    steps.append(("1. INPUT RAW", image_to_base64(img_array)))
    
    # Tìm bounding box (loại bỏ viền thừa)
    binary = img_array > 30
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        return np.array([]), steps
    
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    # Padding
    pad = 10
    rmin = max(0, rmin - pad)
    rmax = min(img_array.shape[0], rmax + pad)
    cmin = max(0, cmin - pad)
    cmax = min(img_array.shape[1], cmax + pad)
    
    cropped = img_array[rmin:rmax+1, cmin:cmax+1]
    steps.append(("2. CROPPED", image_to_base64(cropped)))
    
    # Segment
    shapes = segment_objects(cropped, threshold=0.2, min_size=20)
    
    if len(shapes) == 0:
        shapes = [cropped]
    
    processed_shapes = []
    vis_thick = []
    vis_inverted = []
    vis_final = []
    
    for shape in shapes:
        # Làm đậm nét
        struct = generate_binary_structure(2, 1)
        thickened = binary_dilation(shape, structure=struct, iterations=2).astype(np.uint8) * 255
        vis_thick.append(smart_resize_pad(thickened, (64, 64), bg_color=0))
        
        # Đảo ngược: Nền trắng (255) - Nét đen (0)
        inverted_shape = 255 - thickened
        resized = smart_resize_pad(inverted_shape, (64, 64), bg_color=255)
        vis_inverted.append(resized)
        
        # KHỚP VỚI TRAINING PIPELINE
        # Normalize về [0,1]
        img_float = resized.astype(np.float32) / 255.0
        
        # Sobel edge detection
        sx = sobel(img_float, axis=0, mode='constant')
        sy = sobel(img_float, axis=1, mode='constant')
        sob = np.hypot(sx, sy)
        
        # Edge enhancement (alpha=0.3 như training)
        enhanced = img_float + 0.3 * sob  # Đổi từ 0.5 → 0.3
        enhanced = np.clip(enhanced, 0, 1)
        
        processed_shapes.append(enhanced)
        vis_final.append((enhanced * 255).astype(np.uint8))
    
    if len(shapes) > 1:
        steps.append(("3. THICKENED (Multi)", image_to_base64(np.hstack(vis_thick))))
    else:
        steps.append(("3. THICKENED", image_to_base64(vis_thick[0])))
    
    steps.append(("4. INVERTED (White BG, Black Line)", image_to_base64(np.hstack(vis_inverted))))
    steps.append(("5. ENHANCED (Sobel α=0.3)", image_to_base64(np.hstack(vis_final))))
    
    final_input = np.array(processed_shapes).reshape(-1, 64, 64, 1)
    return final_input, steps