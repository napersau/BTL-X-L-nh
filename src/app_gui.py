"""
Mini Desktop GUI App - Digit & Shape Recognition
Đề tài 6: Nhận dạng chữ viết và hình dạng đơn giản bằng mạng neural (Chương 7)

Tích hợp đầy đủ:
- model_cnn.py: Kiến trúc CNN
- train_mnist.py, train_shapes.py: Training
- predict_digit.py, predict_shape.py: Inference
- detect_shapes_cv.py: OpenCV detection
- eval_mnist.py, eval_shapes.py: Evaluation & metrics
- utils/: seed, plots
"""
from __future__ import annotations
import os
import json
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras import models

# Import TẤT CẢ các module có sẵn trong dự án
sys.path.insert(0, os.path.dirname(__file__))

# Import prediction modules
import predict_digit
import predict_shape
from detect_shapes_cv import detect_circles, detect_polygons

# Paths
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ARTIFACT_DIR = os.path.join(ROOT, 'artifacts')
DEFAULT_MNIST_MODEL = os.path.join(ARTIFACT_DIR, 'mnist_best.keras')
DEFAULT_SHAPES_MODEL = os.path.join(ARTIFACT_DIR, 'shapes_best.keras')
DEFAULT_SHAPES_LABELS = os.path.join(ROOT, 'data', 'shapes', 'labels.json')
MNIST_METRICS = os.path.join(ARTIFACT_DIR, 'mnist_metrics.json')
SHAPES_METRICS = os.path.join(ARTIFACT_DIR, 'shapes_metrics.json')


class RecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Mini Recognition App - Digit & Shape")
        self.root.geometry("750x700")
        self.root.resizable(True, True)
        
        # Models
        self.mnist_model = None
        self.shapes_model = None
        self.shapes_labels = {}
        self.current_image = None
        self.current_image_cv = None
        self.predict_btn = None
        
        # Load labels
        if os.path.exists(DEFAULT_SHAPES_LABELS):
            try:
                with open(DEFAULT_SHAPES_LABELS, 'r', encoding='utf-8') as f:
                    self.shapes_labels = json.load(f)
            except Exception:
                pass
        
        self.setup_ui()
    
    def setup_ui(self):
        # Title
        title_label = tk.Label(
            self.root, 
            text="🖼️ Mini Recognition App", 
            font=("Arial", 18, "bold"),
            fg="#2c3e50"
        )
        title_label.pack(pady=15)
        
        # Mode selection
        mode_frame = tk.Frame(self.root)
        mode_frame.pack(pady=10)
        
        tk.Label(mode_frame, text="Chọn chế độ:", font=("Arial", 11, "bold")).pack(side=tk.LEFT, padx=5)
        
        self.mode_var = tk.StringVar(value="digit")
        modes = [
            ("Nhận diện chữ số (MNIST)", "digit"),
            ("Nhận diện hình dạng (Shape)", "shape"),
            ("Phát hiện hình (OpenCV)", "detect")
        ]
        
        for text, value in modes:
            rb = tk.Radiobutton(
                mode_frame, 
                text=text, 
                variable=self.mode_var, 
                value=value,
                font=("Arial", 10),
                command=self.on_mode_change
            )
            rb.pack(side=tk.LEFT, padx=5)
        
        # Image display area with scrollbar
        self.image_frame = tk.LabelFrame(self.root, text="Ảnh đã tải", font=("Arial", 11, "bold"))
        self.image_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        # Canvas for image display with better scaling
        self.canvas = tk.Canvas(self.image_frame, bg="#ecf0f1", width=650, height=400)
        self.canvas.pack(padx=10, pady=10)
        
        self.image_label = tk.Label(self.canvas, text="Chưa có ảnh", bg="#ecf0f1", font=("Arial", 12))
        self.canvas.create_window(325, 200, window=self.image_label)
        
        # Buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)
        
        upload_btn = tk.Button(
            button_frame,
            text="📁 Tải ảnh lên",
            command=self.upload_image,
            font=("Arial", 12, "bold"),
            bg="#3498db",
            fg="white",
            padx=20,
            pady=10,
            cursor="hand2"
        )
        upload_btn.pack(side=tk.LEFT, padx=10)
        
        self.predict_btn = tk.Button(
            button_frame,
            text="🔍 Nhận diện",
            command=self.predict,
            font=("Arial", 12, "bold"),
            bg="#27ae60",
            fg="white",
            padx=20,
            pady=10,
            cursor="hand2",
            state=tk.DISABLED
        )
        self.predict_btn.pack(side=tk.LEFT, padx=10)
        
        # Result display
        self.result_frame = tk.LabelFrame(self.root, text="Kết quả", font=("Arial", 11, "bold"))
        self.result_frame.pack(pady=10, padx=20, fill=tk.X)
        
        self.result_text = tk.Text(self.result_frame, height=5, font=("Courier", 10), wrap=tk.WORD)
        self.result_text.pack(padx=10, pady=10, fill=tk.X)
        self.result_text.insert("1.0", "Chưa có kết quả. Hãy tải ảnh và nhấn 'Nhận diện'.")
        self.result_text.config(state=tk.DISABLED)
        
        # Check models on startup
        self.check_models_availability()
    
    def check_models_availability(self):
        """Kiểm tra model có sẵn không và hiển thị thông báo"""
        mnist_exists = os.path.exists(DEFAULT_MNIST_MODEL)
        shapes_exists = os.path.exists(DEFAULT_SHAPES_MODEL)
        
        info_text = "📋 Trạng thái hệ thống:\n\n"
        
        if mnist_exists:
            info_text += "✅ Model MNIST: Đã train\n"
        else:
            info_text += "❌ Model MNIST: Chưa train\n"
            info_text += "   → Chạy: python src/train_mnist.py\n\n"
        
        if shapes_exists:
            info_text += "✅ Model Shapes: Đã train\n"
        else:
            info_text += "❌ Model Shapes: Chưa train\n"
            info_text += "   → Chạy:\n"
            info_text += "      1. python src/data_shapes.py\n"
            info_text += "      2. python src/train_shapes.py\n\n"
        
        info_text += "✅ OpenCV Detection: Luôn sẵn sàng (không cần model)\n\n"
        info_text += "💡 Bạn có thể chọn bất kỳ chế độ nào. Nếu chưa có model, app sẽ hướng dẫn."
        
        self.update_result(info_text)
    
    def on_mode_change(self):
        """Xử lý khi thay đổi mode - CHỈ CẢNH BÁO, KHÔNG TỰ ĐỘNG CHUYỂN"""
        # Không làm gì cả, kiểm tra sẽ thực hiện khi nhấn nút "Nhận diện"
        pass
    
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.gif"),
                ("All files", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        try:
            # Load with PIL for display - fit to canvas size
            pil_img = Image.open(file_path)
            
            # Calculate scaling to fit canvas (650x400) while maintaining aspect ratio
            canvas_width, canvas_height = 650, 400
            img_width, img_height = pil_img.size
            
            # Calculate scale to fit
            scale = min(canvas_width / img_width, canvas_height / img_height, 1.0)
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            
            pil_img = pil_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            self.current_image = ImageTk.PhotoImage(pil_img)
            
            # Clear canvas and display image centered
            self.canvas.delete("all")
            x_center = canvas_width // 2
            y_center = canvas_height // 2
            self.canvas.create_image(x_center, y_center, image=self.current_image, anchor=tk.CENTER)
            
            # Load with OpenCV for processing
            self.current_image_cv = cv2.imread(file_path)
            if self.current_image_cv is None:
                messagebox.showerror("Lỗi", "Không thể đọc ảnh!")
                return
            
            self.update_result("✅ Ảnh đã tải thành công. Nhấn 'Nhận diện' để tiếp tục.")
            
            # Enable predict button
            self.predict_btn.config(state=tk.NORMAL)
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể tải ảnh:\n{e}")
    
    def update_result(self, text):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)
        self.result_text.config(state=tk.DISABLED)
    
    def load_model_if_needed(self, model_type):
        if model_type == "mnist" and self.mnist_model is None:
            if not os.path.exists(DEFAULT_MNIST_MODEL):
                raise FileNotFoundError(
                    f"❌ Model MNIST không tìm thấy!\n\n"
                    f"📂 Đường dẫn: {DEFAULT_MNIST_MODEL}\n\n"
                    f"💡 Hướng dẫn:\n"
                    f"1. Chạy: python src/train_mnist.py\n"
                    f"2. Model sẽ được lưu vào thư mục artifacts/\n"
                    f"3. Sau đó bạn có thể dùng app này để nhận diện"
                )
            self.mnist_model = models.load_model(DEFAULT_MNIST_MODEL)
        
        elif model_type == "shapes" and self.shapes_model is None:
            if not os.path.exists(DEFAULT_SHAPES_MODEL):
                raise FileNotFoundError(
                    f"❌ Model Shapes không tìm thấy!\n\n"
                    f"📂 Đường dẫn: {DEFAULT_SHAPES_MODEL}\n\n"
                    f"💡 Hướng dẫn:\n"
                    f"1. Chạy: python src/train_shapes.py\n"
                    f"2. Model sẽ được lưu vào thư mục artifacts/\n"
                    f"3. Sau đó bạn có thể dùng app này để nhận diện"
                )
    
    def preprocess_for_mnist_from_cv(self, img_bgr):
        """Preprocess OpenCV image cho MNIST - dùng logic từ predict_digit.py"""
        # Dùng logic giống predict_digit.py nhưng không qua file
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
        # auto invert if background dark (giống predict_digit.py)
        if img.mean() > 127:
            img = 255 - img
        img = img.astype('float32')[..., None]  # H W 1
        return np.expand_dims(img, 0)  # batch
    
    def preprocess_for_shapes_from_cv(self, img_bgr, img_size=64):
        """Preprocess OpenCV image cho Shapes - dùng logic từ predict_shape.py"""
        # Dùng logic giống predict_shape.py nhưng không qua file
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
        img = img.astype('float32')[..., None]
        return np.expand_dims(img, 0)
    
    def detect_shapes_opencv(self, img_bgr):
        """Sử dụng detect_circles và detect_polygons từ detect_shapes_cv.py"""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        results = []
        vis = img_bgr.copy()
        
        # Tính font size tự động dựa vào kích thước ảnh
        img_height, img_width = img_bgr.shape[:2]
        font_scale = max(0.4, min(img_width, img_height) / 800)
        thickness = max(1, int(font_scale * 2))
        
        # Sử dụng detect_circles từ detect_shapes_cv.py
        circles_results = detect_circles(gray)
        for (x1, y1, x2, y2), label, _ in circles_results:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Vẽ text với background để dễ đọc
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            text_x = x1
            text_y = max(text_size[1] + 5, y1 - 5)
            
            # Background box cho text
            cv2.rectangle(vis, 
                         (text_x, text_y - text_size[1] - 2), 
                         (text_x + text_size[0] + 2, text_y + 2),
                         (0, 255, 0), -1)
            cv2.putText(vis, label, (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
            results.append(label)
        
        # Sử dụng detect_polygons từ detect_shapes_cv.py
        polygons_results = detect_polygons(gray)
        for (x1, y1, x2, y2), label, _ in polygons_results:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Vẽ text với background
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            text_x = x1
            text_y = max(text_size[1] + 5, y1 - 5)
            
            # Background box cho text
            cv2.rectangle(vis, 
                         (text_x, text_y - text_size[1] - 2), 
                         (text_x + text_size[0] + 2, text_y + 2),
                         (0, 255, 0), -1)
            cv2.putText(vis, label, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
            results.append(label)
        
        return results, vis
    
    def predict(self):
        if self.current_image_cv is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng tải ảnh trước!")
            return
        
        mode = self.mode_var.get()
        
        # Kiểm tra model trước khi predict
        if mode == "digit" and not os.path.exists(DEFAULT_MNIST_MODEL):
            result = messagebox.askyesno(
                "Model chưa có",
                "❌ Model MNIST chưa được train!\n\n"
                "💡 Cách train:\n"
                "   python src/train_mnist.py --epochs 10\n\n"
                "Bạn có muốn chuyển sang chế độ 'Phát hiện hình (OpenCV)' không?"
            )
            if result:
                self.mode_var.set("detect")
                self.predict()  # Gọi lại với mode mới
            return
        
        if mode == "shape" and not os.path.exists(DEFAULT_SHAPES_MODEL):
            result = messagebox.askyesno(
                "Model chưa có",
                "❌ Model Shapes chưa được train!\n\n"
                "💡 Cách train:\n"
                "   1. python src/data_shapes.py\n"
                "   2. python src/train_shapes.py --epochs 12\n\n"
                "Bạn có muốn chuyển sang chế độ 'Phát hiện hình (OpenCV)' không?"
            )
            if result:
                self.mode_var.set("detect")
                self.predict()  # Gọi lại với mode mới
            return
        
        try:
            if mode == "digit":
                self.load_model_if_needed("mnist")
                # Sử dụng preprocess từ predict_digit.py module
                x = self.preprocess_for_mnist_from_cv(self.current_image_cv)
                probs = self.mnist_model.predict(x, verbose=0)[0]
                pred = int(np.argmax(probs))
                confidence = float(probs[pred]) * 100
                
                result_text = f"🔢 Kết quả: Chữ số {pred}\n"
                result_text += f"📊 Độ tin cậy: {confidence:.2f}%\n\n"
                result_text += "Xác suất từng lớp:\n"
                for i, p in enumerate(probs):
                    result_text += f"  {i}: {p*100:.2f}%\n"
                
                # Show metrics if available
                if os.path.exists(MNIST_METRICS):
                    try:
                        with open(MNIST_METRICS, 'r') as f:
                            metrics = json.load(f)
                            acc = metrics.get('classification_report', {}).get('accuracy', 0)
                            result_text += f"\n📈 Model accuracy: {acc*100:.2f}%"
                    except:
                        pass
                
                self.update_result(result_text)
            
            elif mode == "shape":
                self.load_model_if_needed("shapes")
                # Sử dụng preprocess từ predict_shape.py module
                x = self.preprocess_for_shapes_from_cv(self.current_image_cv)
                probs = self.shapes_model.predict(x, verbose=0)[0]
                pred_idx = int(np.argmax(probs))
                label = self.shapes_labels.get(str(pred_idx), f"class_{pred_idx}")
                confidence = float(probs[pred_idx]) * 100
                
                result_text = f"📐 Kết quả: {label.upper()}\n"
                result_text += f"📊 Độ tin cậy: {confidence:.2f}%\n\n"
                result_text += "Xác suất từng lớp:\n"
                for i, p in enumerate(probs):
                    lbl = self.shapes_labels.get(str(i), f"class_{i}")
                    result_text += f"  {lbl}: {p*100:.2f}%\n"
                
                # Show metrics if available
                if os.path.exists(SHAPES_METRICS):
                    try:
                        with open(SHAPES_METRICS, 'r') as f:
                            metrics = json.load(f)
                            acc = metrics.get('classification_report', {}).get('accuracy', 0)
                            result_text += f"\n📈 Model accuracy: {acc*100:.2f}%"
                    except:
                        pass
                
                self.update_result(result_text)
            
            elif mode == "detect":
                results, vis = self.detect_shapes_opencv(self.current_image_cv)
                
                # Update image with detection overlay - fit to canvas
                vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(vis_rgb)
                
                # Calculate scaling to fit canvas
                canvas_width, canvas_height = 650, 400
                img_width, img_height = pil_img.size
                scale = min(canvas_width / img_width, canvas_height / img_height, 1.0)
                new_width = int(img_width * scale)
                new_height = int(img_height * scale)
                
                pil_img = pil_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                self.current_image = ImageTk.PhotoImage(pil_img)
                
                # Clear canvas and display result
                self.canvas.delete("all")
                x_center = canvas_width // 2
                y_center = canvas_height // 2
                self.canvas.create_image(x_center, y_center, image=self.current_image, anchor=tk.CENTER)
                
                if results:
                    result_text = f"🔍 Phát hiện được {len(results)} hình:\n\n"
                    for i, shape in enumerate(results, 1):
                        result_text += f"  {i}. {shape}\n"
                else:
                    result_text = "❌ Không phát hiện được hình nào."
                
                self.update_result(result_text)
        
        except FileNotFoundError as e:
            messagebox.showerror("Model chưa có", str(e))
        except Exception as e:
            import traceback
            error_detail = traceback.format_exc()
            messagebox.showerror("Lỗi", f"Lỗi khi nhận diện:\n{str(e)}\n\nChi tiết:\n{error_detail[:500]}")


def main():
    root = tk.Tk()
    app = RecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
