# app.py
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from utils import base64_to_image, process_mnist_input, process_shape_input, process_mnist_upload, process_shape_upload

app = Flask(__name__)

# Load Models
print("Đang tải models...")
try:
    mnist_model = tf.keras.models.load_model('models/mnist_final_model.h5')
    shape_model = tf.keras.models.load_model('models/geometric_shapes_model_optimized.h5')
    print("✓ Đã tải xong models!")
except Exception as e:
    print(f"Lỗi tải model: {e}")
    print("Hãy đảm bảo bạn đã đặt file .h5 vào thư mục models/")

SHAPE_CLASSES = ['circle', 'kite', 'parallelogram', 'rectangle', 'rhombus', 'square', 'trapezoid', 'triangle']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_digit', methods=['POST'])
def predict_digit():
    data = request.json['image']
    img_array = base64_to_image(data)
    
    # Xử lý ảnh
    processed_imgs, steps = process_mnist_input(img_array)
    
    if len(processed_imgs) == 0:
        return jsonify({'result': 'Không tìm thấy số', 'steps': steps})
    
    # Dự đoán
    predictions = mnist_model.predict(processed_imgs)
    predicted_labels = np.argmax(predictions, axis=1)
    confidences = np.max(predictions, axis=1)
    
    # Tạo chuỗi kết quả
    result_str = "".join([str(d) for d in predicted_labels])
    detail_str = " | ".join([f"{d} ({c:.1%})" for d, c in zip(predicted_labels, confidences)])
    
    # Top 3 predictions cho mỗi chữ số
    top_predictions = []
    for i, pred in enumerate(predictions):
        top_3_indices = np.argsort(pred)[-3:][::-1]
        top_3_probs = pred[top_3_indices]
        top_predictions.append([
            {"label": int(idx), "confidence": float(prob)} 
            for idx, prob in zip(top_3_indices, top_3_probs)
        ])
    
    return jsonify({
        'result': result_str,
        'details': detail_str,
        'top_predictions': top_predictions,
        'steps': steps
    })

@app.route('/predict_shape', methods=['POST'])
def predict_shape():
    data = request.json['image']
    img_array = base64_to_image(data)
    
    processed_imgs, steps = process_shape_input(img_array)
    
    if len(processed_imgs) == 0:
        return jsonify({'result': 'Không tìm thấy hình', 'steps': steps})
        
    predictions = shape_model.predict(processed_imgs)
    predicted_indices = np.argmax(predictions, axis=1)
    
    results = [SHAPE_CLASSES[i] for i in predicted_indices]
    
    # Top 3 predictions cho mỗi hình
    top_predictions = []
    for i, pred in enumerate(predictions):
        top_3_indices = np.argsort(pred)[-3:][::-1]
        top_3_probs = pred[top_3_indices]
        top_predictions.append([
            {"label": SHAPE_CLASSES[int(idx)], "confidence": float(prob)} 
            for idx, prob in zip(top_3_indices, top_3_probs)
        ])
    
    return jsonify({
        'result': ", ".join(results),
        'top_predictions': top_predictions,
        'steps': steps
    })

@app.route('/predict_digit_upload', methods=['POST'])
def predict_digit_upload():
    """Endpoint riêng cho upload ảnh MNIST - không có viền canvas"""
    data = request.json['image']
    img_array = base64_to_image(data)
    
    # Xử lý ảnh upload (tự động crop viền)
    processed_imgs, steps = process_mnist_upload(img_array)
    
    if len(processed_imgs) == 0:
        return jsonify({'result': 'Không tìm thấy số', 'steps': steps})
    
    # Dự đoán
    predictions = mnist_model.predict(processed_imgs)
    predicted_labels = np.argmax(predictions, axis=1)
    confidences = np.max(predictions, axis=1)
    
    # Tạo chuỗi kết quả
    result_str = "".join([str(d) for d in predicted_labels])
    detail_str = " | ".join([f"{d} ({c:.1%})" for d, c in zip(predicted_labels, confidences)])
    
    # Top 3 predictions
    top_predictions = []
    for i, pred in enumerate(predictions):
        top_3_indices = np.argsort(pred)[-3:][::-1]
        top_3_probs = pred[top_3_indices]
        top_predictions.append([
            {"label": int(idx), "confidence": float(prob)} 
            for idx, prob in zip(top_3_indices, top_3_probs)
        ])
    
    return jsonify({
        'result': result_str,
        'details': detail_str,
        'top_predictions': top_predictions,
        'steps': steps
    })

@app.route('/predict_shape_upload', methods=['POST'])
def predict_shape_upload():
    """Endpoint riêng cho upload ảnh hình học - không có viền canvas"""
    data = request.json['image']
    img_array = base64_to_image(data)
    
    processed_imgs, steps = process_shape_upload(img_array)
    
    if len(processed_imgs) == 0:
        return jsonify({'result': 'Không tìm thấy hình', 'steps': steps})
        
    predictions = shape_model.predict(processed_imgs)
    predicted_indices = np.argmax(predictions, axis=1)
    
    results = [SHAPE_CLASSES[i] for i in predicted_indices]
    
    # Top 3 predictions
    top_predictions = []
    for i, pred in enumerate(predictions):
        top_3_indices = np.argsort(pred)[-3:][::-1]
        top_3_probs = pred[top_3_indices]
        top_predictions.append([
            {"label": SHAPE_CLASSES[int(idx)], "confidence": float(prob)} 
            for idx, prob in zip(top_3_indices, top_3_probs)
        ])
    
    return jsonify({
        'result': ", ".join(results),
        'top_predictions': top_predictions,
        'steps': steps
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)