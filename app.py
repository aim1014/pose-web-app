from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib
import os
import base64

app = Flask(__name__)
CORS(app)

MODEL_DIR = 'models/'

# Load model
print("📦 Loading models...")
svm = joblib.load(os.path.join(MODEL_DIR, 'svm_model_optimized.pkl'))
mlp = joblib.load(os.path.join(MODEL_DIR, 'mlp_model_optimized.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler_optimized.pkl'))
label_encoder = joblib.load(os.path.join(MODEL_DIR, 'label_encoder_optimized.pkl'))
print("✅ Model siap!")

current_model = mlp
current_model_name = "MLP"

# MediaPipe – mode gambar (tanpa timestamp)
task_file = os.path.join(MODEL_DIR, 'pose_landmarker_lite.task')
base_options = python.BaseOptions(model_asset_path=task_file)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    min_pose_detection_confidence=0.5,
)
pose_landmarker = vision.PoseLandmarker.create_from_options(options)
print("✅ MediaPipe siap")

# Preprocessing sederhana: cerahin dikit
def prepare_image(img):
    img = cv2.convertScaleAbs(img, alpha=1.1, beta=10)
    return img

def get_landmarks(img):
    rgb = cv2.cvtColor(prepare_image(img), cv2.COLOR_BGR2RGB)
    result = pose_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        return None
    # Ambil x,y,z,visibility dari semua landmark
    data = []
    for lm in result.pose_landmarks[0]:
        data.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(data).reshape(1, -1)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/switch/<model_type>', methods=['POST'])
def switch(model_type):
    global current_model, current_model_name
    if model_type == 'svm':
        current_model, current_model_name = svm, "SVM"
    elif model_type == 'mlp':
        current_model, current_model_name = mlp, "MLP"
    else:
        return jsonify({'error': 'Model ga ada'}), 400
    return jsonify({'model': current_model_name})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil gambar dari request
        img_data = request.json['image'].split(',')[1]
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        landmarks = get_landmarks(img)
        if landmarks is None:
            return jsonify({'error': 'Tidak ada pose'}), 400

        # Prediksi
        scaled = scaler.transform(landmarks)
        pred = current_model.predict(scaled)[0]
        proba = current_model.predict_proba(scaled)[0]
        conf = max(proba)
        label = label_encoder.classes_[pred]

        return jsonify({
            'label': label,
            'confidence': float(conf),
            'model': current_model_name
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n🚀 Running di http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)