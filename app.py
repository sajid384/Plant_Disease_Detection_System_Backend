from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from flask_cors import CORS   # 👈 CORS import

# Flask app init
app = Flask(__name__)
CORS(app)   # 👈 allow frontend (Next.js) requests

# ✅ Load trained model
MODEL_PATH = "plant_disease_model.keras"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# ✅ Aapke dataset ke classes (fill full list)
CLASS_NAMES = [
    "Apple Scab",
    "Apple Black Rot",
    "Apple Cedar Rust",
    "Apple Healthy",
    "Corn Cercospora Leaf Spot",
    "Corn Common Rust",
    "Corn Northern Leaf Blight",
    "Corn Healthy",
    # ⚠️ Yahan apni sari dataset classes add karo
]

# ✅ Preprocess function
def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((128, 128))   # 👈 agar aapka model 128x128 input pe trained hai
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0).astype("float32")
    return img_array

# ✅ Health check route
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": True})

# ✅ Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    img_bytes = file.read()
    img_array = preprocess_image(img_bytes)

    try:
        # Model prediction
        predictions = model.predict(img_array)
        class_index = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0]))

        result = {
            "class": CLASS_NAMES[class_index] if class_index < len(CLASS_NAMES) else str(class_index),
            "confidence": round(confidence, 4)
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
