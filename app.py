import os
import json
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import tensorflow as tf
from flask_cors import CORS

MODEL_PATH = "efficientnet_multiclass.h5"
CLASS_INDEX_PATH = "class_indices.json"

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load class names
with open(CLASS_INDEX_PATH, "r") as f:
    class_indices = json.load(f)

# Convert {label: index} → list
index_to_label = {v: k for k, v in class_indices.items()}
class_names = [index_to_label[i] for i in range(len(index_to_label))]

IMG_SIZE = (224, 224)

def prepare_image(file_bytes):
    img = Image.open(file_bytes).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

app = Flask(__name__, static_folder=".")
CORS(app)

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    img_bytes = file.stream

    x = prepare_image(img_bytes)
    preds = model.predict(x)[0]

    top_idx = int(np.argmax(preds))
    label = class_names[top_idx]
    confidence = float(preds[top_idx])

    # Return full prediction list
    full = [
        {"label": class_names[i], "confidence": float(preds[i])}
        for i in range(len(preds))
    ]
    full = sorted(full, key=lambda x: x["confidence"], reverse=True)

    return jsonify({
        "label": label,
        "confidence": confidence,
        "predictions": full
    })

if __name__ == "__main__":
    print("\n🔥 EfficientNet Model Loaded!")
    print("Class Names:", class_names)
    app.run(host="0.0.0.0", port=5000, debug=True)
