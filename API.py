from flask import Flask, request, jsonify
from joblib import load
from skimage.io import imread
from skimage.transform import resize
from skimage.color import rgb2gray, gray2rgb
from skimage.feature import hog
import numpy as np
import os

# --- CONFIG ---
IMG_SIZE = (128, 128)   # konsisten dengan training
MODEL_PATH = "svm_model.joblib"

# --- INIT APP ---
app = Flask(__name__)
model = load(MODEL_PATH)

# --- PREPROCESS FUNCTION ---
def preprocess_image(img_path, img_size=IMG_SIZE):
    img = imread(img_path)

    # pastikan RGB
    if img.ndim == 2:
        img = gray2rgb(img)
    if img.shape[-1] == 4:
        img = img[..., :3]

    # resize
    img_resized = resize(img, img_size, anti_aliasing=True)

    # grayscale → HOG
    gray = rgb2gray(img_resized)
    hog_features, _ = hog(
        gray,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        orientations=9,
        block_norm="L2-Hys",
        visualize=True
    )

    return hog_features.reshape(1, -1)

# --- ROUTES ---
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    # simpan sementara
    filepath = os.path.join("temp.jpg")
    file.save(filepath)

    # preprocessing
    features = preprocess_image(filepath)

    # prediksi
    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0]

    # hapus file sementara
    os.remove(filepath)

    return jsonify({
        "prediction": str(pred),
        "probabilities": prob.tolist()
    })

# --- MAIN ---
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
