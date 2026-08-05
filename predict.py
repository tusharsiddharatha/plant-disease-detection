"""
predict.py
----------
Small helper module for loading the trained model and running a
prediction on a single image. Used by app.py (Streamlit) and can also
be run directly from the command line for a quick sanity check:

    python predict.py --image path/to/leaf.jpg
"""

import argparse
import json
import os

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

from model import IMG_SIZE

MODEL_PATH = os.path.join("model", "plant_disease_model.h5")
CLASS_NAMES_PATH = os.path.join("model", "class_names.json")


def load_trained_model(model_path: str = MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found at '{model_path}'. Run train_model.py first, "
            "or check the README for a download link to a pre-trained model."
        )
    return load_model(model_path)


def load_class_names(path: str = CLASS_NAMES_PATH):
    with open(path, "r") as f:
        return json.load(f)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resizes + normalizes a PIL image to match training preprocessing."""
    image = image.convert("RGB").resize(IMG_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)  # add batch dimension


def predict_image(model, class_names, image: Image.Image, top_k: int = 3):
    """
    Returns a list of (class_name, confidence) tuples, sorted by
    confidence descending, truncated to top_k.
    """
    batch = preprocess_image(image)
    probs = model.predict(batch, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][:top_k]
    return [(class_names[i], float(probs[i])) for i in top_indices]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a single prediction from the command line.")
    parser.add_argument("--image", type=str, required=True, help="Path to a leaf image.")
    args = parser.parse_args()

    model = load_trained_model()
    class_names = load_class_names()
    img = Image.open(args.image)

    results = predict_image(model, class_names, img)
    print("\nTop predictions:")
    for name, conf in results:
        print(f"  {name:<40s} {conf * 100:5.2f}%")
