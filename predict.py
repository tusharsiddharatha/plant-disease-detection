"""
predict.py
----------
Small helper module for loading the trained model and running a
prediction on a single image. Used by app.py (Streamlit) and can also
be run directly from the command line for a quick sanity check:

    python predict.py --image path/to/leaf.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

from model import IMG_SIZE

MODEL_PATH = os.path.join("model", "plant_disease_model.h5")
CLASS_NAMES_PATH = os.path.join("model", "class_names.json")
CLASS_NAMES_URL_ENV = "PLANT_DISEASE_CLASS_NAMES_URL"


def resolve_model_path() -> str:
    return os.environ.get("PLANT_DISEASE_MODEL_PATH", MODEL_PATH)


def resolve_class_names_path() -> str:
    return os.environ.get("PLANT_DISEASE_CLASS_NAMES_PATH", CLASS_NAMES_PATH)


def resolve_class_names_url() -> str | None:
    return os.environ.get(CLASS_NAMES_URL_ENV)


def _download_file(url: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest_path.name} from {url} ...")
    urllib.request.urlretrieve(url, dest_path)
    print(f"Saved to {dest_path}")


def ensure_model_file(model_path: str | None = None, model_url: str | None = None) -> str:
    """
    Returns a local path to the .h5 weights. If the file is missing and
    model_url is set (or MODEL_URL env var), downloads it once.
    """
    path = model_path or resolve_model_path()
    url = model_url or os.environ.get("MODEL_URL")

    if os.path.isfile(path):
        return path

    if not url:
        raise FileNotFoundError(
            f"No trained model found at '{path}'. Train locally with train_model.py, "
            "commit model/plant_disease_model.h5 (Git LFS), or set MODEL_URL to a direct download link."
        )

    dest = Path(path)
    _download_file(url, dest)
    return path


def ensure_class_names_file(path: str | None = None, class_names_url: str | None = None) -> str:
    path = path or resolve_class_names_path()
    url = class_names_url or resolve_class_names_url()

    if os.path.isfile(path):
        return path

    if not url:
        raise FileNotFoundError(
            f"Missing class list at '{path}'. Run train_model.py, commit model/class_names.json, "
            "or set CLASS_NAMES_URL to a direct download link."
        )

    dest = Path(path)
    _download_file(url, dest)
    return path


def load_trained_model(model_path: str | None = None):
    path = ensure_model_file(model_path)
    return load_model(path, compile=False)


def load_class_names(path: str | None = None, class_names_url: str | None = None):
    names_path = ensure_class_names_file(path, class_names_url)
    with open(names_path, "r", encoding="utf-8") as f:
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
