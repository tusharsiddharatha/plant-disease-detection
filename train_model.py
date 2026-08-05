"""
train_model.py
---------------
Run this file on YOUR computer (with the dataset already downloaded)
to train the plant disease classifier.

Usage (from the project root, in a terminal / VS Code terminal):

    python train_model.py --data_dir dataset --epochs 15

What it does, step by step:
  1. Loads images from `dataset/` using Keras' ImageDataGenerator
     (expects one sub-folder per class, see README for the exact layout).
  2. Applies light data augmentation to the training split only.
  3. Builds the CNN from model.py.
  4. Trains it, with early stopping + a "save best model" checkpoint so
     you don't lose progress if training is interrupted.
  5. Saves:
       - model/plant_disease_model.h5   (the trained model)
       - model/class_names.json         (index -> class name mapping)
       - model/training_history.png     (accuracy/loss curves)
       - model/confusion_matrix.png     (evaluated on the validation split)

I've deliberately kept this as a plain script (not a notebook) so it's
easy to run from the VS Code terminal and re-run overnight if needed.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import build_model, build_transfer_learning_model, IMG_SIZE

MODEL_DIR = "model"


def build_model_for_training(architecture: str, num_classes: int):
    if architecture == "mobilenet":
        return build_transfer_learning_model(num_classes=num_classes)
    if architecture == "cnn":
        return build_model(num_classes=num_classes)
    raise ValueError(f"Unknown architecture: {architecture}")


def get_generators(data_dir: str, batch_size: int, val_split: float):
    """Creates train/validation generators with augmentation on the train split."""

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=val_split,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    # Validation data only gets rescaled - no augmentation, so metrics
    # reflect real-world performance.
    val_datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=val_split)

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_gen = val_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42,
    )

    return train_gen, val_gen


def plot_history(history, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="validation")
    axes[0].set_title("Accuracy over epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="validation")
    axes[1].set_title("Loss over epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved training curves to {out_path}")


def plot_confusion_matrix(val_gen, model, class_names, out_path):
    val_gen.reset()
    y_true = val_gen.classes
    y_pred_probs = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(max(6, len(class_names) * 0.5), max(5, len(class_names) * 0.5)))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (validation set)")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved confusion matrix to {out_path}")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


def main():
    parser = argparse.ArgumentParser(description="Train the plant disease detection CNN.")
    parser.add_argument("--data_dir", type=str, default="dataset",
                         help="Path to the dataset folder (one sub-folder per class).")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument(
        "--architecture",
        choices=("cnn", "mobilenet"),
        default="mobilenet",
        help="mobilenet (default) trains faster on the full PlantVillage set; cnn is lighter on disk.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel image loading workers for model.fit (0 = main process only; use 4-8 on Linux).",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise SystemExit(
            f"\nCouldn't find '{args.data_dir}'.\n"
            "Download the dataset first - see the README's 'Getting the dataset' section.\n"
        )

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading dataset...")
    train_gen, val_gen = get_generators(args.data_dir, args.batch_size, args.val_split)

    n_train = train_gen.samples
    n_val = val_gen.samples
    print(f"Training samples: {n_train:,}  |  Validation samples: {n_val:,}")

    class_indices = train_gen.class_indices  # {"Tomato___healthy": 0, ...}
    class_names = [name for name, _ in sorted(class_indices.items(), key=lambda kv: kv[1])]
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    print(f"Building model ({args.architecture})...")
    model = build_model_for_training(args.architecture, num_classes)
    model.summary()

    checkpoint_path = os.path.join(MODEL_DIR, "plant_disease_model.h5")
    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    print("Starting training...")
    use_mp = args.workers > 0 and os.name != "nt"
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        workers=args.workers,
        use_multiprocessing=use_mp,
    )

    plot_history(history, os.path.join(MODEL_DIR, "training_history.png"))
    plot_confusion_matrix(val_gen, model, class_names, os.path.join(MODEL_DIR, "confusion_matrix.png"))

    print(f"\nDone. Best model saved to: {checkpoint_path}")
    print("You can now run the Streamlit app with: streamlit run app.py")


if __name__ == "__main__":
    main()
