"""
model.py
--------
Defines the CNN architecture used for plant disease classification.

Kept in its own file (separate from train_model.py) so that predict.py
and app.py can import build_model() without pulling in the training
loop / matplotlib / argument parsing code.

Architecture notes:
- 4 convolutional blocks (Conv2D -> BatchNorm -> ReLU -> MaxPool) with
  increasing filter counts (32 -> 64 -> 128 -> 256). This is a fairly
  standard "small CNN" that trains reasonably fast even on a CPU and
  gets good accuracy (~90%+) on PlantVillage-style datasets.
- Dropout before the dense layers to reduce overfitting, since plant
  leaf datasets are prone to memorizing background/lighting instead of
  actual disease patterns.
- If you have a GPU and want higher accuracy, swap this out for
  transfer learning (see the commented MobileNetV2 option below).
"""

from tensorflow.keras import layers, models


IMG_SIZE = (224, 224)   # width, height fed into the network
IMG_CHANNELS = 3         # RGB


def build_model(num_classes: int, img_size=IMG_SIZE, channels=IMG_CHANNELS):
    """Builds and compiles a CNN for multi-class leaf image classification."""

    model = models.Sequential(name="plant_disease_cnn")

    # Block 1
    model.add(layers.Input(shape=(img_size[0], img_size[1], channels)))
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(2, 2))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(2, 2))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(2, 2))

    # Block 4
    model.add(layers.Conv2D(256, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(2, 2))

    # Classifier head
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def build_transfer_learning_model(num_classes: int, img_size=IMG_SIZE, channels=IMG_CHANNELS):
    """
    Optional alternative: transfer learning with MobileNetV2.
    Usually converges faster and reaches higher accuracy, but needs the
    imagenet weights to be downloaded the first time you run it (~14 MB).

    To use this instead of build_model(), just import it in
    train_model.py: `from model import build_transfer_learning_model as build_model`
    """
    from tensorflow.keras.applications import MobileNetV2

    base = MobileNetV2(
        input_shape=(img_size[0], img_size[1], channels),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False  # freeze pretrained layers for the first pass

    model = models.Sequential(
        [
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="plant_disease_mobilenetv2",
    )

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model
