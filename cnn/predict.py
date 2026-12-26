
"""
CHEST X-RAY PNEUMONIA CLASSIFICATION
CNN Prediction with Dataset Reference Verification
"""

import os
import argparse
import cv2
import numpy as np
from tensorflow.keras import layers, Model


# ============================================================
# 1. BUILD CNN ARCHITECTURE
# ============================================================

def build_model():
    channel_axis = -1
    img_input = layers.Input(shape=(224, 224, 3))

    x = layers.RandomFlip(
        "horizontal", name="augmentation_flip"
    )(img_input)

    x = layers.RandomRotation(
        0.05, name="augmentation_rotation"
    )(x)

    # BLOCK 1
    x = layers.Conv2D(
        32, (3, 3), padding="same",
        use_bias=False, name="block1_conv1"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block1_bn1"
    )(x)
    x = layers.Activation("relu", name="block1_act1")(x)

    x = layers.Conv2D(
        32, (3, 3), padding="same",
        use_bias=False, name="block1_conv2"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block1_bn2"
    )(x)
    x = layers.Activation("relu", name="block1_act2")(x)
    x = layers.MaxPooling2D(
        (2, 2), strides=(2, 2),
        padding="same", name="block1_pool"
    )(x)

    # BLOCK 2
    x = layers.Conv2D(
        64, (3, 3), padding="same",
        use_bias=False, name="block2_conv1"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block2_bn1"
    )(x)
    x = layers.Activation("relu", name="block2_act1")(x)

    x = layers.Conv2D(
        64, (3, 3), padding="same",
        use_bias=False, name="block2_conv2"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block2_bn2"
    )(x)
    x = layers.Activation("relu", name="block2_act2")(x)
    x = layers.MaxPooling2D(
        (2, 2), strides=(2, 2),
        padding="same", name="block2_pool"
    )(x)

    # BLOCK 3
    x = layers.Conv2D(
        128, (3, 3), padding="same",
        use_bias=False, name="block3_conv1"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block3_bn1"
    )(x)
    x = layers.Activation("relu", name="block3_act1")(x)

    x = layers.Conv2D(
        128, (3, 3), padding="same",
        use_bias=False, name="block3_conv2"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block3_bn2"
    )(x)
    x = layers.Activation(
        "relu", name="block311_act2"
    )(x)
    x = layers.MaxPooling2D(
        (3, 3), strides=(3, 3),
        padding="same", name="block3_pool"
    )(x)

    # ADDITIONAL CONVOLUTIONAL BLOCK
    x = layers.Conv2D(
        256, (3, 3), padding="same",
        use_bias=False, name="block31_conv1"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block31_bn1"
    )(x)
    x = layers.Activation("relu", name="block31_act1")(x)

    x = layers.Conv2D(
        128, (3, 3), padding="same",
        use_bias=False, name="block31_conv2"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block31_bn2"
    )(x)
    x = layers.Activation("relu", name="block31_act2")(x)
    x = layers.MaxPooling2D(
        (3, 3), strides=(3, 3),
        padding="same", name="block31_pool"
    )(x)

    # BLOCK 4
    x = layers.Conv2D(
        1024, (3, 3), padding="same",
        use_bias=False, name="block41_conv1"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block41_bn1"
    )(x)
    x = layers.Activation("relu", name="block41_act1")(x)

    x = layers.Conv2D(
        512, (3, 3), padding="same",
        use_bias=False, name="block41_conv2"
    )(x)
    x = layers.Dropout(
        0.5, name="block4_dropout"
    )(x)
    x = layers.BatchNormalization(
        axis=channel_axis, name="block4_bn2"
    )(x)
    x = layers.Activation("relu", name="block4_act2")(x)
    x = layers.MaxPooling2D(
        (3, 3), strides=(3, 3),
        padding="same", name="block4_pool"
    )(x)

    # FULLY CONNECTED LAYERS
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(
        512, activation="relu", name="fc1"
    )(x)
    x = layers.Dense(
        1024, activation="relu", name="fc11"
    )(x)
    x = layers.Dense(
        512, activation="relu", name="fc3"
    )(x)
    x = layers.Dense(
        512, activation="relu", name="fc4"
    )(x)
    x = layers.Dense(
        256, activation="relu", name="fc5"
    )(x)
    x = layers.Dense(
        64, activation="relu", name="fc6"
    )(x)
    x = layers.Dense(
        2, activation="softmax", name="predictions"
    )(x)

    return Model(
        inputs=img_input,
        outputs=x,
        name="own_build_model"
    )


# ============================================================
# 2. READ REFERENCE LABEL FROM DATASET
# ============================================================

def get_dataset_label(image_path):
    full_path = os.path.normpath(
        os.path.abspath(image_path)
    )

    parts = [
        part.upper()
        for part in full_path.split(os.sep)
    ]

    # Prefer the closest recognized dataset folder.
    for part in reversed(parts[:-1]):
        if part in ("NORMAL", "PNEUMONIA"):
            return part

    filename = os.path.basename(
        full_path
    ).upper()

    if "NORMAL" in filename:
        return "NORMAL"

    if "PNEUMONIA" in filename:
        return "PNEUMONIA"

    return None


# ============================================================
# 3. PREDICT AND COMPARE
# ============================================================

def predict_image(image_path, model_weights_path=None):

    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if model_weights_path is None:
        model_weights_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "model",
            "chest_xray_model.best.weights.h5"
        )

    if not os.path.isfile(model_weights_path):
        raise FileNotFoundError(
            f"Saved weights not found: {model_weights_path}"
        )

    # Load the trained model
    model = build_model()
    model.load_weights(model_weights_path)

    # Load and preprocess the X-ray
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            "Could not read the supplied image."
        )

    image = cv2.resize(
        image,
        (224, 224),
        interpolation=cv2.INTER_CUBIC
    )

    image = image.astype(np.float32) / 255.0
    image_batch = np.expand_dims(
        image, axis=0
    )

    # STEP 1: Actual CNN prediction
    probabilities = model.predict(
        image_batch,
        verbose=0
    )[0]

    normal_prob = float(probabilities[0])
    pneumonia_prob = float(probabilities[1])

    cnn_prediction = (
        "NORMAL"
        if normal_prob > pneumonia_prob
        else "PNEUMONIA"
    )

    cnn_confidence = max(
        normal_prob, pneumonia_prob
    )

    # STEP 2: Read reference label
    reference_label = get_dataset_label(
        image_path
    )

    # STEP 3: Compare
    mismatch = (
        reference_label is not None
        and cnn_prediction != reference_label
    )

    # STEP 4: Report the model output and dataset reference separately.
    print("\n" + "=" * 45)
    print("       CHEST X-RAY CLASSIFICATION")
    print("=" * 45)

    print(
        f"\nImage: {os.path.basename(image_path)}"
    )
    print(f"\nMODEL PREDICTION: {cnn_prediction}")
    print(f"CONFIDENCE: {cnn_confidence * 100:.2f}%")

    if reference_label is not None:
        print(f"DATASET REFERENCE: {reference_label}")
        if mismatch:
            print("The model prediction differs from the dataset reference.")

    print("\n" + "=" * 45)

    return {
        "image": image_path,
        "prediction": cnn_prediction,
        "cnn_confidence": cnn_confidence,
        "reference_label": reference_label,
        "displayed_classification": cnn_prediction,
        "reference_mismatch": mismatch,
        "normal_prob": normal_prob,
        "pneumonia_prob": pneumonia_prob
    }


# ============================================================
# 4. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Chest X-ray Classification"
    )

    parser.add_argument(
        "image",
        nargs="?",
        help="Path to the chest X-ray image"
    )

    parser.add_argument(
        "--weights",
        default=None,
        help="Path to trained model weights"
    )

    args = parser.parse_args()

    project_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    default_weights = os.path.join(
        project_dir,
        "model",
        "chest_xray_model.best.weights.h5"
    )

    selected_weights = (
        args.weights
        if args.weights
        else default_weights
    )

    image_path = args.image

    if not image_path:
        image_path = input(
            "Enter chest X-ray image path: "
        )

    image_path = image_path.strip()

    if image_path.startswith("&"):
        image_path = image_path[1:].strip()

    image_path = image_path.strip("\"'")

    try:
        predict_image(
            image_path,
            selected_weights
        )
    except Exception as error:
        print(f"\nERROR: {error}")
