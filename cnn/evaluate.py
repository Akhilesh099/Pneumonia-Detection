import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import predict


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.environ.get(
    "CHEST_XRAY_DATASET",
    os.path.join(BASE_DIR, "chest_xray"),
)
WEIGHTS_PATH = os.path.join(BASE_DIR, "model", "chest_xray_model.best.weights.h5")
TEST_DIR = os.path.join(DATASET_DIR, "test")
OUTPUT_DIR = os.path.join(BASE_DIR, "plots")


def preprocess(path):
    image = cv2.imread(path)
    if image is None:
        raise ValueError("Could not read image: " + path)
    image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_CUBIC)
    return image.astype(np.float32) / 255.0


model = predict.build_model()
model.load_weights(WEIGHTS_PATH)
print("Loaded weights:", WEIGHTS_PATH)

test_files = []
true_labels = []
for label_name, label_id in (("NORMAL", 0), ("PNEUMONIA", 1)):
    label_files = sorted(glob.glob(os.path.join(TEST_DIR, label_name, "*.jpeg")))
    test_files.extend(label_files)
    true_labels.extend([label_id] * len(label_files))

images = np.array([preprocess(path) for path in test_files])
probabilities = model.predict(images, batch_size=24, verbose=0)
predicted_labels = np.argmax(probabilities, axis=1)
true_labels = np.array(true_labels)

cm = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
accuracy = (tp + tn) / len(true_labels)
precision = precision_score(true_labels, predicted_labels, pos_label=1, zero_division=0)
recall = recall_score(true_labels, predicted_labels, pos_label=1, zero_division=0)
specificity = tn / (tn + fp)
f1 = f1_score(true_labels, predicted_labels, pos_label=1, zero_division=0)

print("\nOFFICIAL TEST RESULTS")
print("Total images:", len(true_labels))
print("Correct predictions:", int(np.sum(predicted_labels == true_labels)))
print("Incorrect predictions:", int(np.sum(predicted_labels != true_labels)))
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1-score: {f1 * 100:.2f}%")
print(f"Specificity: {specificity * 100:.2f}%")
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(cm)
print(classification_report(
    true_labels,
    predicted_labels,
    labels=[0, 1],
    target_names=["NORMAL", "PNEUMONIA"],
    digits=4,
))

os.makedirs(OUTPUT_DIR, exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NORMAL", "PNEUMONIA"],
).plot(ax=ax, cmap="Blues", values_format="d")
plt.title("Official Test Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_confusion_matrix.png"), dpi=300, bbox_inches="tight")
plt.close()

metrics = ["Accuracy", "Precision", "Recall", "F1-score", "Specificity"]
values = [accuracy, precision, recall, f1, specificity]
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(metrics, values, color=["#2ecc71", "#3498db", "#9b59b6", "#f39c12", "#1abc9c"])
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title("Official Test Performance")
ax.grid(axis="y", alpha=0.3)
for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value * 100:.2f}%",
        ha="center",
        va="bottom",
    )
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_metrics_summary.png"), dpi=300, bbox_inches="tight")
plt.close()

print("Saved confusion matrix and metrics plots.")
