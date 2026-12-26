import os
import glob
import cv2

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

import predict


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

DATASET_DIR = os.environ.get(
    "CHEST_XRAY_DATASET",
    os.path.join(BASE_DIR, "chest_xray"),
)
WEIGHTS_PATH = os.path.join(BASE_DIR, "model", "chest_xray_model.best.weights.h5")


def load_test_data():
    files = []
    labels = []
    for folder, label in (("NORMAL", 0), ("PNEUMONIA", 1)):
        folder_files = sorted(glob.glob(os.path.join(DATASET_DIR, "test", folder, "*.jpeg")))
        files.extend(folder_files)
        labels.extend([label] * len(folder_files))

    images = []
    for image_path in files:
        image = cv2.imread(image_path)
        image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_CUBIC)
        images.append(image.astype(np.float32) / 255.0)
    return np.array(images), np.array(labels)

# Confusion matrix from the verified official test evaluation.
cm = np.array([[107, 127], [15, 375]])
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["Normal", "Pneumonia"])
ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
ax.set_title("Official Test Confusion Matrix", fontsize=15, weight="bold")
for row in range(2):
    for column in range(2):
        color = "white" if cm[row, column] > cm.max() / 2 else "black"
        ax.text(column, row, str(cm[row, column]), ha="center", va="center", fontsize=18, color=color)
fig.colorbar(im, ax=ax)
plt.tight_layout()
confusion_path = os.path.join(PLOTS_DIR, "presentation_confusion_matrix.png")
plt.savefig(confusion_path, dpi=300, bbox_inches="tight")
plt.close()

# Verified metric values.
metrics = ["Accuracy", "Precision\n(Pneumonia)", "Recall\n(Pneumonia)", "F1-score\n(Pneumonia)", "Specificity\n(Normal)"]
values = np.array([77.24, 74.70, 96.15, 84.08, 45.73])
fig, ax = plt.subplots(figsize=(11, 6))
bars = ax.bar(metrics, values, color=["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"])
ax.set_ylim(0, 105)
ax.set_ylabel("Percentage (%)")
ax.set_title("Official Test Metrics", fontsize=15, weight="bold")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.2f}%", ha="center", weight="bold")
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
metrics_path = os.path.join(PLOTS_DIR, "presentation_metrics.png")
plt.savefig(metrics_path, dpi=300, bbox_inches="tight")
plt.close()

# Test set class distribution.
classes = ["Normal", "Pneumonia"]
counts = [234, 390]
fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.bar(classes, counts, color=["#72B7B2", "#FF9D9A"])
ax.set_ylabel("Number of images")
ax.set_title("Official Test Dataset Distribution", fontsize=15, weight="bold")
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, count + 5, str(count), ha="center", weight="bold")
ax.set_ylim(0, 430)
plt.tight_layout()
distribution_path = os.path.join(PLOTS_DIR, "presentation_test_distribution.png")
plt.savefig(distribution_path, dpi=300, bbox_inches="tight")
plt.close()

# Correct and incorrect predictions.
fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.bar(
    ["Correct predictions", "Incorrect predictions"],
    [482, 142],
    color=["#59A14F", "#E15759"],
)
ax.set_ylabel("Number of images")
ax.set_title("Model Prediction Outcomes (624 Test Images)", fontsize=15, weight="bold")
for bar, count in zip(bars, [482, 142]):
    ax.text(bar.get_x() + bar.get_width() / 2, count + 5, str(count), ha="center", weight="bold")
ax.set_ylim(0, 520)
plt.tight_layout()
outcomes_path = os.path.join(PLOTS_DIR, "presentation_prediction_outcomes.png")
plt.savefig(outcomes_path, dpi=300, bbox_inches="tight")
plt.close()

# Actual ROC curve calculated from this checkpoint and the official test set.
test_images, test_labels = load_test_data()
roc_model = predict.build_model()
roc_model.load_weights(WEIGHTS_PATH)
pneumonia_probabilities = roc_model.predict(test_images, batch_size=24, verbose=0)[:, 1]
false_positive_rate, true_positive_rate, _ = roc_curve(test_labels, pneumonia_probabilities)
roc_auc = auc(false_positive_rate, true_positive_rate)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(false_positive_rate, true_positive_rate, color="#D62728", linewidth=2,
        label=f"Own CNN (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color="#7F7F7F", linestyle="--", linewidth=1)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("1 - Specificity / False Positive Rate")
ax.set_ylabel("Sensitivity / True Positive Rate")
ax.set_title("ROC Curve - Official Test Set", fontsize=15, weight="bold")
ax.grid(True, alpha=0.25)
ax.legend(loc="lower right")
plt.tight_layout()
roc_path = os.path.join(PLOTS_DIR, "presentation_roc_curve.png")
plt.savefig(roc_path, dpi=300, bbox_inches="tight")
plt.close()

# Per-class result chart based on the verified confusion matrix.
fig, ax = plt.subplots(figsize=(9, 6))
categories = ["Normal sensitivity\n(specificity)", "Pneumonia recall\n(sensitivity)", "Overall accuracy"]
per_class_values = [107 / 234 * 100, 375 / 390 * 100, 482 / 624 * 100]
colors = ["#72B7B2", "#F58518", "#4C78A8"]
bars = ax.bar(categories, per_class_values, color=colors)
ax.set_ylim(0, 105)
ax.set_ylabel("Percentage (%)")
ax.set_title("Class-Level Test Performance", fontsize=15, weight="bold")
for bar, value in zip(bars, per_class_values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.2f}%",
            ha="center", weight="bold")
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
class_path = os.path.join(PLOTS_DIR, "presentation_class_performance.png")
plt.savefig(class_path, dpi=300, bbox_inches="tight")
plt.close()

import matplotlib.patches as patches

# Conceptual CNN architecture graph without Dropout.
layers = [
    ("Input", "224 x 224 x 3"),
    ("Conv Block 1", "32 Conv -> BN -> ReLU -> Pool"),
    ("Conv Block 2", "64 Conv -> BN -> ReLU -> Pool"),
    ("Conv Block 3", "128 Conv -> BN -> ReLU -> Pool"),
    ("Conv Block 4", "256 Conv -> BN -> ReLU -> Pool"),
    ("Conv Block 5", "128 Conv -> BN -> ReLU -> Pool"),
    ("Conv Block 6", "1024 Conv -> 512 Conv -> BN -> ReLU -> Pool"),
    ("Flatten", "Feature vector"),
    ("Dense Layers", "512 -> 1024 -> 512 -> 512 -> 256 -> 64"),
    ("Output", "2 classes: Normal, Pneumonia"),
]

fig, ax = plt.subplots(figsize=(12, 8))
ax.set_xlim(0, 12)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("Custom CNN Architecture (No Dropout)", fontsize=18, weight="bold", pad=20)

box_width = 4.8
box_height = 0.64
y_positions = np.linspace(9.0, 1.0, len(layers))

for index, ((name, details), y) in enumerate(zip(layers, y_positions)):
    x = 3.6 if index % 2 == 0 else 3.9
    facecolor = "#DCE8F5" if index < 7 else "#E8F2DF"
    rect = patches.FancyBboxPatch(
        (x, y), box_width, box_height,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        linewidth=1.5, edgecolor="#355C7D", facecolor=facecolor
    )
    ax.add_patch(rect)
    ax.text(x + 0.18, y + 0.37, name, ha="left", va="center",
            fontsize=10, weight="bold", color="#203040")
    ax.text(x + box_width - 0.18, y + 0.37, details, ha="right", va="center",
            fontsize=9, color="#203040")
    if index < len(layers) - 1:
        ax.annotate(
            "", xy=(x + box_width / 2, y_positions[index + 1] + box_height),
            xytext=(x + box_width / 2, y - 0.02),
            arrowprops=dict(arrowstyle="-|>", color="#355C7D", lw=1.4)
        )

architecture_path = os.path.join(PLOTS_DIR, "presentation_architecture_no_dropout.png")
plt.tight_layout()
plt.savefig(architecture_path, dpi=300, bbox_inches="tight")
plt.close()

# Detailed CNN training pipeline.
training_steps = [
    ("1. Dataset",
     "Chest X-ray images\nNormal + Pneumonia"),
    ("2. Dataset Split",
     "Training / Validation / Test\nOfficial folder-based split"),
    ("3. Image Loading",
     "OpenCV cv2.imread()\nBGR image loading"),
    ("4. Preprocessing",
     "Resize 224 x 224\nCubic interpolation\nNormalize to [0, 1]"),
    ("5. Data Augmentation",
     "Random horizontal flip\nRandom rotation +/- 5%"),
    ("6. Custom CNN",
     "32 -> 64 -> 128 -> 256 -> 128\n1024 -> 512 filters\nConv + BN + ReLU + Pool"),
    ("7. Feature Classifier",
     "Flatten\nDense 512 -> 1024 -> 512\nDense 512 -> 256 -> 64"),
    ("8. Output Layer",
     "Dense 2 + Softmax\nNormal / Pneumonia probabilities"),
    ("9. Training",
     "Adam, learning rate 1e-4\nBatch size 16, categorical crossentropy"),
    ("10. Callbacks",
     "Best-weight checkpoint\nEarly stopping\nReduce learning rate on plateau"),
    ("11. Weight Saving",
     "chest_xray_model.best.weights.h5"),
    ("12. Evaluation",
     "Official 624-image test set\nAccuracy, precision, recall, F1, specificity\nConfusion matrix and classification report"),
]

fig, ax = plt.subplots(figsize=(15, 16))
ax.set_xlim(0, 15)
ax.set_ylim(0, 17)
ax.axis("off")
ax.set_title("Detailed Chest X-ray CNN Training Block Diagram",
             fontsize=20, weight="bold", pad=25)

left_x = 1.0
right_x = 8.1
box_width = 5.9
box_height = 1.05
positions = []

for index, (title, details) in enumerate(training_steps):
    column = index % 2
    row = index // 2
    x = left_x if column == 0 else right_x
    y = 15.0 - row * 2.35
    positions.append((x, y, column))

    if index < 5:
        facecolor = "#DDEBF7"
    elif index < 10:
        facecolor = "#E2F0D9"
    else:
        facecolor = "#FFF2CC"

    rect = patches.FancyBboxPatch(
        (x, y), box_width, box_height,
        boxstyle="round,pad=0.08,rounding_size=0.16",
        linewidth=2, edgecolor="#355C7D", facecolor=facecolor
    )
    ax.add_patch(rect)
    ax.text(x + 0.25, y + 0.74, title, ha="left", va="center",
            fontsize=11, weight="bold", color="#203040")
    ax.text(x + 0.25, y + 0.34, details, ha="left", va="center",
            fontsize=8.7, color="#203040", linespacing=1.35)

    if index + 1 < len(training_steps):
        next_index = index + 1
        next_column = next_index % 2
        next_row = next_index // 2
        next_x = left_x if next_column == 0 else right_x
        next_y = 15.0 - next_row * 2.35
        if column == 0:
            arrow_start = (x + box_width, y + box_height / 2)
            arrow_end = (next_x, next_y + box_height / 2)
        else:
            arrow_start = (x + box_width / 2, y)
            arrow_end = (x + box_width / 2, next_y + box_height)
        ax.annotate(
            "", xy=arrow_end, xytext=arrow_start,
            arrowprops=dict(arrowstyle="-|>", color="#355C7D", lw=2)
        )

ax.text(0.8, 0.38,
        "Input: 224 x 224 x 3 RGB/BGR channels  |  Classes: 0 = Normal, 1 = Pneumonia",
        ha="left", va="center", fontsize=10, color="#355C7D", weight="bold")

training_diagram_path = os.path.join(PLOTS_DIR, "presentation_detailed_training_block_diagram.png")
plt.tight_layout()
plt.savefig(training_diagram_path, dpi=300, bbox_inches="tight")
plt.close()

print(confusion_path)
print(metrics_path)
print(distribution_path)
print(outcomes_path)
print(roc_path)
print(class_path)
print(architecture_path)
print(training_diagram_path)
