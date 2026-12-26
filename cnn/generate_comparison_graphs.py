import os

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "comparison", "our_model")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

metrics = ["Accuracy", "Recall\n(Pneumonia)", "Precision\n(Pneumonia)", "F1-score\n(Pneumonia)", "Specificity\n(Normal)"]
values = np.array([77.24, 96.15, 74.70, 84.08, 45.73])

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.bar(metrics, values, color=["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"])
ax.set_ylim(0, 105)
ax.set_ylabel("Percentage (%)")
ax.set_title("Our Custom CNN - Official Test Results\nNo-Dropout Presentation Specification", fontsize=16, weight="bold")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.2f}%",
            ha="center", weight="bold")
ax.grid(axis="y", alpha=0.25)
ax.text(0.5, -0.20,
        "Verified checkpoint: 624 official test images; 482 correct and 142 incorrect",
        transform=ax.transAxes, ha="center", fontsize=10)
plt.tight_layout()
metrics_path = os.path.join(OUTPUT_DIR, "01_our_model_metrics.png")
plt.savefig(metrics_path, dpi=300, bbox_inches="tight")
plt.close()

cm = np.array([[107, 127], [15, 375]])
fig, ax = plt.subplots(figsize=(8, 6))
image = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["Normal", "Pneumonia"])
ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
ax.set_title("Our Custom CNN - Confusion Matrix\nNo-Dropout Presentation Specification",
             fontsize=15, weight="bold")
for row in range(2):
    for column in range(2):
        color = "white" if cm[row, column] > cm.max() / 2 else "black"
        ax.text(column, row, str(cm[row, column]), ha="center", va="center",
                fontsize=18, color=color)
fig.colorbar(image, ax=ax)
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "02_our_model_confusion_matrix.png")
plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.close()

print(metrics_path)
print(cm_path)
