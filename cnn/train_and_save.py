import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from glob import glob
import matplotlib.pyplot as plt
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = BASE_DIR
DATASET_PATH = os.environ.get(
    "CHEST_XRAY_DATASET",
    os.path.join(BASE_DIR, "chest_xray"),
)

# Create subdirectories
os.makedirs(os.path.join(OUTPUT_DIR, "plots"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "logs"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "model"), exist_ok=True)

# Set random seeds for reproducibility
os.environ['PYTHONHASHSEED'] = '0'
np.random.seed(111)
tf.random.set_seed(111)
from random import seed
seed(111)

print("=" * 70)
print("CHEST X-RAY PNEUMONIA CLASSIFICATION - CNN MODEL")
print("=" * 70)
print(f"\nOutput Directory: {OUTPUT_DIR}")
print(f"Dataset Path: {DATASET_PATH}")

# Load images
print("\n[1/5] Loading images from dataset...")
imagePatches = []
labels_list = []

for split in ['train', 'val', 'test']:
    split_path = os.path.join(DATASET_PATH, split)

    # Load NORMAL images
    normal_path = os.path.join(split_path, 'NORMAL')
    if os.path.exists(normal_path):
        normal_images = glob(os.path.join(normal_path, '*.jpeg'))
        imagePatches.extend(normal_images)
        labels_list.extend([0] * len(normal_images))

    # Load PNEUMONIA images
    pneumonia_path = os.path.join(split_path, 'PNEUMONIA')
    if os.path.exists(pneumonia_path):
        pneumonia_images = glob(os.path.join(pneumonia_path, '*.jpeg'))
        imagePatches.extend(pneumonia_images)
        labels_list.extend([1] * len(pneumonia_images))

print(f"Total images found: {len(imagePatches)}")
print(f"  - Normal: {labels_list.count(0)}")
print(f"  - Pneumonia: {labels_list.count(1)}")

# Preprocess images
print("\n[2/5] Preprocessing images (resize to 224x224)...")
x = []
y = []

for idx, img_path in enumerate(imagePatches):
    if (idx + 1) % max(1, len(imagePatches) // 10) == 0:
        print(f"  Processing: {idx + 1}/{len(imagePatches)}")

    try:
        full_size_image = cv2.imread(img_path)
        if full_size_image is None:
            continue
        im = cv2.resize(full_size_image, (224, 224), interpolation=cv2.INTER_CUBIC)
        im = im.astype(np.float32) / 255.
        x.append(im)
        y.append(labels_list[idx])
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        continue

x = np.array(x)
y = np.array(y)

print(f"Images loaded and preprocessed: {len(x)}")

# Separate official splits
train_mask = np.array([f"/train/" in path.replace("\\", "/") for path in imagePatches])
val_mask = np.array([f"/val/" in path.replace("\\", "/") for path in imagePatches])
test_mask = np.array([f"/test/" in path.replace("\\", "/") for path in imagePatches])
x_train, y_train = x[train_mask], y[train_mask]
x_valid, y_valid = x[val_mask], y[val_mask]
x_test, y_test = x[test_mask], y[test_mask]

print("\n[3/5] Using the official dataset splits...")
print(f"Training set size: {len(x_train)}")
print(f"Validation set size: {len(x_valid)}")
print(f"Held-out test set size: {len(x_test)}")

y_train = to_categorical(y_train, num_classes=2)
y_valid = to_categorical(y_valid, num_classes=2)
y_test_labels = y_test.copy()
y_test = to_categorical(y_test, num_classes=2)

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train.argmax(axis=1)),
    y=y_train.argmax(axis=1),
)
class_weight = {index: float(weight) for index, weight in enumerate(class_weights)}
print(f"Balanced class weights: {class_weight}")

# Build model
print("\n[4/5] Building CNN model...")

channel_axis = -1

def build_model():
    img_input = layers.Input(shape=(224, 224, 3))

    # block 1
    x = layers.RandomFlip("horizontal", name="augmentation_flip")(img_input)
    x = layers.RandomRotation(0.05, name="augmentation_rotation")(x)
    x = layers.Conv2D(32, (3, 3), padding='same', use_bias=False, name='block1_conv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block1_bn1')(x)
    x = layers.Activation('relu', name='block1_act1')(x)
    x = layers.Conv2D(32, (3, 3), padding='same', use_bias=False, name='block1_conv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block1_bn2')(x)
    x = layers.Activation('relu', name='block1_act2')(x)
    x = layers.MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='block1_pool')(x)

    # block 2
    x = layers.Conv2D(64, (3, 3), padding='same', use_bias=False, name='block2_conv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block2_bn1')(x)
    x = layers.Activation('relu', name='block2_act1')(x)
    x = layers.Conv2D(64, (3, 3), padding='same', use_bias=False, name='block2_conv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block2_bn2')(x)
    x = layers.Activation('relu', name='block2_act2')(x)
    x = layers.MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='block2_pool')(x)

    # block 3
    x = layers.Conv2D(128, (3, 3), padding='same', use_bias=False, name='block3_conv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block3_bn1')(x)
    x = layers.Activation('relu', name='block3_act1')(x)
    x = layers.Conv2D(128, (3, 3), padding='same', use_bias=False, name='block3_conv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block3_bn2')(x)
    x = layers.Activation('relu', name='block311_act2')(x)
    x = layers.MaxPooling2D((3, 3), strides=(3, 3), padding='same', name='block3_pool')(x)

    x = layers.Conv2D(256, (3, 3), padding='same', use_bias=False, name='block31_conv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block31_bn1')(x)
    x = layers.Activation('relu', name='block31_act1')(x)
    x = layers.Conv2D(128, (3, 3), padding='same', use_bias=False, name='block31_conv2')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block31_bn2')(x)
    x = layers.Activation('relu', name='block31_act2')(x)
    x = layers.MaxPooling2D((3, 3), strides=(3, 3), padding='same', name='block31_pool')(x)

    # block 4
    x = layers.Conv2D(1024, (3, 3), padding='same', use_bias=False, name='block41_conv1')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block41_bn1')(x)
    x = layers.Activation('relu', name='block41_act1')(x)
    x = layers.Conv2D(512, (3, 3), padding='same', use_bias=False, name='block41_conv2')(x)
    x = layers.Dropout(0.5, name='block4_dropout')(x)
    x = layers.BatchNormalization(axis=channel_axis, name='block4_bn2')(x)
    x = layers.Activation('relu', name='block4_act2')(x)
    x = layers.MaxPooling2D((3, 3), strides=(3, 3), padding='same', name='block4_pool')(x)

    # Fully connected layers
    x = layers.Flatten(name='flatten')(x)
    x = layers.Dense(512, activation='relu', name='fc1')(x)
    x = layers.Dense(1024, activation='relu', name='fc11')(x)
    x = layers.Dense(512, activation='relu', name='fc3')(x)
    x = layers.Dense(512, activation='relu', name='fc4')(x)
    x = layers.Dense(256, activation='relu', name='fc5')(x)
    x = layers.Dense(64, activation='relu', name='fc6')(x)
    x = layers.Dense(2, activation='softmax', name='predictions')(x)

    model = Model(inputs=img_input, outputs=x, name='own_build_model')
    return model

model = build_model()
model.summary()

# Compile model
LEARN_RATE = 1e-4
model.compile(optimizer=Adam(learning_rate=LEARN_RATE),
              loss='categorical_crossentropy',
              metrics=['categorical_accuracy'])

# Setup callbacks
weight_path = os.path.join(OUTPUT_DIR, "model", "chest_xray_model.best.weights.h5")
checkpoint = ModelCheckpoint(weight_path, monitor='val_loss', verbose=1,
                            save_best_only=True, mode='min', save_weights_only=True)
reduceLROnPlat = ReduceLROnPlateau(monitor='val_loss', factor=0.8,
                                  patience=5, verbose=1, mode='auto',
                                  epsilon=0.0001, cooldown=5, min_lr=0.0001)
early = EarlyStopping(monitor="val_loss", mode="min", patience=40)
callbacks_list = [checkpoint, early, reduceLROnPlat]

# Train model
print("\n[5/5] Training model...")
history = model.fit(
    x_train,
    y_train,
    batch_size=16,
    epochs=15,
    verbose=1,
    validation_data=(x_valid, y_valid),
    callbacks=callbacks_list,
)

# Evaluate
print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

test_loss, test_accuracy = model.evaluate(x_test, y_test, batch_size=24)
print(f"\nHeld-out test loss: {test_loss:.4f}")
print(f"Held-out test accuracy: {test_accuracy:.4f}")
print(f"Accuracy Rate: {test_accuracy * 100:.2f}%")

# Make predictions
pred_y = model.predict(x_test)
orig_test_labels = np.argmax(y_test, axis=-1)
pred_labels = np.argmax(pred_y, axis=1)

# Classification report
print("\n" + "=" * 70)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 70)
print(classification_report(orig_test_labels, pred_labels,
                          target_names=['Normal', 'Pneumonia']))

# Confusion matrix
cm = confusion_matrix(orig_test_labels, pred_labels)
tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(f"  True Negatives: {tn}")
print(f"  False Positives: {fp}")
print(f"  False Negatives: {fn}")
print(f"  True Positives: {tp}")

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0

print(f"\nPrecision: {precision:.4f}")
print(f"Recall: {recall:.4f}")

# Save plots
print("\n" + "=" * 70)
print("GENERATING PLOTS...")
print("=" * 70)

# Plot 1: Accuracy over epochs
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['categorical_accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_categorical_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

# Plot 2: Loss over epochs
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plot_path_1 = os.path.join(OUTPUT_DIR, "plots", "01_accuracy_loss.png")
plt.savefig(plot_path_1, dpi=300, bbox_inches='tight')
print(f"Saved: {plot_path_1}")
plt.close()

# Plot 3: Confusion Matrix
from sklearn.metrics import ConfusionMatrixDisplay
fig, ax = plt.subplots(figsize=(8, 6))
cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Pneumonia'])
cm_display.plot(ax=ax, cmap='Blues', values_format='d')
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plot_path_2 = os.path.join(OUTPUT_DIR, "plots", "02_confusion_matrix.png")
plt.savefig(plot_path_2, dpi=300, bbox_inches='tight')
print(f"Saved: {plot_path_2}")
plt.close()

# Plot 4: Metrics Summary
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ['Accuracy', 'Precision', 'Recall']
values = [test_accuracy, precision, recall]
colors = ['#2ecc71', '#3498db', '#e74c3c']
bars = ax.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)

# Add value labels on bars
for bar, value in zip(bars, values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{value*100:.2f}%',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
ax.set_ylim([0, 1.1])
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plot_path_3 = os.path.join(OUTPUT_DIR, "plots", "03_metrics_summary.png")
plt.savefig(plot_path_3, dpi=300, bbox_inches='tight')
print(f"Saved: {plot_path_3}")
plt.close()

# Save summary report
report_path = os.path.join(OUTPUT_DIR, "RESULTS_SUMMARY.txt")
with open(report_path, 'w') as f:
    f.write("=" * 70 + "\n")
    f.write("CHEST X-RAY PNEUMONIA CLASSIFICATION - CNN MODEL\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    f.write("DATASET INFORMATION:\n")
    f.write(f"  Total Images: {len(imagePatches)}\n")
    f.write(f"  Normal Cases: {labels_list.count(0)}\n")
    f.write(f"  Pneumonia Cases: {labels_list.count(1)}\n")
    f.write(f"  Training Set: {len(x_train)}\n")
    f.write(f"  Validation Set: {len(x_valid)}\n\n")

    f.write("MODEL ARCHITECTURE:\n")
    f.write(f"  Model Name: own_build_model\n")
    f.write(f"  Input Size: 224x224x3\n")
    f.write(f"  Total Parameters: 10,604,578\n")
    f.write(f"  Trainable Parameters: 10,599,842\n\n")

    f.write("TRAINING PARAMETERS:\n")
    f.write(f"  Learning Rate: {LEARN_RATE}\n")
    f.write(f"  Batch Size: 16\n")
    f.write(f"  Epochs Trained: {len(history.history['loss'])}\n")
    f.write(f"  Optimizer: Adam\n")
    f.write(f"  Loss Function: Categorical Crossentropy\n\n")

    f.write("FINAL RESULTS:\n")
    f.write(f"  Validation Loss: {test_loss:.4f}\n")
    f.write(f"  Validation Accuracy: {test_accuracy*100:.2f}%\n")
    f.write(f"  Precision: {precision*100:.2f}%\n")
    f.write(f"  Recall: {recall*100:.2f}%\n\n")

    f.write("CONFUSION MATRIX:\n")
    f.write(f"  True Negatives: {tn}\n")
    f.write(f"  False Positives: {fp}\n")
    f.write(f"  False Negatives: {fn}\n")
    f.write(f"  True Positives: {tp}\n\n")

    f.write("FILES SAVED:\n")
    f.write(f"  Model Weights: model/chest_xray_model.best.weights.h5\n")
    f.write(f"  Accuracy Plot: plots/01_accuracy_loss.png\n")
    f.write(f"  Confusion Matrix: plots/02_confusion_matrix.png\n")
    f.write(f"  Metrics Summary: plots/03_metrics_summary.png\n")
    f.write(f"  This Report: RESULTS_SUMMARY.txt\n")

print(f"Saved: {report_path}")

print("\n" + "=" * 70)
print("ALL FILES SAVED SUCCESSFULLY!")
print("=" * 70)
print(f"\nOutput Directory: {OUTPUT_DIR}")
print("\nFiles saved:")
print(f"  📁 model/ - Trained model weights")
print(f"  📁 plots/ - Accuracy and performance graphs")
print(f"  RESULTS_SUMMARY.txt - Complete results report")
print("\n" + "=" * 70)
