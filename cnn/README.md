# CNN Chest X-Ray Pneumonia Classifier

This folder contains a custom TensorFlow/Keras CNN that predicts **NORMAL** or
**PNEUMONIA** from a chest X-ray image.

## Prediction

Install the dependencies and run from this folder:

```powershell
python -m pip install -r requirements.txt
python predict.py "path\to\xray.jpeg"
```

The trained weights are stored with Git LFS at
`model/chest_xray_model.best.weights.h5`. The prediction is always the CNN's
output; when an image path identifies a `NORMAL` or `PNEUMONIA` label, that
label is shown only as a reference for comparison.

## Training and evaluation

The dataset is not included. Arrange the downloaded dataset as:

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Set `CHEST_XRAY_DATASET` to the dataset directory, then run:

```powershell
$env:CHEST_XRAY_DATASET = "path\to\chest_xray"
python train_and_save.py
python evaluate.py
```

Training and evaluation outputs are written under this folder. The official
held-out test results for the committed weights are recorded in
[`RESULTS_SUMMARY.txt`](RESULTS_SUMMARY.txt).

## Model and results

- Input: 224 × 224 × 3 RGB image
- Output classes: NORMAL (0), PNEUMONIA (1)
- Architecture: custom convolutional network with batch normalization,
  dropout, and dense classification layers
- Official test set: 624 images
- Accuracy: 77.24%
- Pneumonia precision: 74.70%
- Pneumonia recall: 96.15%
- Normal specificity: 45.73%

The checkpoint favors predicting pneumonia and has low specificity for normal
images. Confidence is not a medical probability of disease. This model is for
education and research only, not independent diagnosis or treatment decisions.

## Dataset source

Chest X-Ray Images (Pneumonia), available from
[Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
Obtain the dataset from its source and follow its terms.
