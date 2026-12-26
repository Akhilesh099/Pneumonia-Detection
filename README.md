# Pneumonia Detection

This repository contains a chest X-ray pneumonia classifier and a separate
EEG-digit ESN demonstration.

## Models

- **CNN:** The first model is available in [`cnn/`](cnn/). It includes training
  and prediction scripts, evaluation reports, plots, and trained weights.
- **EEG digit ESN demo:** A separate imagined-digit EEG classifier is in
  [`esn/eeg_digit/`](esn/eeg_digit/). It is not a pneumonia or ECG model.
- A pneumonia-specific HQESN/ESN implementation has not been added.

## CNN test results

On the project's 624-image held-out test set, the saved CNN checkpoint achieved
77.24% accuracy, 96.15% pneumonia recall, and 45.73% normal specificity. See
[`cnn/RESULTS_SUMMARY.txt`](cnn/RESULTS_SUMMARY.txt) for the full report.

## Important

This is an educational/research project, not a medical device or a substitute
for clinical evaluation. Its test results show substantial false positives;
do not use its output to diagnose or guide treatment.

The chest X-ray dataset is not included. Dataset licensing and access are
described in [`cnn/README.md`](cnn/README.md).
