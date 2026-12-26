# Pneumonia Detection

This repository brings together chest X-ray pneumonia classification models.

## Models

- **CNN:** The first model is available in [`cnn/`](cnn/). It includes training
  and prediction scripts, evaluation reports, plots, and trained weights.
- **HQESN / ESN:** Existing project notes are preserved in [`esn/README.md`](esn/README.md).
  The ESN implementation will be added separately.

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
