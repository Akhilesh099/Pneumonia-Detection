# Pneumonia Detection

This repository contains a chest X-ray pneumonia CNN and a separate EEG-digit
ESN demonstration. The ESN is a different task; it does not classify pneumonia
or ECG signals.

## Models

### Chest X-ray CNN

The CNN predicts **NORMAL** or **PNEUMONIA** from a chest X-ray. Its code,
trained weights, reports, and plots are in [`cnn/`](cnn/). See the
[`CNN README`](cnn/README.md) for details.

Quick prediction from the repository root:

```powershell
python -m pip install -r cnn\requirements.txt
python cnn\predict.py "path\to\xray.jpeg"
```

On the 624-image held-out test set, the saved checkpoint achieved 77.24%
accuracy, 96.15% pneumonia recall, and 45.73% normal specificity. See
[`cnn/RESULTS_SUMMARY.txt`](cnn/RESULTS_SUMMARY.txt) for the full results.

### EEG-digit ESN demonstration

The ESN in [`esn/eeg_digit/`](esn/eeg_digit/) classifies imagined-digit EEG
trials into labels `-1` and `0`-`9`. It is not a pneumonia-specific ESN. Its
run instructions are in the
[`EEG ESN README`](esn/eeg_digit/README.md).

```powershell
python -m pip install -r esn\eeg_digit\requirements.txt
python esn\eeg_digit\run_esn.py --txt-path "path\to\EP1.01.txt" --max-trials 20000
```

The EEG dataset is not included. A pneumonia-specific HQESN/ESN implementation
has not been added.

## Data and safety

Neither dataset is included. The chest X-ray dataset and its terms are
documented in [`cnn/README.md`](cnn/README.md). The EEG ESN is an educational
experiment, not a medical, identity, or authentication system.

The CNN is also for education/research only, not a medical device or a
substitute for clinical evaluation. Its low normal specificity means it can
produce substantial false positives; do not use it to diagnose or guide
treatment.
