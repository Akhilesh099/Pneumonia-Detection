# Imagined-digit EEG ESN

This is an Echo State Network (ESN) pipeline for classifying MindBigData EP
Emotiv EPOC EEG trials into digit labels `0`-`9` and the dataset's `-1`
non-digit/reject label. It is **not** a chest X-ray, pneumonia, or ECG model.

## Run

Install dependencies from the repository root:

```powershell
python -m pip install -r esn\eeg_digit\requirements.txt
```

The dataset is not included. Point the runner at a local MindBigData EP
`EP1.01.txt` file:

```powershell
python esn\eeg_digit\run_esn.py --txt-path "C:\path\to\EP1.01.txt" --max-trials 20000
```

For a smaller initial run, reduce the trial count and hyperparameter grid:

```powershell
python esn\eeg_digit\run_esn.py --txt-path "C:\path\to\EP1.01.txt" --max-trials 2000 --reservoir-grid 100 --spectral-radius-grid 0.95
```

The runner performs a train/validation/test split, searches reservoir size and
spectral radius on the validation split, evaluates the selected pipeline on
the held-out test split, and saves a pickle model as
`esn_digit_classifier.pkl` beside the script by default. The dataset and
generated model file are excluded from Git.

Imagined-digit EEG is a difficult, noisy classification task. The script does
not promise a target accuracy; use the measured held-out results and do not
interpret the `-1` label as identity or medical status.
