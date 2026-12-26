"""
EEG/EEG-style Brain-Signal Digit Classifier — single-file edition
==================================================================

Classifies EEG trials into 11 classes: digits 0-9 and -1 ("unauthorized" /
non-digit / rejected trial).

Architecture (as requested):

    Raw EEG (MindBigData EP v1.0)
            |
            v
    Pre-processing: Butterworth band-pass filter (0.5-40 Hz) + optional
                     50 Hz notch + per-trial z-score normalization
            |
            v
    Feature extraction
      - Temporal: mean, std, skew, kurtosis, Hjorth mobility/complexity,
                  relative band power (delta/theta/alpha/beta/gamma) per channel
      - Spatial:  cross-channel correlation matrix, hemispheric (L/R)
                  band-power asymmetry
            |
            v
    Echo State Network (reservoir computing, lightweight -- only the
    readout is trained)
      - reservoir_size: 100-500 (tunable, default 300)
      - spectral_radius: ~0.95 (edge-of-chaos, echo-state property)
      - leaky-integrator update, sparse random reservoir
      - pooled encoding: mean + std + final reservoir state
            |
            v
    Concatenate [ESN encoding] + [engineered features] -> StandardScaler
    -> RidgeClassifier
            |
            v
    Predicted class in {-1, 0, 1, ..., 9}

--------------------------------------------------------------------------
IMPORTANT — read before trusting any accuracy number
--------------------------------------------------------------------------
Classifying imagined/perceived digits (0-9) from raw consumer-grade EEG
(Emotiv EPOC, 14 channels, no source localization) is one of the hardest
tasks in the BCI literature. Published results on MindBigData-style
datasets for 10+ class problems are generally well below 90% with
lightweight models (often 20-60%), because digit-imagination EEG has very
low class-specific signal-to-noise ratio. This code gives you every lever
to push accuracy as high as the real data allows (hyperparameter search,
combined spatial+temporal features, easy-to-swap readout), but it does not
hard-code or fake a 90%+ accuracy claim — that number can only come from
actually running this against the real dataset. This script does not download
or include it; provide the MindBigData file with `--txt-path`.

About the "-1 / unauthorized" class: MindBigData EP v1.0's own `code` field
is either a digit 0-9, or -1 when the subject was not shown/thinking of a
digit. This code reuses that native -1 label directly as the
"unauthorized/reject" class. The dataset is a SINGLE subject, so -1 means
"non-digit trial," not "a different person's brainwaves." If you want true
impostor/authentication detection (rejecting a different person's EEG),
add a second subject's recordings and use that as the -1 class instead —
no architecture changes needed, just different training data.

Usage
-----
    python -m pip install -r requirements.txt
    python run_esn.py --txt-path /path/to/EP1.01.txt --max-trials 20000
"""

from __future__ import annotations

import argparse
import copy
import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch
from scipy.stats import kurtosis, skew
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ==========================================================================
# 1. CONFIG
# ==========================================================================

@dataclass
class Config:
    # ---------------- Dataset ----------------
    raw_txt_name: str = "EP1.01.txt"
    device: str = "EP"                        # Emotiv EPOC
    sampling_rate: int = 128                  # Hz, EPOC device rate
    channels: List[str] = field(default_factory=lambda: [
        "AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2",
        "P8", "T8", "FC6", "F4", "F8", "AF4",
    ])
    # left/right symmetric pairs used for spatial (hemispheric asymmetry) features
    hemisphere_pairs: List[tuple] = field(default_factory=lambda: [
        ("AF3", "AF4"), ("F7", "F8"), ("F3", "F4"),
        ("FC5", "FC6"), ("T7", "T8"), ("P7", "P8"),
    ])
    epoch_length: int = 256                   # samples per channel kept per trial (~2s @128Hz)
    labels: List[int] = field(default_factory=lambda: [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

    # ---------------- Preprocessing ----------------
    bpf_low_hz: float = 0.5                   # true 0 Hz is not filterable (DC); 0.5 avoids drift
    bpf_high_hz: float = 40.0
    bpf_order: int = 4
    notch_hz: float = 50.0                    # mains notch, set None to disable
    notch_q: float = 30.0

    # ---------------- Feature extraction ----------------
    bands: dict = field(default_factory=lambda: {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 40),
    })

    # ---------------- ESN (reservoir computing) ----------------
    reservoir_size: int = 300                 # tunable 100-500
    spectral_radius: float = 0.95
    sparsity: float = 0.10                    # fraction of non-zero reservoir connections
    leak_rate: float = 0.30                   # leaky-integrator rate (0<alpha<=1)
    input_scaling: float = 1.0
    washout: int = 10                         # initial reservoir steps discarded
    random_state: int = 42

    # ---------------- Readout / classifier ----------------
    ridge_alpha: float = 1.0
    use_engineered_features: bool = True      # concat spatial+temporal features to ESN state
    test_size: float = 0.2
    val_size: float = 0.1                     # taken from train for hyperparameter search
    target_accuracy: float = 0.90             # informational target, see module docstring


# ==========================================================================
# 2. PREPROCESSING — band-pass + notch filter, normalization
# ==========================================================================

def _bandpass_sos_coeffs(cfg: Config):
    nyq = 0.5 * cfg.sampling_rate
    low = max(cfg.bpf_low_hz, 0.01) / nyq
    high = min(cfg.bpf_high_hz, nyq - 0.5) / nyq
    b, a = butter(cfg.bpf_order, [low, high], btype="band")
    return b, a


def bandpass_filter(x: np.ndarray, cfg: Config) -> np.ndarray:
    """Apply zero-phase Butterworth band-pass filter along the last axis."""
    b, a = _bandpass_sos_coeffs(cfg)
    return filtfilt(b, a, x, axis=-1)


def notch_filter(x: np.ndarray, cfg: Config) -> np.ndarray:
    if cfg.notch_hz is None:
        return x
    b, a = iirnotch(cfg.notch_hz, cfg.notch_q, cfg.sampling_rate)
    return filtfilt(b, a, x, axis=-1)


def zscore_normalize(x: np.ndarray) -> np.ndarray:
    """Per-channel, per-trial z-score normalization (last axis = time)."""
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    sd[sd < 1e-8] = 1e-8
    return (x - mu) / sd


def preprocess(X: np.ndarray, cfg: Config) -> np.ndarray:
    """Full preprocessing pipeline. X: (n_trials, n_channels, n_samples)."""
    X = bandpass_filter(X, cfg)
    X = notch_filter(X, cfg)
    X = zscore_normalize(X)
    return X


# ==========================================================================
# 3. FEATURE EXTRACTION — temporal + spatial
# ==========================================================================

def _hjorth_params(x: np.ndarray):
    """Hjorth mobility & complexity for a 1D signal."""
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_x = np.var(x) + 1e-12
    var_dx = np.var(dx) + 1e-12
    var_ddx = np.var(ddx) + 1e-12
    mobility = np.sqrt(var_dx / var_x)
    complexity = np.sqrt(var_ddx / var_dx) / (mobility + 1e-12)
    return mobility, complexity


def _band_powers(x: np.ndarray, fs: int, bands: dict) -> List[float]:
    freqs, psd = welch(x, fs=fs, nperseg=min(len(x), 128))
    trapz = getattr(np, "trapezoid", None) or np.trapz
    total_power = trapz(psd, freqs) + 1e-12
    powers = []
    for _, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs <= hi)
        band_power = trapz(psd[mask], freqs[mask]) if mask.any() else 0.0
        powers.append(band_power / total_power)  # relative band power
    return powers


def temporal_features_single_trial(trial: np.ndarray, cfg: Config) -> np.ndarray:
    """trial: shape (n_channels, n_samples) -> 1D feature vector."""
    feats = []
    for ch_idx in range(trial.shape[0]):
        x = trial[ch_idx]
        feats.append(np.mean(x))
        feats.append(np.std(x))
        feats.append(skew(x))
        feats.append(kurtosis(x))
        mob, comp = _hjorth_params(x)
        feats.append(mob)
        feats.append(comp)
        feats.extend(_band_powers(x, cfg.sampling_rate, cfg.bands))
    return np.array(feats, dtype=np.float64)


def spatial_features_single_trial(trial: np.ndarray, cfg: Config) -> np.ndarray:
    """Cross-channel correlation (upper triangle) + hemispheric asymmetry.

    trial: shape (n_channels, n_samples)
    """
    n_channels = trial.shape[0]
    corr = np.corrcoef(trial)
    corr = np.nan_to_num(corr, nan=0.0)
    iu = np.triu_indices(n_channels, k=1)
    corr_feats = corr[iu]

    ch_index = {ch: i for i, ch in enumerate(cfg.channels)}
    band_power_per_channel = []
    for ch_idx in range(n_channels):
        band_power_per_channel.append(
            np.sum(_band_powers(trial[ch_idx], cfg.sampling_rate, cfg.bands))
        )
    asym_feats = []
    for left, right in cfg.hemisphere_pairs:
        li, ri = ch_index[left], ch_index[right]
        p_l = band_power_per_channel[li]
        p_r = band_power_per_channel[ri]
        asym = (p_l - p_r) / (p_l + p_r + 1e-12)
        asym_feats.append(asym)

    return np.concatenate([corr_feats, np.array(asym_feats, dtype=np.float64)])


def extract_features(X: np.ndarray, cfg: Config) -> np.ndarray:
    """Extract spatial+temporal features for a batch of trials.

    X: shape (n_trials, n_channels, n_samples) -> (n_trials, n_features)
    """
    out = []
    for i in range(X.shape[0]):
        t_feats = temporal_features_single_trial(X[i], cfg)
        s_feats = spatial_features_single_trial(X[i], cfg)
        out.append(np.concatenate([t_feats, s_feats]))
    return np.stack(out, axis=0)


# ==========================================================================
# 4. ECHO STATE NETWORK (lightweight reservoir computing)
# ==========================================================================

class EchoStateNetwork:
    """Only the input and reservoir weights are randomly generated and fixed
    (never trained) — that's what makes ESNs cheap ("lightweight") compared
    to backprop-trained RNNs. The only trained part is the linear readout,
    done separately in ESNDigitClassifier below.

    Reservoir size: 100-500 (cfg.reservoir_size)
    Spectral radius: ~0.95 (cfg.spectral_radius) — keeps the reservoir near
    the edge of chaos for maximal memory/richness while remaining stable
    (echo state property).
    """

    def __init__(self, n_inputs: int, cfg: Config):
        self.cfg = cfg
        self.n_inputs = n_inputs
        self.n_reservoir = cfg.reservoir_size
        rng = np.random.default_rng(cfg.random_state)

        self.W_in = (rng.uniform(-1, 1, size=(self.n_reservoir, n_inputs))
                     * cfg.input_scaling)

        W = rng.uniform(-1, 1, size=(self.n_reservoir, self.n_reservoir))
        mask = rng.uniform(0, 1, size=W.shape) < cfg.sparsity
        W = W * mask

        eigvals = np.linalg.eigvals(W)
        current_radius = np.max(np.abs(eigvals))
        if current_radius > 1e-8:
            W = W * (cfg.spectral_radius / current_radius)
        self.W = W

        self.bias = rng.uniform(-0.1, 0.1, size=(self.n_reservoir,))

    def run(self, u: np.ndarray) -> np.ndarray:
        """Drive the reservoir with an input sequence.

        u: (n_timesteps, n_inputs) -> states: (n_timesteps, n_reservoir)
        """
        n_steps = u.shape[0]
        alpha = self.cfg.leak_rate
        states = np.zeros((n_steps, self.n_reservoir))
        x = np.zeros(self.n_reservoir)

        for t in range(n_steps):
            pre_activation = self.W_in @ u[t] + self.W @ x + self.bias
            x = (1 - alpha) * x + alpha * np.tanh(pre_activation)
            states[t] = x

        return states

    def encode_trial(self, trial: np.ndarray) -> np.ndarray:
        """Encode one multichannel trial (n_channels, n_samples) into a fixed
        vector: mean + std + final reservoir state (simple temporal pooling).
        """
        u = trial.T  # (n_samples, n_channels)
        states = self.run(u)
        states = states[self.cfg.washout:]
        if states.shape[0] == 0:
            states = self.run(u)  # fallback if trial shorter than washout

        mean_state = states.mean(axis=0)
        std_state = states.std(axis=0)
        final_state = states[-1]
        return np.concatenate([mean_state, std_state, final_state])

    def encode_batch(self, X: np.ndarray) -> np.ndarray:
        """X: (n_trials, n_channels, n_samples) -> (n_trials, 3*n_reservoir)"""
        return np.stack([self.encode_trial(X[i]) for i in range(X.shape[0])], axis=0)


# ==========================================================================
# 5. DATA LOADER — MindBigData EP v1.0 parser
# ==========================================================================

@dataclass
class Trial:
    event_id: int
    label: int                      # -1 or 0-9
    channel_data: Dict[str, np.ndarray]   # channel name -> 1D array


def resolve_dataset_path(txt_path: Optional[str], cfg: Config) -> str:
    """Resolve an explicit dataset path or the local default data file."""
    if txt_path is None:
        txt_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data",
            cfg.raw_txt_name,
        )

    resolved_path = os.path.abspath(txt_path)
    if not os.path.isfile(resolved_path):
        raise FileNotFoundError(
            f"MindBigData file not found: {resolved_path}. "
            "Pass its location with --txt-path; the dataset is not included."
        )
    return resolved_path


def _parse_line(line: str):
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 7:
        return None
    _id, event, device, channel, code, size, data = parts[:7]
    try:
        event = int(event)
        code = int(code)
        size = int(size)
        values = np.fromstring(data, sep=",", dtype=np.float32)
    except ValueError:
        return None
    return event, device, channel, code, size, values


def iter_trials(txt_path: str, cfg: Config, max_trials: Optional[int] = None) -> Iterator[Trial]:
    """Stream trials out of the raw file, grouping lines by event id.

    The file is sorted by event in the official dump, so a trial can be
    flushed as soon as a new event id is seen, keeping memory bounded.
    """
    current_event = None
    current_label = None
    buffer: Dict[str, np.ndarray] = {}
    n_yielded = 0

    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parsed = _parse_line(line)
            if parsed is None:
                continue
            event, device, channel, code, size, values = parsed

            if device != cfg.device:
                continue
            if channel not in cfg.channels:
                continue
            if code not in cfg.labels:
                continue

            if current_event is None:
                current_event = event
                current_label = code

            if event != current_event:
                if buffer:
                    yield Trial(current_event, current_label, buffer)
                    n_yielded += 1
                    if max_trials is not None and n_yielded >= max_trials:
                        return
                buffer = {}
                current_event = event
                current_label = code

            buffer[channel] = values

        if buffer:
            yield Trial(current_event, current_label, buffer)


def trial_to_matrix(trial: Trial, cfg: Config) -> Optional[np.ndarray]:
    """Convert a Trial's per-channel dict into a fixed-size (channels, epoch_length)
    matrix. Trials with too few samples on any required channel, or missing
    channels, are dropped (returns None).
    """
    rows = []
    for ch in cfg.channels:
        arr = trial.channel_data.get(ch)
        if arr is None or len(arr) < cfg.epoch_length:
            return None
        rows.append(arr[: cfg.epoch_length])
    return np.stack(rows, axis=0)


def load_dataset(txt_path: str, cfg: Config, max_trials: Optional[int] = None):
    """Load up to `max_trials` trials into arrays.

    Returns X: (n_trials, n_channels, epoch_length), y: (n_trials,)
    """
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for trial in iter_trials(txt_path, cfg, max_trials=None):
        mat = trial_to_matrix(trial, cfg)
        if mat is None:
            continue
        X_list.append(mat)
        y_list.append(trial.label)
        if max_trials is not None and len(X_list) >= max_trials:
            break

    if not X_list:
        raise RuntimeError(
            "No valid trials parsed. Check that the dataset path/format matches "
            "Config (device name, channel names, epoch_length)."
        )

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    return X, y


# ==========================================================================
# 6. PIPELINE — ties preprocessing + features + ESN + readout together
# ==========================================================================

class ESNDigitClassifier:
    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or Config()
        self.esn: Optional[EchoStateNetwork] = None
        self.scaler = StandardScaler()
        self.clf = RidgeClassifier(alpha=self.cfg.ridge_alpha)
        self._n_channels: Optional[int] = None

    def _build_representation(self, X_raw: np.ndarray, fit_esn: bool) -> np.ndarray:
        """X_raw: (n_trials, n_channels, n_samples) already band-pass filtered."""
        if fit_esn or self.esn is None:
            self._n_channels = X_raw.shape[1]
            self.esn = EchoStateNetwork(n_inputs=self._n_channels, cfg=self.cfg)

        esn_repr = self.esn.encode_batch(X_raw)

        if self.cfg.use_engineered_features:
            eng_feats = extract_features(X_raw, self.cfg)
            return np.concatenate([esn_repr, eng_feats], axis=1)
        return esn_repr

    def fit(self, X_time: np.ndarray, y: np.ndarray) -> "ESNDigitClassifier":
        """X_time: raw (n_trials, n_channels, n_samples) EEG epochs, NOT yet filtered."""
        X_filt = preprocess(X_time, self.cfg)
        repr_ = self._build_representation(X_filt, fit_esn=True)
        repr_scaled = self.scaler.fit_transform(repr_)
        self.clf.fit(repr_scaled, y)
        return self

    def predict(self, X_time: np.ndarray) -> np.ndarray:
        X_filt = preprocess(X_time, self.cfg)
        repr_ = self._build_representation(X_filt, fit_esn=False)
        repr_scaled = self.scaler.transform(repr_)
        return self.clf.predict(repr_scaled)

    def evaluate(self, X_time: np.ndarray, y_true: np.ndarray) -> dict:
        y_pred = self.predict(X_time)
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, zero_division=0)
        cm = confusion_matrix(y_true, y_pred)
        return {"accuracy": acc, "report": report, "confusion_matrix": cm}

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "ESNDigitClassifier":
        with open(path, "rb") as f:
            return pickle.load(f)


# ==========================================================================
# 7. TRAIN / EVALUATE — CLI entry point
# ==========================================================================

def get_args():
    p = argparse.ArgumentParser(description="EEG digit (0-9, -1) ESN classifier")
    p.add_argument("--txt-path", type=str, default=None,
                    help="Path to the MindBigData EP .txt file (not included)")
    p.add_argument("--max-trials", type=int, default=20000,
                    help="Cap on number of trials loaded (raw file is huge)")
    p.add_argument("--reservoir-grid", type=int, nargs="+",
                    default=[100, 200, 300, 500])
    p.add_argument("--spectral-radius-grid", type=float, nargs="+",
                    default=[0.90, 0.95, 0.99])
    p.add_argument("--model-out", type=str, default=None,
                    help="Where to save the trained classifier (default: beside this script)")
    return p.parse_args()


def hyperparameter_search(X_train, y_train, X_val, y_val, base_cfg: Config,
                           reservoir_grid, spectral_radius_grid):
    best_acc = -1.0
    best_cfg = None
    for r_size in reservoir_grid:
        for sr in spectral_radius_grid:
            cfg = copy.deepcopy(base_cfg)
            cfg.reservoir_size = r_size
            cfg.spectral_radius = sr
            model = ESNDigitClassifier(cfg)
            model.fit(X_train, y_train)
            acc = model.evaluate(X_val, y_val)["accuracy"]
            print(f"  reservoir_size={r_size:>4d}  spectral_radius={sr:.2f}"
                  f"  val_acc={acc:.4f}")
            if acc > best_acc:
                best_acc = acc
                best_cfg = cfg
    return best_cfg, best_acc


def main():
    args = get_args()
    cfg = Config()

    txt_path = resolve_dataset_path(args.txt_path, cfg)

    print(f"Loading up to {args.max_trials} trials from {txt_path} ...")
    t0 = time.time()
    X, y = load_dataset(txt_path, cfg, max_trials=args.max_trials)
    print(f"Loaded {X.shape[0]} trials, shape={X.shape}, in {time.time()-t0:.1f}s")
    print("Label distribution:", {int(l): int((y == l).sum()) for l in np.unique(y)})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=cfg.val_size, random_state=cfg.random_state,
        stratify=y_train,
    )
    print(f"Train/Val/Test sizes: {len(y_train)}/{len(y_val)}/{len(y_test)}")

    print("Running hyperparameter search (reservoir_size x spectral_radius) ...")
    best_cfg, best_val_acc = hyperparameter_search(
        X_train, y_train, X_val, y_val, cfg,
        args.reservoir_grid, args.spectral_radius_grid,
    )
    print(f"Best val accuracy: {best_val_acc:.4f} with reservoir_size="
          f"{best_cfg.reservoir_size}, spectral_radius={best_cfg.spectral_radius}")

    print("Refitting best model on train+val, evaluating on held-out test set ...")
    X_trainval = np.concatenate([X_train, X_val], axis=0)
    y_trainval = np.concatenate([y_train, y_val], axis=0)

    final_model = ESNDigitClassifier(best_cfg)
    final_model.fit(X_trainval, y_trainval)
    results = final_model.evaluate(X_test, y_test)

    print(f"\nTEST ACCURACY: {results['accuracy']:.4f}")
    print(results["report"])
    print("Confusion matrix (rows=true, cols=pred):")
    print(results["confusion_matrix"])

    if results["accuracy"] < cfg.target_accuracy:
        print(
            f"\n[NOTE] Test accuracy {results['accuracy']:.2%} is below the "
            f"{cfg.target_accuracy:.0%} target. Raw single-subject imagined-digit "
            "EEG is a genuinely hard signal (see module docstring at the top of "
            "this file, 'Realistic expectations'). Consider: more trials "
            "(--max-trials), per-subject calibration, additional engineered "
            "features, or a nonlinear readout."
        )

    model_out = args.model_out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "esn_digit_classifier.pkl",
    )
    final_model.save(model_out)
    print(f"\nSaved trained pipeline to {model_out}")


if __name__ == "__main__":
    main()
