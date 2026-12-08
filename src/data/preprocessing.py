"""Deterministic ECG filtering and training-fold normalization."""

import numpy as np

from .mitbih import FS, PRE_SAMPLES


def causal_bandpass(windows, upper_hz=40.):
    """Filter [beat, sample] windows independently with a forward pass.

    Scale the steady-state initial conditions by the first sample to limit
    startup transients.
    """
    from scipy.signal import butter, sosfilt, sosfilt_zi

    sos = butter(2, (.5, upper_hz), btype="bandpass", fs=FS, output="sos")
    initial = sosfilt_zi(sos)[:, None, :] * windows[None, :, :1]
    filtered, _ = sosfilt(sos, windows, axis=1, zi=initial)
    return filtered.astype(np.float32)


def preprocess_windows(windows, preprocessing):
    if preprocessing in ("bandpass", "bandpass30"):
        windows = causal_bandpass(windows, upper_hz=30. if preprocessing == "bandpass30" else 40.)
    if preprocessing == "baseline":
        baseline = np.median(windows[:, :PRE_SAMPLES], axis=1, keepdims=True)
        windows = windows - baseline
    return windows


def apply_normalization(windows, norm):
    windows = preprocess_windows(windows, norm.get("preprocessing", "global"))
    return ((windows - norm["ecg_mean_mv"]) / norm["ecg_std_mv"]).astype(np.float32)


def transform_windows(windows, train_mask, preprocessing):
    """Fit one center and scale across samples from training windows only."""
    windows = preprocess_windows(windows, preprocessing)
    train = windows[train_mask].astype(np.float64)
    if preprocessing == "robust":
        lower, center, upper = np.percentile(train, [25, 50, 75])
        # A Gaussian distribution has an IQR of about 1.349 standard deviations.
        scale = (upper - lower) / 1.3489795003921634
        method = "median and Gaussian-equivalent interquartile scale"
    else:
        center, scale = train.mean(), train.std()
        method = "population mean and standard deviation"
    center, scale = float(center), float(max(scale, 1e-8))
    return ((windows - center) / scale).astype(np.float32), {
        "fit_split": "fold train", "preprocessing": preprocessing, "method": method,
        "ecg_mean_mv": center, "ecg_std_mv": scale, "ddof": 0,
    }
