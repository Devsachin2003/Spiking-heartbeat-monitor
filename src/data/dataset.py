"""Access the official MIT-BIH data and development beat windows."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .mitbih import ABNORMAL_SYMBOLS, FS, NORMAL_SYMBOLS, SPLITS, WINDOW, check_split
from .preprocessing import transform_windows

SUBTYPES = sorted(NORMAL_SYMBOLS | ABNORMAL_SYMBOLS)


def load_development(data_dir):
    """Validate the official manifest and load its train and validation windows."""
    check_split()
    path = Path(data_dir) / "processed/v1_full"
    manifest = pd.read_csv(path / "manifest.csv", dtype={"record_id": int})
    if manifest.beat_id.duplicated().any() or set(manifest.split) != set(SPLITS):
        raise ValueError("Invalid official manifest.")
    records = {name: set(manifest.loc[manifest.split == name, "record_id"]) for name in SPLITS}
    if records != {name: set(ids) for name, ids in SPLITS.items()}:
        raise ValueError("Official manifest record membership changed.")
    with np.load(path / "windows.npz", allow_pickle=False) as windows:
        pairs = [(manifest[manifest.split == split], windows[split]) for split in ("train", "val")]
    for rows, array in pairs:
        expected_id = rows.record_id.astype(str) + ":" + rows.sample_index.astype(str)
        labels = rows.symbol.map({s: int(s in ABNORMAL_SYMBOLS) for s in SUBTYPES})
        if (array.shape != (len(rows), WINDOW) or array.dtype != np.float32
                or not np.isfinite(array).all() or not np.array_equal(rows.beat_id, expected_id)
                or not np.array_equal(rows.label, labels)):
            raise ValueError("Inconsistent development windows and manifest.")
    return pd.concat([rows for rows, _ in pairs], ignore_index=True), np.concatenate([a for _, a in pairs])


def load_locked(data_dir, protocol):
    """Load the official held-out beats after explicit evaluation authorization."""
    from ..artifacts import digest

    path = Path(data_dir) / "processed/v1_full"
    if any(digest(path / name) != expected for name, expected in protocol["input_sha256"].items()):
        raise ValueError("Official data do not match the frozen protocol.")
    manifest = pd.read_csv(path / "manifest.csv")
    rows = manifest[manifest.split.eq("test")].reset_index(drop=True)
    if set(rows.record_id) != set(SPLITS["test"]) or rows.beat_id.duplicated().any():
        raise ValueError("Unexpected locked-test membership.")
    with np.load(path / "windows.npz", allow_pickle=False) as archive:
        windows = archive["test"]
    if windows.shape != (len(rows), WINDOW) or not np.isfinite(windows).all():
        raise ValueError("Locked windows do not match the manifest.")
    return rows, windows


def rr_intervals(samples, recent=5):
    """Return previous RR, mean of preceding RRs, and their ratio in beat order."""
    intervals = np.diff(samples) / FS
    if np.any(intervals <= 0):
        raise ValueError("QRS annotations must be strictly ordered.")
    features = np.full((len(samples), 3), np.nan)
    features[1:, 0] = intervals
    for i in range(2, len(samples)):
        features[i, 1] = intervals[max(0, i - 1 - recent):i - 1].mean()
        features[i, 2] = features[i, 0] / features[i, 1]
    return features


def load_rr(rows, data_dir):
    """Match retained beats to RR features built from the full QRS sequence."""
    import wfdb
    from wfdb.io.annotation import is_qrs

    features = np.full((len(rows), 3), np.nan)
    for record, group in rows.groupby("record_id"):
        annotation = wfdb.rdann(str(Path(data_dir) / "mitdb" / str(record)), "atr",
                                return_label_elements=["label_store"])
        qrs_codes = np.asarray(is_qrs, dtype=bool)
        valid = (annotation.label_store >= 0) & (annotation.label_store < len(qrs_codes))
        samples = annotation.sample[valid][qrs_codes[annotation.label_store[valid]]]
        positions = pd.Index(samples).get_indexer(group.sample_index)
        if (positions < 0).any():
            raise ValueError(f"Retained beat missing from QRS annotations in record {record}.")
        # QRS beats excluded from classification still contribute to rhythm history.
        features[group.index] = rr_intervals(samples)[positions]
    return features


def apply_rhythm_scaling(rr, mean, std):
    """Scale three RR features and append two indicators for missing history."""
    missing = np.isnan(rr[:, :2])
    values = np.nan_to_num((rr - mean) / std, nan=0.0)
    return torch.from_numpy(np.column_stack([values, missing]).astype(np.float32))


def prepare_fold(rows, windows, val_records, rr=None, preprocessing="global"):
    """Fit waveform and optional rhythm scaling on the validation complement."""
    val = rows.record_id.isin(val_records).to_numpy()
    standardized, norm = transform_windows(windows, ~val, preprocessing)
    x = torch.from_numpy(standardized).unsqueeze(1)
    rhythm = None
    if rr is not None:
        mean = np.nanmean(rr[~val], axis=0)
        std = np.maximum(np.nanstd(rr[~val], axis=0), 1e-8)
        missing = np.isnan(rr[:, :2])
        rhythm = apply_rhythm_scaling(rr, mean, std)
        norm["rr"] = {"features": ["previous_rr_seconds", "preceding_5_rr_mean_seconds", "ratio",
                                  "previous_missing", "preceding_mean_missing"],
                      "mean": mean.tolist(), "std": std.tolist(),
                      "missing_training": missing[~val].sum(0).tolist(),
                      "missing_val": missing[val].sum(0).tolist()}
    return x, torch.as_tensor(rows.label.to_numpy().copy(), dtype=torch.long), val, rhythm, norm
