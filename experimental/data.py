"""Patient-grouped development folds, fold-local scaling and causal RR features."""

from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import ABNORMAL_SYMBOLS, FS, NORMAL_SYMBOLS, SAME_PATIENT_GROUPS, SPLITS, WINDOW, check_split

from .preprocessing import transform_windows

SUBTYPES = sorted(NORMAL_SYMBOLS | ABNORMAL_SYMBOLS)
FOLD_SEED = 31415


def patient_groups():
    return {record: tuple(group) for group in SAME_PATIENT_GROUPS for record in group}


def load_development(data_dir):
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


def make_folds(rows, n_folds=3):
    """Minimize subtype imbalance and loss of attainable coverage across patient groups."""
    groups = patient_groups()
    locked = {groups.get(r, (r,)) for r in SPLITS["test"]}
    records = sorted(set(rows.record_id))
    group_ids = sorted({groups.get(r, (r,)) for r in records})
    if locked.intersection(group_ids) or set(chain.from_iterable(group_ids)) != set(records):
        raise ValueError("Development rows include locked or partial patient groups.")
    patient_counts = pd.crosstab(rows.record_id, rows.symbol).reindex(index=records, columns=SUBTYPES, fill_value=0)
    counts = np.stack([patient_counts.loc[list(g)].sum(axis=0) for g in group_ids])
    attainable = np.minimum(n_folds, (counts > 0).sum(axis=0))
    target = counts.sum(axis=0) / n_folds
    rng = np.random.default_rng(FOLD_SEED)
    best, best_score = None, float("inf")
    for _ in range(8192):
        parts = np.array_split(rng.permutation(len(group_ids)), n_folds)
        totals = np.stack([counts[part].sum(axis=0) for part in parts])
        if np.any(totals[:, SUBTYPES.index("N")] == 0) or np.any(
            totals.sum(1) - totals[:, SUBTYPES.index("N")] == 0
        ):
            continue
        missing = (attainable - (totals > 0).sum(axis=0)).sum()
        balance = np.square((totals - target) / np.maximum(target, 1)).mean()
        volume = np.square(totals.sum(1) / totals.sum() * n_folds - 1).mean()
        score = 2 * missing + balance + volume
        if score < best_score:
            best, best_score = parts, score
    if best is None:
        raise ValueError("No eligible patient-grouped split.")
    return sorted([sorted(chain.from_iterable(group_ids[i] for i in part)) for part in best])


def fold_summary(rows, folds):
    splits = []
    for val_records in folds:
        validation = rows.record_id.isin(val_records).to_numpy()
        train, val = rows[~validation], rows[validation]
        entry = {}
        for name, subset in (("train", train), ("val", val)):
            entry[name] = {
                "records": sorted(set(subset.record_id)),
                "counts": np.bincount(subset.label, minlength=2).tolist(),
                "subtypes": {s: int((subset.symbol == s).sum()) for s in SUBTYPES},
            }
        if set(train.beat_id) & set(val.beat_id):
            raise ValueError("Development beat overlap.")
        if set(train.record_id) & set(val.record_id):
            raise ValueError("Development record overlap.")
        splits.append(entry)
    return {"seed": FOLD_SEED, "locked_test_records": SPLITS["test"], "folds": splits}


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
        features[group.index] = rr_intervals(samples)[positions]
    return features


def apply_rhythm_scaling(rr, mean, std):
    missing = np.isnan(rr[:, :2])
    values = np.nan_to_num((rr - mean) / std, nan=0.0)
    return torch.from_numpy(np.column_stack([values, missing]).astype(np.float32))


def prepare_fold(rows, windows, val_records, rr=None, preprocessing="global"):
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
