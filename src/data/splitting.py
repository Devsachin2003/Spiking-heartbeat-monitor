"""Verify the model-blind patient allocation frozen for development."""

import hashlib
from itertools import chain
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts import digest
from .dataset import SUBTYPES
from .mitbih import SAME_PATIENT_GROUPS, SPLITS

PROTOCOL_PATH = Path(__file__).resolve().parents[2] / "configs/experimental_development_v1.json"
DEVELOPMENT_WINDOWS_PATH = PROTOCOL_PATH.with_name("development_windows_sha256.json")
SPLIT_SEED = 271828
STARTS = 48
COMMON = ("A", "F", "L", "N", "R", "V")
MATCHED = {"epochs": 5, "batch_size": 1024, "lr": .0003, "seeds": [42, 43],
           "models": ["ann", "snn", "snn_bins"]}


def patient_groups():
    return {record: tuple(group) for group in SAME_PATIENT_GROUPS for record in group}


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
    return {"locked_test_records": SPLITS["test"], "folds": splits}


def check_folds(rows, folds):
    """Check exact development coverage and patient separation from the test set.

    Each validation fold and its training complement must also be patient-disjoint.
    """
    development = set(SPLITS["train"] + SPLITS["val"])
    locked = set(SPLITS["test"])
    groups = patient_groups()
    frozen_locked = {groups.get(r, (r,)) for r in locked}
    validation_ids = list(chain.from_iterable(folds))
    if len(folds) != 3 or len(validation_ids) != len(development) or set(validation_ids) != development:
        raise ValueError("Every development record must appear exactly once across three validation folds.")
    for fold in folds:
        train, val = development - set(fold), set(fold)
        train_patients = {groups.get(r, (r,)) for r in train}
        val_patients = {groups.get(r, (r,)) for r in val}
        if train_patients & val_patients or (train_patients | val_patients) & frozen_locked:
            raise ValueError("Patient overlap or locked-test membership in development.")
        if len(set(rows.loc[rows.record_id.isin(val), "label"])) != 2:
            raise ValueError("Validation must contain both labels.")
    return fold_summary(rows, folds)


def read_protocol(path, rows, windows, data_dir):
    protocol = json.loads(path.read_text(encoding="utf-8"))
    data = Path(data_dir) / "processed/v1_full"
    expected = protocol["input_sha256"]
    if (protocol["name"] != "patient-grouped-development-v1"
            or expected["manifest.csv"] != digest(data / "manifest.csv")):
        raise ValueError("Frozen development data do not match the protocol.")
    if expected["windows.npz"] != digest(data / "windows.npz"):
        # ZIP compression can vary with zlib. Verify only the development content.
        canonical = windows.astype("<f4", copy=False).tobytes(order="C")
        reference = json.loads(DEVELOPMENT_WINDOWS_PATH.read_text(encoding="utf-8"))
        if (reference["manifest_sha256"] != expected["manifest.csv"]
                or reference["windows_sha256"] != hashlib.sha256(canonical).hexdigest()):
            raise ValueError("Frozen development windows differ from the verified inputs.")
    partitions = check_folds(rows, protocol["validation_records"])
    if any(partitions[key] != protocol[key] for key in ("locked_test_records", "folds")):
        raise ValueError("Frozen partition metadata do not match the manifest.")
    return protocol


def stratify(patient_beat_counts):
    """Allocate whole patients by attainable coverage, then balanced composition."""
    counts = np.asarray(patient_beat_counts, dtype=np.int64)
    present = (counts > 0).astype(np.int64)
    normal = counts[:, SUBTYPES.index("N")]
    abnormal = counts.sum(1) - normal
    common_columns = [SUBTYPES.index(code) for code in COMMON]
    features = np.column_stack((normal, abnormal, counts[:, common_columns], present[:, common_columns]))
    target = features.sum(0) / 3
    scale = np.maximum(target, 1)
    # A subtype can reach at most one fold per distinct patient who has it.
    attainable = np.minimum(3, present.sum(0))

    def objective(features_by_fold, support_by_fold):
        covered = (support_by_fold > 0).sum(axis=-2)
        missing = (attainable - covered).sum(axis=-1)
        errors = ((features_by_fold - target) / scale) ** 2
        # Missing subtype coverage carries more weight than count imbalance.
        return 100 * missing + errors[..., :2].mean(axis=(-2, -1)) + (
            errors[..., 2:8].mean(axis=(-2, -1)) + .25 * errors[..., 8:].mean(axis=(-2, -1))
        )

    rng = np.random.default_rng(SPLIT_SEED)
    best = None
    best_score = float("inf")
    left_all, right_all = np.triu_indices(len(counts), k=1)
    cells = np.arange(3)
    for _ in range(STARTS):
        allocation = np.empty(len(counts), dtype=np.int64)
        for fold, indices in enumerate(np.array_split(rng.permutation(len(counts)), 3)):
            allocation[indices] = fold
        volume = np.stack([features[allocation == fold].sum(0) for fold in cells])
        support = np.stack([present[allocation == fold].sum(0) for fold in cells])
        score = objective(volume, support)
        # Swap whole patients across folds to preserve the patient counts per fold.
        while True:
            swap = allocation[left_all] != allocation[right_all]
            left, right = left_all[swap], right_all[swap]
            direction = (allocation[left, None] == cells).astype(int) - (
                allocation[right, None] == cells
            ).astype(int)
            volumes = volume + direction[:, :, None] * (features[right] - features[left])[:, None]
            supports = support + direction[:, :, None] * (present[right] - present[left])[:, None]
            scores = objective(volumes, supports)
            chosen = int(scores.argmin())
            if scores[chosen] >= score - 1e-12:
                break
            i, j = left[chosen], right[chosen]
            allocation[i], allocation[j] = allocation[j], allocation[i]
            volume, support, score = volumes[chosen], supports[chosen], scores[chosen]
        if score < best_score:
            best, best_score = allocation.copy(), float(score)
    return best, best_score


def build_protocol(rows, input_sha256):
    """Regenerate the frozen folds using annotation counts alone."""
    records = sorted(set(rows.record_id))
    groups = patient_groups()
    patients = sorted({groups.get(r, (r,)) for r in records})
    counts = pd.crosstab(rows.record_id, rows.symbol).reindex(
        index=records, columns=SUBTYPES, fill_value=0)
    matrix = np.stack([counts.loc[list(g)].sum(axis=0) for g in patients])
    assignment, objective = stratify(matrix)
    if assignment is None:
        raise ValueError("No feasible model-blind partition found.")
    folds = sorted([sorted(chain.from_iterable(g for i, g in enumerate(patients) if assignment[i] == fold))
                    for fold in range(3)])
    coverage = np.stack([counts.loc[fold].sum(axis=0) for fold in folds])
    attainable = np.minimum(3, (matrix > 0).sum(axis=0))
    if not np.array_equal((coverage > 0).sum(axis=0), attainable):
        raise ValueError("The allocation did not attain possible subtype coverage.")
    audited = check_folds(rows, folds)
    return {
        "name": "patient-grouped-development-v1",
        "input_sha256": input_sha256,
        "subtype_order": SUBTYPES,
        "allocator": {"seed": SPLIT_SEED, "restarts": STARTS, "objective": objective,
                      "common_labels": list(COMMON),
                      "attained_coverage_folds": dict(zip(SUBTYPES, attainable.tolist()))},
        "validation_records": folds,
        **audited,
        "training": {**MATCHED, "optimizer": "Adam", "weight_decay": 0, "float_dtype": "float32",
                     "class_weights": "training N / (2 * class count)",
                     "normalization": "global population moments from training windows only",
                     "checkpoint": "fixed final epoch; no validation scores during training",
                     "decision": "raw logit argmax"},
        "metrics": {"primary": "mean fold balanced accuracy per seed",
                    "secondary": ["normal recall", "abnormal recall", "ROC-AUC", "average precision",
                                  "abnormal F1", "pooled subtype recall", "per-record metrics"],
                    "paired_interval": "within-fold patient bootstrap conditional on fixed trained models"},
    }
