"""Verify the submitted fits, frozen data and consolidated development evidence."""

import numpy as np
import pandas as pd
import torch

from .checkpoints import (
    CONTROLS, FITS, PRINCIPAL, REFERENCE_FOLD, REFERENCE_SEED, STUDY,
    load_fold, load_principal, read_json, trial_catalog,
)
from .data.preprocessing import apply_normalization
from .data.splitting import PROTOCOL_PATH
from .evaluation import tensor_inputs
from .models import forward_logits


def verify_artifacts():
    principal = {name: load_principal(name)[1]["checkpoint_sha256"] for name in PRINCIPAL}
    reference = {name: load_fold(name, REFERENCE_FOLD, REFERENCE_SEED)[1]["checkpoint_sha256"]
                 for name in (*PRINCIPAL, *CONTROLS)}
    return {"principal_checkpoint_sha256": principal, "reference_checkpoint_sha256": reference}


def _verify_cell(cell, trial, protocol):
    fold, seed = cell["fold"], cell["seed"]
    config, recorded = trial["config"], trial["metrics"]
    validation = protocol["folds"][fold]["val"]
    tn, fp, fn, tp = np.asarray(recorded["confusion"]).ravel()
    normal, abnormal = tn + fp, fn + tp
    subtotals = {symbol: values["n"] for symbol, values in cell["subtypes"].items()}
    if (trial["scope"] != "frozen development" or (config["fold"], config["seed"]) != (fold, seed)
            or set(map(int, recorded["per_record"])) != set(validation["records"])
            or [normal, abnormal] != validation["counts"] or recorded["n"] != normal + abnormal
            or subtotals != {s: n for s, n in validation["subtypes"].items() if n}
            or cell["subtypes"] != recorded["per_subtype"]):
        raise ValueError(f"Evidence does not match the frozen split: {cell['source']}")
    from_confusion = {
        "normal_recall": tn / normal,
        "abnormal_recall": tp / abnormal,
        "balanced_accuracy": (tn / normal + tp / abnormal) / 2,
        "abnormal_f1": 2 * tp / (2 * tp + fp + fn),
    }
    if any(not np.isclose(recorded[key], value, atol=1e-12, rtol=0) for key, value in from_confusion.items()):
        raise ValueError(f"Confusion matrix disagrees with classification metrics: {cell['source']}")


def verify_evidence():
    trials = trial_catalog()
    comparison = read_json(STUDY / "comparison.json")
    protocol = read_json(PROTOCOL_PATH)
    expected_cells = {(fold, seed) for fold in range(3) for seed in protocol["training"]["seeds"]}
    validated = 0
    for name, summary in comparison.items():
        cells = summary["folds"]
        if len(cells) != len(expected_cells) or {(c["fold"], c["seed"]) for c in cells} != expected_cells:
            raise ValueError(f"Missing or duplicate fold results for {name}.")
        for cell in cells:
            trial = trials[cell["source"]]
            _verify_cell(cell, trial, protocol)
            if any(cell[key] != trial["metrics"][key] for key in summary["mean"]):
                raise ValueError(f"Summary differs from trial metrics: {cell['source']}")
            validated += 1
        for key, expected in summary["mean"].items():
            np.testing.assert_allclose(np.mean([c[key] for c in cells]), expected, rtol=0, atol=1e-12)
        for seed, seed_summary in summary["per_seed"].items():
            seed_cells = [c for c in cells if c["seed"] == int(seed)]
            for key, expected in seed_summary["mean"].items():
                np.testing.assert_allclose(np.mean([c[key] for c in seed_cells]), expected, rtol=0, atol=1e-12)
            for symbol, pooled in seed_summary["subtypes"].items():
                values = [c["subtypes"][symbol] for c in seed_cells if symbol in c["subtypes"]]
                n = sum(v["n"] for v in values)
                correct = sum(round(v["n"] * v["recall"]) for v in values)
                if pooled != {"n": n, "correct": correct, "recall": correct / n}:
                    raise ValueError(f"Pooled subtype evidence differs: {name}, seed {seed}, {symbol}")
    return {"trial_cells": len(trials), "verified_comparison_cells": validated,
            "balanced_accuracy": {name: model["mean"]["balanced_accuracy"]
                                  for name, model in comparison.items()}}


def verify_parity(rows, windows, protocol, devices):
    reference = read_json(FITS / "development_reference.json")
    beat_ids = reference["beat_ids"]
    indices = pd.Index(rows.beat_id).get_indexer(beat_ids)
    if (len(set(beat_ids)) != len(beat_ids) or (indices < 0).any()
            or not rows.iloc[indices].record_id.isin(protocol["validation_records"][reference["fold"]]).all()):
        raise ValueError("Output parity fixture is outside the expected development fold.")
    counts = {}
    for name in PRINCIPAL:
        counts[name] = {}
        for device in devices:
            model, config, study = load_principal(name, device)
            normalized = apply_normalization(windows[indices], config["normalization"])
            x = torch.from_numpy(normalized).unsqueeze(1).to(device)
            with torch.inference_mode():
                encoded = tensor_inputs(x, config["variant"], study.model)
                logits = forward_logits(model, encoded).cpu().numpy()
            expected = np.asarray(reference["models"][name][device]["logits"], dtype=np.float32)
            np.testing.assert_allclose(logits, expected, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(logits.argmax(1), expected.argmax(1))
            counts[name][device] = {"beats": len(logits),
                                    "max_abs_logit_difference": float(np.max(np.abs(logits - expected)))}
    return counts
