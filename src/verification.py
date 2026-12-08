"""Verify the submitted fits, frozen data and consolidated development evidence."""

import numpy as np
import pandas as pd
import torch

from .checkpoints import (
    CONTROLS, FITS, PRINCIPAL, REFERENCE_FOLD, REFERENCE_SEED, STUDY,
    load_fold, load_historical, load_principal, read_json, trial_catalog,
)
from .data.preprocessing import apply_normalization
from .data.splitting import PROTOCOL_PATH, patient_groups
from .evaluation import tensor_inputs
from .models import forward_logits


def verify_artifacts():
    """Verify the hashes and strict state-dict loads of the packaged checkpoints."""
    principal = {name: load_principal(name)[1]["checkpoint_sha256"] for name in PRINCIPAL}
    reference = {name: load_fold(name, REFERENCE_FOLD, REFERENCE_SEED)[1]["checkpoint_sha256"]
                 for name in (*PRINCIPAL, *CONTROLS)}
    historical = {name: load_historical(name)[1]["checkpoint_sha256"] for name in CONTROLS}
    return {"principal_checkpoint_sha256": principal, "reference_checkpoint_sha256": reference,
            "historical_checkpoint_sha256": historical}


def _verify_cell(cell, trial, protocol):
    """Tie one saved comparison to its fold census and confusion counts."""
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


def _patient_confusions(records):
    groups = patient_groups()
    counts = {}
    for record, metrics in records.items():
        record = int(record)
        patient = groups.get(record, (record,))
        counts[patient] = counts.get(patient, 0) + np.asarray(metrics["confusion"]).ravel()
    return counts


def _verify_efficiency_intervals(comparison, trials, seeds):
    """Reproduce the reported paired bootstrap using the saved per-record counts."""
    expected = read_json(STUDY / "intervals.json")["efficiency_vs_accuracy"]
    results = {}
    for seed in seeds:
        by_model = [
            {cell["fold"]: _patient_confusions(trials[cell["source"]]["metrics"]["per_record"])
             for cell in comparison[name]["folds"] if cell["seed"] == seed}
            for name in ("efficiency_snn", "accuracy_snn")
        ]
        rng = np.random.default_rng(31415)
        pooled_points, pooled_draws = [], []
        for fold in sorted(by_model[0]):
            candidate, control = (model[fold] for model in by_model)
            # The original analysis grouped patients by the string form of the record tuple.
            patients = sorted(candidate, key=str)
            if candidate.keys() != control.keys():
                raise ValueError(f"Patient sets differ in development fold {fold}, seed {seed}.")
            counts = np.array([[candidate[p], control[p]] for p in patients])
            support = counts.reshape(len(patients), 2, 2, 2).sum(axis=-1)
            if not np.array_equal(support[:, 0], support[:, 1]):
                raise ValueError(f"Patient class counts differ in development fold {fold}, seed {seed}.")
            # Apply the same patient draws to both models within each fold.
            draws = rng.integers(len(patients), size=(2000, len(patients)))
            pooled_points.append(counts.sum(axis=0))
            pooled_draws.append(counts[draws].sum(axis=1))
        # Pool confusion counts across folds before computing each recall difference.
        point = np.sum(pooled_points, axis=0)
        draws = np.sum(pooled_draws, axis=0)
        valid = (draws[:, 0, :2].sum(axis=1) > 0) & (draws[:, 0, 2:].sum(axis=1) > 0)
        draws = draws[valid]

        def recall_deltas(counts):
            normal = counts[..., 0] / counts[..., :2].sum(axis=-1)
            abnormal = counts[..., 3] / counts[..., 2:].sum(axis=-1)
            normal_delta = normal[..., 0] - normal[..., 1]
            abnormal_delta = abnormal[..., 0] - abnormal[..., 1]
            return normal_delta, abnormal_delta, (normal_delta + abnormal_delta) / 2

        result = {}
        for name, observed, samples in zip(
            ("normal_recall", "abnormal_recall", "balanced_accuracy"),
            recall_deltas(point),
            recall_deltas(draws),
        ):
            bounds = np.quantile(samples, [.025, .975]).tolist()
            archived = expected[str(seed)][name]
            np.testing.assert_allclose(
                [observed, *bounds], [archived["delta"], *archived["interval_95"]], rtol=0, atol=1e-12
            )
            result[name] = {"delta": float(observed), "interval_95": bounds}
        results[str(seed)] = result
    return results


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
                                  for name, model in comparison.items()},
            "development_efficiency_vs_accuracy_intervals":
                _verify_efficiency_intervals(comparison, trials, protocol["training"]["seeds"])}


def verify_parity(rows, windows, protocol, devices):
    """Check principal-model logits and decisions against development fixtures."""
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
