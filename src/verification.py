"""Verify packaged checkpoints, development evidence and optional Phase 8 output parity."""

import numpy as np
import pandas as pd
import torch

from .artifacts import digest, matches_historical_hash
from .checkpoints import FITS, PRINCIPAL, ROOT, STUDY, load_principal, read_json, trial_catalog
from .data.dataset import load_development
from .data.preprocessing import apply_normalization
from .data.splitting import PROTOCOL_PATH, read_protocol
from .evaluation import metrics, tensor_inputs
from .models import forward_logits
from .models.ann import BaselineMLP
from .models.snn_common import SpikingHeartbeatClassifier


def verify_historical_fits():
    """Verify historical bundles and load their original network state keys."""
    fits = {}
    for name, bundle, model in (("original_ann", "role3", BaselineMLP),
                                ("original_snn", "role2", SpikingHeartbeatClassifier)):
        root = ROOT / "results" / bundle
        artifacts = read_json(root / "artifact_sha256.json")
        for relative, expected in artifacts.items():
            if not matches_historical_hash(root / relative, expected):
                raise ValueError(f"Historical {name} artifact changed: {relative}")
        path = root / "best.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model().load_state_dict(payload["model_state"], strict=True)
        fits[name] = digest(path)
    return fits


def verify_artifacts():
    protected = read_json(STUDY / "analyses/protected-artifacts.json")
    historical = {name: sha for name, sha in protected.items() if not name.startswith("runs/")}
    exact = 0
    for name, expected in historical.items():
        path = ROOT / name
        exact += digest(path) == expected
        if not matches_historical_hash(path, expected):
            raise ValueError(f"Protected historical artifact changed: {name}")
    manifest = read_json(FITS / "manifest.json")
    for name in PRINCIPAL:
        load_principal(name)
    return {
        "historical_artifacts": len(historical),
        "historical_artifacts_exact": exact,
        "historical_checkpoint_sha256": verify_historical_fits(),
        "principal_checkpoint_sha256": {name: manifest[name]["checkpoint_sha256"] for name in PRINCIPAL},
    }


def verify_evidence():
    trials = trial_catalog()
    comparison = read_json(STUDY / "comparison.json")
    protocol = read_json(PROTOCOL_PATH)
    validated = 0
    for name, summary in comparison.items():
        table = pd.read_csv(STUDY / f"predictions/{name}.csv.gz", dtype={"p_abnormal": np.float32})
        if table.duplicated(["seed", "fold", "beat_id"]).any():
            raise ValueError(f"Duplicated validation predictions for {name}")
        for cell in summary["folds"]:
            group = table[(table.seed == cell["seed"]) & (table.fold == cell["fold"])]
            trial = trials[cell["source"]]
            if (set(group.record_id) != set(protocol["validation_records"][cell["fold"]])
                    or set(group.run) != {cell["source"]}
                    or not group.beat_id.eq(group.record_id.astype(str) + ":" + group.sample_index.astype(str)).all()):
                raise ValueError(f"Predictions are outside the audited fold: {cell['source']}")
            observed = metrics(group.y_true.to_numpy(), group.y_pred.to_numpy(), group.p_abnormal.to_numpy())
            for key, value in observed.items():
                expected = trial["metrics"][key]
                matches = (np.isclose(value, expected, rtol=0, atol=1e-12)
                           if isinstance(value, float) else value == expected)
                if not matches:
                    raise ValueError(f"{name} differs from its source for {key}: {cell['source']}")
            if any(cell[key] != trial["metrics"][key] for key in summary["mean"]):
                raise ValueError(f"Summary differs from trial metrics: {cell['source']}")
            if "checkpoint" in cell and digest(STUDY / cell["checkpoint"]) != cell["checkpoint_sha256"]:
                raise ValueError(f"Fold checkpoint changed: {cell['checkpoint']}")
            validated += 1
        for key, expected in summary["mean"].items():
            if abs(np.mean([cell[key] for cell in summary["folds"]]) - expected) > 1e-12:
                raise ValueError(f"Mean differs from the six fold results: {name}/{key}")
    return {"trial_cells": len(trials), "verified_prediction_cells": validated,
            "balanced_accuracy": {name: model["mean"]["balanced_accuracy"]
                                  for name, model in comparison.items()}}


def verify_parity(data_dir, path, devices):
    rows, windows = load_development(data_dir)
    protocol = read_protocol(PROTOCOL_PATH, rows, data_dir)
    with np.load(path, allow_pickle=False) as reference:
        beat_ids = reference["beat_ids"]
        indices = pd.Index(rows.beat_id).get_indexer(beat_ids)
        if (indices < 0).any() or not rows.iloc[indices].record_id.isin(protocol["validation_records"][0]).all():
            raise ValueError("Parity fixture is outside development fold 0.")
        np.testing.assert_array_equal(windows[indices], reference["raw"])
        counts = {}
        for name in PRINCIPAL:
            counts[name] = {}
            for device in devices:
                model, config, study = load_principal(name, device)
                scaled = apply_normalization(windows[indices], config["normalization"])
                x = torch.from_numpy(scaled).unsqueeze(1).to(device)
                with torch.inference_mode():
                    encoded = tensor_inputs(x, config["variant"], study.model)
                    logits = forward_logits(model, encoded)
                np.testing.assert_array_equal(x.cpu().numpy(), reference[f"{name}_normalized"])
                np.testing.assert_array_equal(encoded.cpu().numpy(), reference[f"{name}_{device}_input"])
                output = logits.cpu().numpy()
                expected = reference[f"{name}_{device}_logits"]
                np.testing.assert_array_equal(output, expected)
                np.testing.assert_array_equal(output.argmax(1), expected.argmax(1))
                counts[name][device] = {"beats": len(output), "max_abs_logit_difference": 0.0}
    return {"development_beats": len(rows), "development_records": int(rows.record_id.nunique()),
            "patient_leakage": False, "locked_test_records_in_development": 0, "parity": counts}
