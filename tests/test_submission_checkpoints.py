"""Regression checks for original and selected checkpoint formats."""

import pytest
import torch

from src.artifacts import save_json
from src.checkpoints import (
    CONTROLS, FITS, PRINCIPAL, load_fold, load_historical, load_principal, load_trained_fold,
    read_json, trial_catalog, trial_settings,
)
from src.data.mitbih import SAME_PATIENT_GROUPS, SPLITS
from src.models import (
    AccuracySNN, EfficiencySNN, ModelOptions, OptimizedANN, build_model,
    count_trainable_parameters, describe_model, forward_logits,
)
from src.models.ann import BaselineMLP
from src.models.encoding import encode
from src.models.snn_common import SpikingHeartbeatClassifier
from src.verification import verify_artifacts, verify_evidence


def test_packaged_checkpoints_and_evidence():
    fits = verify_artifacts()
    assert set(fits["principal_checkpoint_sha256"]) == set(PRINCIPAL)
    assert set(fits["reference_checkpoint_sha256"]) == set(PRINCIPAL + CONTROLS)
    assert set(fits["historical_checkpoint_sha256"]) == set(CONTROLS)
    evidence = verify_evidence()
    assert evidence["trial_cells"] == 118
    assert evidence["verified_comparison_cells"] == 36


@pytest.mark.parametrize("name,architecture,shape", (
    ("optimized_ann", OptimizedANN, (1, 256)),
    ("accuracy_snn", AccuracySNN, (256, 2)),
    ("efficiency_snn", EfficiencySNN, (192, 2)),
))
def test_frozen_full_fit(name, architecture, shape):
    model, config, study = load_principal(name)
    assert isinstance(model, architecture)
    assert config["epochs"] == 5
    assert len(config["fit_records"]) == 34
    data = encode(torch.zeros(2, 1, 256), config["variant"], study.model)
    assert data.shape[1:] == shape
    with torch.no_grad():
        assert torch.isfinite(forward_logits(model, data)).all()


@pytest.mark.parametrize("name", CONTROLS)
def test_frozen_original_control(name):
    _, config, study = load_fold(name, fold=0, seed=42)
    assert study.preprocessing == "global"
    assert config["selection"] == "fixed final epoch"


@pytest.mark.parametrize(("name", "architecture", "fit_hash"), [
    ("original_ann", BaselineMLP, "85c5e726bfff4fa7255330c13f6895db9c62fd674afc4df026653d980d22a8ae"),
    ("original_snn", SpikingHeartbeatClassifier, "29cb81729318bdce226c748fea039bd11d88f61a8d24f0e5aa6f4c0249b309e4"),
])
def test_original_historical_fit(name, architecture, fit_hash):
    model, entry = load_historical(name)
    assert type(model) is architecture
    assert entry["checkpoint_sha256"] == fit_hash
    assert entry["selection"]["selected"]["best_epoch"] == 1
    assert entry["selection"]["test_used_for_selection"] is False
    assert entry["normalization"]["fit_split"] == "train"
    assert entry["training"]["loader"]["batch_size"] == 64
    with torch.inference_mode():
        logits = model(torch.zeros(1, 1, 256))["logits"]
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


def test_historical_fit_split_matches_original_partitions():
    split = read_json(FITS / "historical_baselines.json")["original_split"]
    assert split["records"] == SPLITS
    assert split["same_patient_records"] == [list(group) for group in SAME_PATIENT_GROUPS]


_EARLY_TRIALS = [
    (f"frozen-seed{seed}-fold{fold}/snn_bins", None)
    for seed in (42, 43) for fold in range(3)
] + [
    (f"opt-01-seed42-fold0/{variant}", variant)
    for variant in ("snn_bins_unordered", "snn_bins_repeated")
]


@pytest.mark.parametrize(("trial_id", "control"), _EARLY_TRIALS)
def test_early_readout_trial_replay(trial_id, control):
    trial = trial_catalog()[trial_id]
    config = trial["config"]
    settings = trial_settings(config)
    variant = control or "snn_bins"
    assert trial["scope"] == "frozen development"
    assert config["variant"] == variant
    assert config["selection"] == "fixed final epoch"
    assert config["epochs"] == 5
    assert config["batch_size"] == 1024
    assert config["lr"] == 0.0003
    assert settings.model == ModelOptions()
    assert settings.optimizer == "Adam"
    assert settings.preprocessing == "global"
    assert settings.weighting == "inverse"

    model = build_model(variant, settings.model)
    architecture = describe_model(variant, model, settings.model)
    recorded = config["architecture"]
    assert architecture["width"] == tuple(recorded["hidden"])
    assert architecture["bins"] == recorded["readout_bins"]
    assert architecture["actual_encoder"] == recorded["encoder"]
    assert architecture["readout_control"] == control
    assert architecture["simulation_steps"] == 256
    assert count_trainable_parameters(model) == config["parameter_count"] == 9154


def test_early_trial_rejects_mismatched_readout_provenance():
    config = trial_catalog()["opt-01-seed42-fold0/snn_bins_unordered"]["config"]
    with pytest.raises(ValueError, match="Invalid model options"):
        trial_settings({**config, "variant": "snn_bins_repeated"})


def test_external_checkpoint_rejects_training_validation_overlap(tmp_path):
    name = "original_ann"
    _, config, _ = load_fold(name, fold=0, seed=42)
    validation = config["split"]["val"]["records"]
    save_json(tmp_path / "config.json", {
        **config,
        "model_name": name,
        "validation_records": validation,
        "fit_records": SPLITS["train"] + SPLITS["val"],
    })
    save_json(tmp_path / "summary.json", {"checkpoint_sha256": config["checkpoint_sha256"]})
    # The overlapping fit records must be rejected before a weight file is needed.
    with pytest.raises(ValueError, match="Training run does not match"):
        load_trained_fold(tmp_path, name, fold=0, seed=42)
