"""Load hash-verified full-development, fold, and historical checkpoints."""

from dataclasses import fields
import gzip
import json
from pathlib import Path

import torch

from .artifacts import digest, frozen_config_digest
from .data.splitting import PROTOCOL_PATH
from .models import ModelOptions, build_model, count_trainable_parameters, describe_model
from .models.ann import BaselineMLP
from .models.options import DEFAULT
from .models.snn_common import SpikingHeartbeatClassifier
from .settings import StudySettings, settings_from_mapping

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/study"
FITS = ROOT / "results/models"
PRINCIPAL = ("optimized_ann", "accuracy_snn", "efficiency_snn")
CONTROLS = ("original_ann", "original_snn")
REFERENCE_FOLD = 0
REFERENCE_SEED = 42
TEMPORAL_FIELDS = {"time_steps", "time_stride", "simulation_steps", "effective_snn_hz", "effective_beta"}
ORIGINAL_ARCHITECTURES = {
    "ann": {"hidden": [34], "activation": "ReLU"},
    "snn": {"hidden": [128, 64], "beta": .9, "threshold": 1.,
            "surrogate": "fast sigmoid, slope 25", "reset": "delayed subtract",
            "encoder": "binary last-reference delta, threshold 0.1", "readout_bins": 1,
            "bins_use_time_order": True},
}
_EARLY_FOUR_BIN = {key: value for key, value in ORIGINAL_ARCHITECTURES["snn"].items()
                   if key != "bins_use_time_order"}
_EARLY_FOUR_BIN["readout_bins"] = 4
EARLY_READOUT_ARCHITECTURES = {
    "snn_bins": {**_EARLY_FOUR_BIN, "bins_use_time_order": True},
    "snn_bins_unordered": {**_EARLY_FOUR_BIN, "readout_control": "snn_bins_unordered"},
    "snn_bins_repeated": {**_EARLY_FOUR_BIN, "readout_control": "snn_bins_repeated"},
}


def _uses_legacy_defaults(variant, architecture):
    """Match the descriptive metadata from the original and early readout trials."""
    return architecture is not None and architecture in (
        ORIGINAL_ARCHITECTURES.get(variant), EARLY_READOUT_ARCHITECTURES.get(variant)
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recipe_settings(recipe_path):
    recipe = read_json(recipe_path)
    if (recipe["protocol_sha256"] != frozen_config_digest(PROTOCOL_PATH)
            or recipe["decision"] != "logit argmax, abnormal if p > 0.5"):
        raise ValueError("Recipe conflicts with the frozen evaluation protocol.")
    return recipe, settings_from_mapping(recipe["settings"])


def trial_catalog():
    with gzip.open(STUDY / "trials.json.gz", "rt", encoding="utf-8") as handle:
        return json.load(handle)


def trial_settings(config):
    """Recover settings from either descriptive or structured trial metadata."""
    variant = config["variant"]
    architecture = config["architecture"]
    model = ({} if _uses_legacy_defaults(variant, architecture) else
             {f.name: architecture.get(f.name, f.default) for f in fields(ModelOptions)})
    values = {
        **{f.name: config.get(f.name, f.default) for f in fields(StudySettings)
           if f.name not in {"model", "preprocessing"}},
        "preprocessing": config["normalization"].get("preprocessing", "global"),
        "model": model,
    }
    return settings_from_mapping({variant: values})[variant]


def _load(path, metadata, config, settings, device):
    if digest(path) != metadata["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash differs from metadata: {path}")
    variant = config["variant"]
    model = build_model(variant, settings.model)
    architecture = json.loads(json.dumps(describe_model(variant, model, settings.model)))
    recorded = config["architecture"]
    # Early checkpoints predate the temporal-resolution metadata fields.
    required = architecture.keys() - TEMPORAL_FIELDS
    legacy = settings.model == DEFAULT and _uses_legacy_defaults(variant, recorded)
    modern = required <= recorded.keys() and all(architecture.get(key) == value for key, value in recorded.items())
    if not (legacy or modern):
        raise ValueError(f"Architecture differs from fitted configuration: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["epoch"] != config["epochs"] or count_trainable_parameters(model) != config["parameter_count"]:
        raise ValueError(f"Checkpoint metadata disagree with fitted configuration: {path}")
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval()


def load_principal(name, device="cpu"):
    """Load a full-development fit after checking its recipe and cohort."""
    entry = read_json(FITS / "manifest.json")[name]
    recipe_path = ROOT / entry["recipe"]
    config = entry["config"]
    variant = config["variant"]
    recipe, settings = recipe_settings(recipe_path)
    study = settings[variant]
    protocol = read_json(PROTOCOL_PATH)
    development = sorted(record for fold in protocol["validation_records"] for record in fold)
    if (frozen_config_digest(recipe_path) != entry["recipe_sha256"]
            or config["recipe_sha256"] != entry["recipe_sha256"]
            or config["fit_records"] != development
            or any(config[key] != recipe[key] for key in ("epochs", "batch_size", "seed"))
            or config["lr"] != recipe["lr"][variant]
            or config["normalization"]["preprocessing"] != study.preprocessing):
        raise ValueError(f"Fit metadata conflict with the frozen recipe for {name}.")
    model = _load(FITS / entry["checkpoint"], entry, config, study, device)
    return model, {**config, "checkpoint_sha256": entry["checkpoint_sha256"]}, study


def load_historical(name, device="cpu"):
    """Load an original validation-selected fit and return its archived metadata."""
    model_class = {"original_ann": BaselineMLP, "original_snn": SpikingHeartbeatClassifier}[name]
    entry = read_json(FITS / "historical_baselines.json")["models"][name]
    path = FITS / entry["checkpoint"]
    if digest(path) != entry["checkpoint_sha256"]:
        raise ValueError(f"Historical checkpoint hash differs from metadata: {path}")
    model = model_class()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    selected = entry["selection"]["selected"]
    if (payload["epoch"] != selected["best_epoch"]
            or payload["val_balanced_accuracy"] != selected["validation_balanced_accuracy"]
            or count_trainable_parameters(model) != entry["parameter_count"]):
        raise ValueError(f"Historical checkpoint metadata disagree: {path}")
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval(), entry


def load_fold(name, fold, seed, device="cpu"):
    selected = next(entry for entry in read_json(STUDY / "comparison.json")[name]["folds"]
                    if entry["fold"] == fold and entry["seed"] == seed)
    config = trial_catalog()[selected["source"]]["config"]
    if (config["protocol"]["sha256"] != frozen_config_digest(PROTOCOL_PATH)
            or (config["fold"], config["seed"]) != (fold, seed)):
        raise ValueError("Fold checkpoint comes from a different development split.")
    checkpoint = selected.get("checkpoint")
    if checkpoint is None:
        raise ValueError("This fold has no packaged weights. Train it and pass the run directory with --fits.")
    study = trial_settings(config)
    model = _load(STUDY / checkpoint, selected, config, study, device)
    return model, {**config, "checkpoint_sha256": selected["checkpoint_sha256"]}, study


def load_trained_fold(directory, name, fold, seed, device="cpu"):
    """Require a new fold fit to have used exactly the training complement."""
    config = read_json(directory / "config.json")
    metadata = read_json(directory / "summary.json")
    protocol = read_json(PROTOCOL_PATH)
    validation = protocol["validation_records"][fold]
    development = {record for cell in protocol["validation_records"] for record in cell}
    if (config["protocol"]["sha256"] != frozen_config_digest(PROTOCOL_PATH)
            or config["model_name"] != name or (config["fold"], config["seed"]) != (fold, seed)
            or config["selection"] != "fixed final epoch"
            or config["validation_records"] != validation
            or set(config["fit_records"]) != development - set(validation)):
        raise ValueError(f"Training run does not match model {name}, fold {fold} and seed {seed}: {directory}")
    study = trial_settings(config)
    model = _load(directory / "best.pt", metadata, config, study, device)
    return model, {**config, "checkpoint_sha256": metadata["checkpoint_sha256"]}, study
