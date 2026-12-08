"""Prepare MIT-BIH, train frozen recipes, evaluate checkpoints, or inspect ECG errors."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .artifacts import digest, frozen_config_digest, save_json
from .checkpoints import (
    CONTROLS, FITS, PRINCIPAL, REFERENCE_FOLD, REFERENCE_SEED, ROOT, STUDY, load_fold, load_principal,
    load_trained_fold, read_json, recipe_settings, trial_catalog, trial_settings,
)
from .data.dataset import apply_rhythm_scaling, load_development, load_locked, load_rr, prepare_fold
from .data.mitbih import download_mitdb, prepare_data
from .data.preprocessing import apply_normalization
from .data.splitting import PROTOCOL_PATH, build_protocol, read_protocol
from .efficiency import profile_matched, report_activity
from .error_analysis import compare_predictions, waveform
from .evaluation import breakdown, evaluate, metrics, prediction_table, tensor_inputs
from .models.options import uses_rhythm
from .settings import StudySettings
from .training import train
from .verification import verify_artifacts, verify_evidence, verify_parity

NAMES = (*PRINCIPAL, *CONTROLS)
DEFAULT_DATA = ROOT / "data"


def prepare(args):
    if args.download:
        download_mitdb(args.data_dir)
    print(prepare_data({"data_dir": str(args.data_dir), "mode": args.mode}))


def train_command(args):
    """Resolve the frozen recipe and fit on development records only."""
    rows, windows = load_development(args.data_dir)
    protocol = read_protocol(PROTOCOL_PATH, rows, windows, args.data_dir)
    matched = protocol["training"]
    if args.trial:
        trial = trial_catalog()[args.trial]
        if trial["scope"] != "frozen development" or args.fold is None:
            raise ValueError("Select a frozen development trial and its fold.")
        config = trial["config"]
        if (config["fold"], config["seed"]) != (args.fold, args.seed):
            raise ValueError("Requested fold and seed must match the original trial.")
        variant, study = config["variant"], trial_settings(config)
        epochs, batch_size, lr = (config[key] for key in ("epochs", "batch_size", "lr"))
    elif args.model in PRINCIPAL:
        fit = read_json(FITS / "manifest.json")[args.model]
        recipe, settings = recipe_settings(ROOT / fit["recipe"])
        variant = fit["config"]["variant"]
        study = settings[variant]
        epochs, batch_size, lr = recipe["epochs"], recipe["batch_size"], recipe["lr"][variant]
        if args.fold is None and args.seed != recipe["seed"]:
            raise ValueError("Full development fit requires its frozen seed.")
    else:
        variant = {"original_ann": "ann", "original_snn": "snn"}[args.model]
        study = StudySettings()
        epochs, batch_size, lr = (matched[key] for key in ("epochs", "batch_size", "lr"))
    if args.fold is None and (args.smoke or args.model not in PRINCIPAL):
        raise ValueError("Smokes and original controls require a development fold.")
    validation = [] if args.fold is None else protocol["validation_records"][args.fold]
    rr = load_rr(rows, args.data_dir) if uses_rhythm(variant, study.model) else None
    x, labels, mask, rhythm, norm = prepare_fold(rows, windows, validation, rr, study.preprocessing)
    args.output.mkdir(parents=True)
    options = SimpleNamespace(protocol=PROTOCOL_PATH, seed=args.seed,
                              epochs=1 if args.smoke else epochs,
                              batch_size=16 if args.smoke else batch_size, lr=lr, smoke=args.smoke,
                              fit_only=args.fold is None)
    result = train(args.output, options, variant, rows, x.cuda(), labels.cuda(), mask,
                   None if rhythm is None else rhythm.cuda(),
                   {"normalization": norm, "fold": args.fold, "model_name": args.model,
                    "source_trial": args.trial, "protocol": {"sha256": frozen_config_digest(PROTOCOL_PATH)},
                    "fit_records": sorted(set(rows.loc[~mask, "record_id"])),
                    "validation_records": validation}, study)
    save_json(args.output / "summary.json", {
        "checkpoint_sha256": digest(args.output / "best.pt"),
        **{key: result[key] for key in ("checkpoint", "epoch", "parameters", "seconds") if key in result},
    })


def evaluate_command(args):
    """Replay a development fold or evaluate the three principal fits with test approval."""
    locked = args.approved_locked_evaluation
    if locked and (args.fold is not None or args.limit is not None or args.fits is not None
                   or set(args.models) != set(PRINCIPAL)):
        raise ValueError("Locked evaluation uses all three full development fits without subset options.")
    if not locked and args.fold is None:
        raise ValueError("Choose a frozen development fold.")
    if not locked and args.fits is None and (args.fold, args.seed) != (REFERENCE_FOLD, REFERENCE_SEED):
        raise ValueError("Packaged weights cover fold 0, seed 42. Provide trained weights with --fits.")
    if locked:
        protocol = read_json(PROTOCOL_PATH)
        rows, windows = load_locked(args.data_dir, protocol)
    else:
        rows, windows = load_development(args.data_dir)
        protocol = read_protocol(PROTOCOL_PATH, rows, windows, args.data_dir)
        selection = np.flatnonzero(rows.record_id.isin(protocol["validation_records"][args.fold]))
        if args.limit:
            # Keep both labels in a bounded deterministic entry-point check.
            selection = np.sort(np.concatenate([
                selection[rows.label.to_numpy()[selection] == label][:args.limit] for label in (0, 1)
            ]))
        rows, windows = rows.iloc[selection].reset_index(drop=True), windows[selection]
    args.output.mkdir(parents=True)
    labels = torch.as_tensor(rows.label.to_numpy(copy=True), device=args.device)
    indices = torch.arange(len(rows), device=args.device)
    for name in dict.fromkeys(args.models):
        if locked:
            model, config, study = load_principal(name, args.device)
        elif args.fits is not None:
            model, config, study = load_trained_fold(args.fits / name, name, args.fold, args.seed, args.device)
        else:
            model, config, study = load_fold(name, args.fold, args.seed, args.device)
        variant = config["variant"]
        norm = config["normalization"]
        x = torch.from_numpy(apply_normalization(windows, norm)).unsqueeze(1).to(args.device)
        rhythm = None
        if uses_rhythm(variant, study.model):
            rr = load_rr(rows, args.data_dir)
            rhythm = apply_rhythm_scaling(rr, norm["rr"]["mean"], norm["rr"]["std"]).to(args.device)
        inputs = tensor_inputs(x, variant, study.model)
        y, prediction, score, hidden = evaluate(
            model, inputs, labels, rhythm, indices, config["batch_size"], activity=True)
        table = prediction_table(rows, y, prediction, score)
        output = args.output / name
        output.mkdir()
        table.to_csv(output / "predictions.csv", index=False)
        save_json(output / "metrics.json", {
            "cohort": "locked test" if locked else "development validation", "fold": args.fold,
            "seed": config["seed"], "smoke_limit_per_class": args.limit,
            "checkpoint_smoke": config["smoke"],
            "checkpoint_sha256": config["checkpoint_sha256"],
            "protocol_sha256": frozen_config_digest(PROTOCOL_PATH),
            "parameters": config["parameter_count"], "normalization": norm,
            **metrics(y, prediction, score), **breakdown(table),
            "activity": report_activity(model, variant, x, inputs, labels, indices, hidden, study.model),
        })


def analyze(args):
    paths = {name: args.evaluation / name / "predictions.csv" for name in args.models}
    aligned, summary = compare_predictions(paths)
    args.output.mkdir(parents=True)
    aligned.to_csv(args.output / "paired_predictions.csv", index=False)
    save_json(args.output / "errors.json", summary)


def profile(args):
    torch.set_num_threads(1)
    rows, windows = load_development(args.data_dir)
    protocol = read_protocol(PROTOCOL_PATH, rows, windows, args.data_dir)
    reference = read_json(STUDY / "efficiency.json")
    indices = pd.Index(rows.beat_id).get_indexer(reference["beat_ids"])
    if (indices < 0).any() or not rows.iloc[indices].record_id.isin(
        protocol["validation_records"][REFERENCE_FOLD]
    ).all():
        raise ValueError("Profiling beats no longer match development fold 0.")
    windows = windows[indices]
    labels = rows.iloc[indices].label.to_numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    results = {}
    for name in dict.fromkeys(args.models):
        model, config, study = load_fold(name, REFERENCE_FOLD, REFERENCE_SEED, "cuda")
        results[name] = profile_matched(model, config, study.model, windows, labels)
        del model
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump({"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "cuda": torch.version.cuda, "beat_ids": reference["beat_ids"], "profiles": results},
                  handle, indent=2, allow_nan=False)
        handle.write("\n")


def waveform_command(args):
    signal, symbols = waveform(args.data_dir, args.record, args.sample, args.approved_locked_waveform)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        signal.to_csv(handle, index=False)
    print(f"{args.record}:{args.sample} annotation {', '.join(symbols)}")


def verify(args):
    result = {**verify_artifacts(), **verify_evidence()}
    if args.protocol:
        rows, windows = load_development(args.data_dir)
        protocol = read_protocol(PROTOCOL_PATH, rows, windows, args.data_dir)
        if build_protocol(rows, protocol["input_sha256"]) != protocol:
            raise ValueError("The model-blind allocation differs from the frozen partition.")
        result.update(development_beats=len(rows), development_records=int(rows.record_id.nunique()),
                      patient_leakage=False, regenerated_allocation=True,
                      validation_records=protocol["validation_records"])
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        result["parity"] = verify_parity(rows, windows, protocol, devices)
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    data = commands.add_parser("prepare", help="Prepare the official MIT-BIH data.")
    data.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    data.add_argument("--mode", choices=("full", "sample"), default="full")
    data.add_argument("--download", action="store_true")
    data.set_defaults(action=prepare)

    fit = commands.add_parser("train", help="Train a frozen model or replay a frozen development recipe.")
    fit.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    source = fit.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", choices=NAMES)
    source.add_argument("--trial", help="Trial catalogue key, including its model suffix.")
    fit.add_argument("--fold", type=int, choices=range(3))
    fit.add_argument("--seed", type=int, choices=(42, 43), default=42)
    fit.add_argument("--smoke", action="store_true")
    fit.add_argument("--output", type=Path, required=True)
    fit.set_defaults(action=train_command)

    evaluation = commands.add_parser("evaluate", help="Replay predictions on a matched development fold.")
    evaluation.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    evaluation.add_argument("--models", choices=NAMES, nargs="+", default=PRINCIPAL)
    evaluation.add_argument("--fold", type=int, choices=range(3))
    evaluation.add_argument("--seed", type=int, choices=(42, 43), default=42)
    evaluation.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    evaluation.add_argument("--fits", type=Path, help="Parent directory containing named training runs.")
    evaluation.add_argument("--limit", type=int, metavar="BEATS_PER_CLASS")
    evaluation.add_argument("--approved-locked-evaluation", action="store_true")
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.set_defaults(action=evaluate_command)

    errors = commands.add_parser("errors", help="Compare matched prediction exports.")
    errors.add_argument("--evaluation", type=Path, required=True)
    errors.add_argument("--models", choices=NAMES, nargs="+", default=PRINCIPAL)
    errors.add_argument("--output", type=Path, required=True)
    errors.set_defaults(action=analyze)

    timing = commands.add_parser("profile", help="Replay the common-cohort CUDA timing.")
    timing.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    timing.add_argument("--models", choices=NAMES, nargs="+", default=PRINCIPAL)
    timing.add_argument("--output", type=Path, required=True)
    timing.set_defaults(action=profile)

    ecg = commands.add_parser("waveform", help="Export the unfiltered MLII window for a beat.")
    ecg.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ecg.add_argument("--record", type=int, required=True)
    ecg.add_argument("--sample", type=int, required=True)
    ecg.add_argument("--approved-locked-waveform", action="store_true")
    ecg.add_argument("--output", type=Path, required=True)
    ecg.set_defaults(action=waveform_command)

    check = commands.add_parser(
        "verify", aliases=["reproduce"], help="Verify checkpoint integrity and reported development results."
    )
    check.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    check.add_argument("--protocol", action="store_true")
    check.add_argument("--output", type=Path)
    check.set_defaults(action=verify)
    args = parser.parse_args()
    if hasattr(args, "data_dir"):
        args.data_dir = args.data_dir.resolve()
    if hasattr(args, "limit") and args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    args.action(args)


if __name__ == "__main__":
    main()
