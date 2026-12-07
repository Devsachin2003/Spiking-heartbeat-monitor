"""Fit a selected recipe on development data or evaluate it after test approval."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from data import SPLITS

from .audit import digest, metrics, save_json
from .data import apply_rhythm_scaling, load_development, load_rr, prepare_fold
from .models import build_model, uses_rhythm
from .preprocessing import apply_normalization
from .protocol import PROTOCOL_PATH, read_protocol
from .run import RUNS, append_log, evaluate, report_activity, tensor_inputs, train
from .settings import read_settings

RECIPE = Path("configs/experimental_optimized_candidates.json")


def read_recipe(path):
    recipe = json.loads(path.read_text(encoding="utf-8"))
    if recipe["protocol_sha256"] != digest(PROTOCOL_PATH):
        raise ValueError("Recipe and frozen development protocol differ.")
    if recipe["decision"] != "logit argmax, abnormal if p > 0.5":
        raise ValueError("Unexpected decision rule.")
    return recipe


def fit(path, recipe, root, data_dir):
    rows, windows = load_development(data_dir)
    read_protocol(PROTOCOL_PATH, rows, data_dir)
    root.mkdir(parents=True)
    save_json(root / "recipe.json", recipe)
    save_json(root / "settings.json", recipe["settings"])
    settings = read_settings(root / "settings.json", recipe["settings"])
    rr = load_rr(rows, data_dir) if any(uses_rhythm(name, cfg.model) for name, cfg in settings.items()) else None
    fit_report = {}
    for name, cfg in settings.items():
        use_rr = uses_rhythm(name, cfg.model)
        x, labels, is_val, rhythm, norm = prepare_fold(
            rows, windows, [], rr if use_rr else None, cfg.preprocessing)
        dest = root / name
        dest.mkdir()
        args = SimpleNamespace(protocol=PROTOCOL_PATH, seed=recipe["seed"], epochs=recipe["epochs"],
                               batch_size=recipe["batch_size"], lr=recipe["lr"][name], smoke=False,
                               fit_only=True)
        fit_report[name] = train(dest, args, name, rows, x.cuda(), labels.cuda(), is_val,
                                 rhythm.cuda() if use_rr else None,
                                 {"normalization": norm, "recipe_sha256": digest(path),
                                  "fit_records": sorted(set(rows.record_id))}, cfg)
        fit_report[name]["checkpoint_sha256"] = digest(dest / fit_report[name]["checkpoint"])
    save_json(root / "fit.json", {"recipe_sha256": digest(path), "models": fit_report})
    append_log(["## Final candidate fit", f"- Full development fit written to `{root.as_posix()}`."])


def evaluate_locked(path, recipe, fitted, root, data_dir):
    manifest_dir = data_dir / "processed/v1_full"
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    for name, expected in protocol["input_sha256"].items():
        if digest(manifest_dir / name) != expected:
            raise ValueError("Official data do not match the frozen protocol.")
    if digest(path) != json.loads((fitted / "fit.json").read_text())["recipe_sha256"]:
        raise ValueError("Fit metadata and supplied recipe differ.")
    fit_records = json.loads((fitted / "fit.json").read_text())["models"]
    if json.loads((fitted / "settings.json").read_text()) != recipe["settings"]:
        raise ValueError("Fitted settings differ from the recipe.")
    settings = read_settings(fitted / "settings.json", recipe["settings"])
    rows = pd.read_csv(manifest_dir / "manifest.csv")
    rows = rows[rows.split.eq("test")].reset_index(drop=True)
    if set(rows.record_id) != set(SPLITS["test"]):
        raise ValueError("Unexpected locked test membership.")
    with np.load(manifest_dir / "windows.npz", allow_pickle=False) as archive:
        windows = archive["test"]
    if len(windows) != len(rows) or not np.isfinite(windows).all():
        raise ValueError("Locked windows do not match the manifest.")
    rr = load_rr(rows, data_dir) if any(uses_rhythm(name, cfg.model) for name, cfg in settings.items()) else None
    labels = torch.as_tensor(rows.label.to_numpy().copy(), dtype=torch.long, device="cuda")
    indices = torch.arange(len(rows), device="cuda")
    root.mkdir(parents=True)
    for name, cfg in settings.items():
        dest = root / name
        dest.mkdir()
        checkpoint_path = fitted / name / fit_records[name]["checkpoint"]
        if digest(checkpoint_path) != fit_records[name]["checkpoint_sha256"]:
            raise ValueError("Fitted checkpoint content changed.")
        fitted_config = json.loads((fitted / name / "config.json").read_text())
        norm = fitted_config["normalization"]
        x = torch.from_numpy(apply_normalization(windows, norm)).unsqueeze(1).cuda()
        rhythm = None
        if uses_rhythm(name, cfg.model):
            rhythm = apply_rhythm_scaling(rr, norm["rr"]["mean"], norm["rr"]["std"]).cuda()
        model = build_model(name, cfg.model).cuda()
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model_state"])
        inputs = tensor_inputs(x, name, cfg.model)
        y, pred, p, sums = evaluate(model, inputs, labels, rhythm, indices, recipe["batch_size"], activity=True)
        table = rows[["beat_id", "record_id", "symbol"]].assign(y_true=y, y_pred=pred, p_abnormal=p)
        table.to_csv(dest / "predictions.csv", index=False)
        save_json(dest / "metrics.json", {
            **metrics(y, pred, p),
            "per_subtype": {symbol: {"n": len(g), "recall": float((g.y_true == g.y_pred).mean())}
                            for symbol, g in table.groupby("symbol")},
            "activity": report_activity(model, name, x, inputs, labels, indices, sums, cfg.model),
            "recipe_sha256": digest(path), "checkpoint_sha256": digest(checkpoint_path),
        })
    append_log(["## Locked test evaluation", f"- Evaluation artifacts: `{root.as_posix()}`."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate-locked"))
    parser.add_argument("run_id")
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    parser.add_argument("--fitted", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("Use a new experiment identifier.")
    if args.action == "evaluate-locked" and args.fitted is None:
        parser.error("Supply the completed full-development fit directory.")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    torch.set_num_threads(1)
    recipe = read_recipe(args.recipe)
    root = RUNS / args.run_id
    if args.action == "fit":
        command = ".venv/Scripts/python.exe -B -u -m experimental.release " + subprocess.list2cmdline(sys.argv[1:])
        append_log(["## Full development fit started", f"- Command: `{command}`.",
                    "- Training cohort: original train and validation records. No evaluation split."])
        fit(args.recipe, recipe, root, args.data_dir)
    else:
        evaluate_locked(args.recipe, recipe, args.fitted, root, args.data_dir)


if __name__ == "__main__":
    main()

