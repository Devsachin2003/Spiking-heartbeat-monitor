"""Run the fixed-v1 SNN trial and evaluate the model selected on validation."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data import get_class_counts, get_loaders
from snn import SpikingHeartbeatClassifier
from snn_evidence import write_evidence
from snn_train import ProgressLoader
from train_eval import evaluate, fit

CONFIG = {"mode": "full", "batch_size": 64, "seed": 42, "num_workers": 0}
DATA = Path("data/processed/v1_full")
TRIALS = {0.001: "seed42_lr001", 0.0003: "seed42_lr0003"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def loaders():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return get_loaders(CONFIG)


def train(root, learning_rate):
    output = root / TRIALS[learning_rate]
    output.mkdir(parents=True)
    train_loader, val_loader, _ = loaders()
    counts = get_class_counts(CONFIG)
    paths = [Path(name) for name in ("data.py", "snn.py", "train_eval.py")]
    paths += [DATA / name for name in ("manifest.csv", "normalization.json", "windows.npz")]
    save_json(output / "config.json", {
        "loader": CONFIG, "lr": learning_rate, "optimizer": "Adam", "weight_decay": 0,
        "max_epochs": 30, "patience": 5, "class_counts": counts,
        "class_weights": [sum(counts) / (2 * n) for n in counts],
        "device": "cpu", "threads": 1,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "numpy", "wfdb", "snntorch")},
        "sha256": {str(path): sha256(path) for path in paths},
    })
    fit(SpikingHeartbeatClassifier(), ProgressLoader(train_loader), counts, torch.device("cpu"),
        checkpoint_path=output / "best.pt", epochs=30, lr=learning_rate, val_loader=val_loader)


def trial_summary(root, learning_rate):
    directory = root / TRIALS[learning_rate]
    with (directory / "history.csv").open(newline="") as handle:
        history = list(csv.DictReader(handle))
    best_row = max(history, key=lambda row: float(row["val_balanced_accuracy"]))
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if (checkpoint["epoch"], checkpoint["val_balanced_accuracy"]) != (
        int(best_row["epoch"]), float(best_row["val_balanced_accuracy"])
    ):
        raise ValueError(f"Checkpoint and validation history disagree in {directory}")
    config = json.loads((directory / "config.json").read_text())
    if config["lr"] != learning_rate or config["loader"] != CONFIG:
        raise ValueError(f"Unexpected trial configuration in {directory}")
    for name, expected in config["sha256"].items():
        if sha256(Path(name)) != expected:
            raise ValueError(f"Training source or dataset changed: {name}")
    return {
        "trial": directory.name, "lr": learning_rate, "epochs_run": len(history),
        "best_epoch": checkpoint["epoch"],
        "validation_balanced_accuracy": checkpoint["val_balanced_accuracy"],
        "checkpoint_sha256": sha256(directory / "best.pt"),
    }


def select(root, include_lower_lr):
    rates = tuple(TRIALS) if include_lower_lr else (0.001,)
    trials = [trial_summary(root, rate) for rate in rates]
    if not include_lower_lr and (root / TRIALS[0.0003]).exists():
        raise ValueError("Include the existing lower-rate trial in selection.")
    selected = max(trials, key=lambda trial: trial["validation_balanced_accuracy"])
    output = root / "selected"
    output.mkdir()
    directory = root / selected["trial"]
    for filename in ("config.json", "history.csv", "best.pt"):
        shutil.copyfile(directory / filename, output / filename)
    shutil.copyfile(DATA / "normalization.json", output / "normalization.json")
    save_json(output / "selection.json", {
        "criterion": "Highest validation balanced accuracy; default learning rate on ties",
        "trials": trials, "selected": selected, "test_used_for_selection": False,
    })
    print(json.dumps(selected, indent=2))


def export(root):
    output = root / "selected"
    selection = json.loads((output / "selection.json").read_text())["selected"]
    current = trial_summary(root, selection["lr"])
    checkpoint_path = output / "best.pt"
    if current != selection or sha256(checkpoint_path) != selection["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint no longer matches validation selection.")
    train_loader, val_loader, test_loader = loaders()
    model = SpikingHeartbeatClassifier()
    destination = output / "evaluation"
    if destination.exists():
        raise FileExistsError(f"Evaluation already exported to {destination}")
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary) / "evaluation"
        for split, loader in (("val", val_loader), ("test", test_loader)):
            metrics = evaluate(model, loader, torch.device("cpu"), checkpoint_path=checkpoint_path,
                               output_dir=staging / split, split=split, model_kind="snn")
            if split == "val" and metrics["balanced_accuracy"] != selection["validation_balanced_accuracy"]:
                raise ValueError("Validation replay disagrees with the recorded selection.")
        write_evidence(model, train_loader.dataset, staging / "figures")
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/snn_final"))
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--lr", type=float, choices=TRIALS, default=0.001)
    selection = commands.add_parser("select")
    selection.add_argument("--include-lower-lr", action="store_true")
    commands.add_parser("export")
    args = parser.parse_args()
    if args.command == "train":
        train(args.run_dir, args.lr)
    elif args.command == "select":
        select(args.run_dir, args.include_lower_lr)
    else:
        export(args.run_dir)


if __name__ == "__main__":
    main()
