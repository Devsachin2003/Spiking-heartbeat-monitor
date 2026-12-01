"""Role 2 full-data integration checks using Role 4's unchanged fit().

This saves final-epoch weights only. It is not the validation-selected final
comparison. No test inputs are passed to the model.
"""

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from data import get_class_counts, get_loaders
from snn import SpikingHeartbeatClassifier
from train_eval import fit

ROOT = Path(__file__).resolve().parent


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


class ProgressLoader:
    """Preserve the shared runner while exposing long CPU training progress."""
    def __init__(self, loader):
        self.loader = loader
        self.epoch = 0

    def __iter__(self):
        self.epoch += 1
        for i, batch in enumerate(self.loader, 1):
            yield batch
            if i % 100 == 0 or i == len(self.loader):
                print(f"Epoch {self.epoch}: {i}/{len(self.loader)} training batches", flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["sample", "full"], default="full")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/snn_full_integration"))
    args = parser.parse_args()
    if not 1 <= args.epochs <= 30:
        parser.error("Use 1 to 30 epochs.")
    if args.output_dir.exists():
        parser.error("Output directory already exists; choose a new path to preserve evidence.")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    loader_config = {"mode": args.mode, "batch_size": 64, "seed": 42, "num_workers": 0}
    train_loader, _, _ = get_loaders(loader_config)
    counts = get_class_counts(loader_config)
    model = SpikingHeartbeatClassifier()
    initial = {k: p.detach().clone() for k, p in model.named_parameters()}
    gradient_calls = {k: 0 for k in initial}
    nonzero_gradient_calls = {k: 0 for k in initial}
    def check_gradient(name):
        def hook(gradient):
            if not torch.isfinite(gradient).all():
                raise ValueError(f"Nonfinite SNN gradient: {name}")
            gradient_calls[name] += 1
            nonzero_gradient_calls[name] += int(bool(gradient.abs().sum() > 0))
            return gradient
        return hook
    handles = [p.register_hook(check_gradient(name)) for name, p in model.named_parameters()]
    args.output_dir.mkdir(parents=True)
    config = {
        "purpose": "Full-data integration diagnostic; final epoch, not validation-selected",
        "loader_config": loader_config, "seed": 42, "epochs": args.epochs,
        "optimizer": "Adam", "lr": .001, "weight_decay": 0,
        "class_counts": counts,
        "class_weights": [sum(counts) / (2 * n) for n in counts],
        "model": {"architecture": [2, 128, 64, 2], "time_steps": 256,
                  "delta_threshold": .1, "beta": .9, "threshold": 1.,
                  "reset_mechanism": "subtract", "reset_delay": True,
                  "surrogate": "fast_sigmoid", "surrogate_slope": 25,
                  "readout": "mean raw scores", "trainable_lif_parameters": False},
        "versions": {k: importlib.metadata.version(k) for k in
                     ["torch", "numpy", "pandas", "wfdb", "snntorch"]},
        "python": platform.python_version(), "device": "cpu", "threads": 1,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {name: digest(ROOT / name) for name in
                          ["snn.py", "snn_train.py", "data.py", "train_eval.py"]},
        "validation_evaluated": False, "test_evaluated": False,
    }
    processed = ROOT / "data" / "processed" / f"v1_{args.mode}"
    config["data_sha256"] = {name: digest(processed / name) for name in
                             ["normalization.json", "manifest.csv", "windows.npz"]}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output_dir / "normalization.json").write_bytes((processed / "normalization.json").read_bytes())
    start = time.perf_counter()
    try:
        with (args.output_dir / "training.log").open("w") as log:
            with contextlib.redirect_stdout(Tee(sys.stdout, log)):
                fit(model, ProgressLoader(train_loader), counts, torch.device("cpu"),
                    checkpoint_path=args.output_dir / "last.pt", epochs=args.epochs, lr=.001)
    finally:
        for handle in handles:
            handle.remove()
    elapsed = time.perf_counter() - start
    losses = [float(v) for v in re.findall(r"train loss: ([0-9.eE+-]+)",
                                         (args.output_dir / "training.log").read_text())]
    with (args.output_dir / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_weighted_loss_printed"])
        writer.writerows(enumerate(losses, 1))
    checkpoint = torch.load(args.output_dir / "last.pt", weights_only=True)
    restored = SpikingHeartbeatClassifier()
    restored.load_state_dict(checkpoint["model_state"])
    # Index directly, without advancing the seeded training shuffle.
    fixed = torch.stack([train_loader.dataset[i]["x"] for i in range(8)])
    with torch.no_grad():
        torch.testing.assert_close(model(fixed)["logits"], restored(fixed)["logits"], rtol=0, atol=0)
    changed = [name for name, p in model.named_parameters() if not torch.equal(initial[name], p)]
    if len(changed) != len(initial) or not all(nonzero_gradient_calls.values()):
        raise AssertionError("Not all parameter tensors received nonzero gradients and updated.")
    checkpoint.update(loader_config=loader_config, model_config=config["model"],
                      checkpoint_kind="final epoch integration diagnostic",
                      normalization=json.loads((processed / "normalization.json").read_text()))
    torch.save(checkpoint, args.output_dir / "last.pt")
    evidence = {
        "purpose": config["purpose"], "train_beats": len(train_loader.dataset),
        "epochs": args.epochs, "training_seconds": elapsed,
        "printed_training_losses": losses, "finite_gradient_calls": gradient_calls,
        "nonzero_gradient_calls": nonzero_gradient_calls,
        "parameter_tensors_changed": changed, "checkpoint_reload_passed": True,
        "checkpoint_sha256": digest(args.output_dir / "last.pt"),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "validation_evaluated": False, "test_evaluated": False,
    }
    (args.output_dir / "integration.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
