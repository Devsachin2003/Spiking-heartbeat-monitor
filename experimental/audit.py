"""Reproduce the archived metrics and probe the official SNN checkpoint."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from baseline import BaselineMLP, seed_everything
from snn import SpikingHeartbeatClassifier
from data import ECGBeatDataset


def metrics(y, prediction, score):
    """Binary metrics with ties grouped for ROC-AUC and average precision."""
    counts = np.bincount(2 * y + prediction, minlength=4).reshape(2, 2)
    tn, fp, fn, tp = map(int, counts.ravel())
    normal, abnormal = tn + fp, fn + tp
    result = {
        "n": len(y), "confusion": counts.tolist(),
        "normal_recall": tn / normal if normal else None,
        "abnormal_recall": tp / abnormal if abnormal else None,
        "balanced_accuracy": (tn / normal + tp / abnormal) / 2 if normal and abnormal else None,
        "accuracy": (tn + tp) / len(y),
        "abnormal_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
    }
    order = np.argsort(-score, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    positives = np.cumsum(y[order])[ends]
    negatives = ends + 1 - positives
    result["average_precision"] = (
        float((np.diff(positives, prepend=0) * positives / (ends + 1)).sum() / abnormal)
        if abnormal else None
    )
    result["roc_auc"] = (
        float((np.diff(negatives, prepend=0) * (positives + np.r_[0, positives[:-1]])).sum()
              / (2 * normal * abnormal))
        if normal and abnormal else None
    )
    return result


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def firing_report(output):
    traces = output["traces"]
    return {
        "mean_cost": {k: v.double().mean().item() for k, v in output["stats"].items()},
        "mean_logits": output["logits"].mean(0).tolist(),
        "mean_p_abnormal": output["logits"].softmax(1)[:, 1].mean().item(),
        "hidden": {
            name: {
                "rate": values.mean().item(),
                "inactive_neurons": int((values.sum((0, 1)) == 0).sum()),
                "per_neuron_rate": values.mean((0, 1)).tolist(),
            }
            for name, values in traces.items() if name.startswith("hidden")
        },
    }


def main():
    start = perf_counter()
    seed_everything(42)
    torch.set_num_threads(1)
    root = Path("runs/experimental/00-audit")
    root.mkdir(parents=True)
    raw = Path("data/processed/v1_full")
    manifest = pd.read_csv(raw / "manifest.csv", dtype={"record_id": str})
    archived, checkpoint_info = {}, {}
    for role, model_class in (("role2", SpikingHeartbeatClassifier), ("role3", BaselineMLP)):
        folder = Path("results") / role
        checkpoint = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
        model = model_class()
        model.load_state_dict(checkpoint["model_state"], strict=True)
        checkpoint_info[role] = {"keys": list(checkpoint), "epoch": checkpoint["epoch"],
                                 "parameters": sum(p.numel() for p in model.parameters()),
                                 "sha256": digest(folder / "best.pt")}
        archived[role] = {}
        for split in ("val", "test"):
            csv = pd.read_csv(folder / split / "predictions.csv", dtype={"record_id": str})
            reference = manifest[manifest.split == split]
            assert not csv.beat_id.duplicated().any()
            assert set(csv.beat_id) == set(reference.beat_id)
            joined = csv.merge(reference[["beat_id", "label"]], validate="one_to_one")
            assert np.array_equal(joined.y_true, joined.label)
            result = metrics(joined.y_true.to_numpy(), joined.y_pred.to_numpy(),
                             joined.p_abnormal.to_numpy())
            saved = json.loads((folder / split / "metrics.json").read_text())
            assert abs(result["balanced_accuracy"] - saved["balanced_accuracy"]) < 1e-14
            archived[role][split] = result

    model = SpikingHeartbeatClassifier().cuda().eval()
    model.load_state_dict(torch.load("results/role2/best.pt", weights_only=True,
                                    map_location="cpu")["model_state"], strict=True)
    norm = json.loads(Path("results/role2/normalization.json").read_text())
    groups, rasters, probe = {}, {}, {}
    zero = torch.zeros(1, 1, 256, device="cuda")
    with np.load(raw / "windows.npz") as arrays:
        for split in ("train", "val"):
            rows = manifest[manifest.split == split]
            rng = np.random.default_rng(42)
            for label in (0, 1):
                idx = rng.choice(np.flatnonzero(rows.label.to_numpy() == label), 64, replace=False)
                dataset = ECGBeatDataset(arrays[split][idx], rows.iloc[idx].to_dict("records"),
                                         norm["mean"], norm["std"])
                name = f"{split}_{label}"
                groups[name] = dataset.x.cuda()
                probe[name] = dataset.beat_id

    for name, x in {"zero": zero, **groups}.items():
        output = model.spike_traces(x)
        with torch.no_grad():
            actual = model(x, collect_stats=True)
        torch.testing.assert_close(actual["logits"], output["logits"])
        for stat in ("input", "hidden1", "hidden2"):
            traced = output["traces"][stat]
            assert torch.equal(traced.sum((1, 2)).long(), actual["stats"][stat + "_spikes"])
            rasters[f"{name}_{stat}"] = traced[:1].cpu().numpy().astype(np.uint8)
        probe[name] = {"beat_ids": probe.get(name, []), **firing_report(output)}

    x = torch.cat([groups["train_0"][:32], groups["train_1"][:32]])
    y = torch.arange(2, device="cuda").repeat_interleave(32)
    with torch.no_grad():
        torch.testing.assert_close(model(x[:1])["logits"], model(x)["logits"][:1])
        torch.testing.assert_close(model(zero)["logits"], model.spike_traces(zero)["logits"])
    model.zero_grad()
    nn.functional.cross_entropy(model(x)["logits"], y).backward()
    gradient = {name: float(p.grad.norm()) for name, p in model.named_parameters()}
    assert all(np.isfinite(list(gradient.values())))

    benchmark = {}
    for batch_size in (64, 128, 256):
        ecg = x.repeat(batch_size // len(x), 1, 1)
        labels = y.repeat(batch_size // len(y))
        scratch = SpikingHeartbeatClassifier().cuda().train()
        opt = torch.optim.Adam(scratch.parameters(), lr=0.0003)
        timings = []
        torch.cuda.reset_peak_memory_stats()
        for step in range(5):
            torch.cuda.synchronize()
            t = perf_counter()
            opt.zero_grad()
            nn.functional.cross_entropy(scratch(ecg)["logits"], labels).backward()
            opt.step()
            torch.cuda.synchronize()
            if step:
                timings.append(perf_counter() - t)
        benchmark[str(batch_size)] = {
            "train_batch_seconds": timings, "median_seconds": float(np.median(timings)),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }

    bias = model.fc1.bias.detach()
    report = {
        "scope": "Archived CSV arithmetic only for original test, no model inference on test",
        "environment": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "device": torch.cuda.get_device_name(), "snntorch": importlib.metadata.version("snntorch")},
        "seed": 42, "archive": archived, "checkpoints": checkpoint_info,
        "data_sha256": {name: digest(raw / name) for name in ("manifest.csv", "windows.npz")},
        "normalization": norm, "probe": probe,
        "first_bias_above_0_1": int((bias > 0.1).sum()), "gradient_norms": gradient,
        "benchmark": benchmark, "seconds": perf_counter() - start,
    }
    save_json(root / "audit.json", report)
    np.savez_compressed(root / "rasters.npz", **rasters)
    print(json.dumps({**{k: v for k, v in report.items() if k != "probe"},
                      "probe": {k: v["mean_cost"] for k, v in probe.items()}}, indent=2))


if __name__ == "__main__":
    main()
