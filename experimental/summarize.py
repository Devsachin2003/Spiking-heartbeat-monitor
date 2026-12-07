"""Summarize matched ECG development runs and plot their balanced accuracy."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import metrics, save_json
from .run import RUNS, append_log
from .data import patient_groups

METRICS = ("balanced_accuracy", "normal_recall", "abnormal_recall", "roc_auc",
           "average_precision", "abnormal_f1")
LABELS = {
    "ann": "ANN", "ann_rr": "ANN + rhythm", "snn": "SNN", "snn_no_bias": "SNN without hidden bias",
    "snn_zero_bias": "SNN with zero-initialized bias", "snn_analog": "SNN with signed current",
    "snn_rr": "SNN + rhythm", "snn_bins": "SNN with four time bins",
    "snn_residual": "SNN with residual delta",
    "snn_bins_unordered": "SNN with unordered bin rates",
}


def scores(frame):
    return metrics(frame.y_true.to_numpy(), frame.y_pred.to_numpy(), frame.p_abnormal.to_numpy())


def patient_interval(control, candidate, seed=31415, replicates=2000):
    """Paired percentile interval conditional on the trained models and folds."""
    key = ["fold", "record_id", "beat_id", "y_true"]
    paired = control.merge(candidate, on=key, suffixes=("_control", "_variant"), validate="one_to_one")
    if len(paired) != len(control) or len(paired) != len(candidate):
        raise ValueError("Comparison requires matching evaluation beats.")
    groups = patient_groups()
    paired["patient"] = [str(groups.get(rec, (rec,))) for rec in paired.record_id]
    counts = []
    for _, fold in paired.groupby("fold"):
        units = []
        for _, patient in fold.groupby("patient"):
            y = patient.y_true.to_numpy()
            units.append(np.stack([
                np.bincount(2 * y + patient.y_pred_variant.to_numpy(), minlength=4),
                np.bincount(2 * y + patient.y_pred_control.to_numpy(), minlength=4),
            ]))
        counts.append(np.stack(units))
    generator = np.random.default_rng(seed)
    total = sum(
        fold[generator.integers(len(fold), size=(replicates, len(fold)))].sum(1)
        for fold in counts
    )
    actual = sum(fold.sum(axis=0) for fold in counts)
    valid = (total[:, 0, :2].sum(1) > 0) & (total[:, 0, 2:].sum(1) > 0)
    total = total[valid]
    intervals = {}
    for name, pos, neg in (("normal_recall", 0, 1), ("abnormal_recall", 3, 2)):
        difference = total[:, 0, pos] / (total[:, 0, pos] + total[:, 0, neg]) - (
            total[:, 1, pos] / (total[:, 1, pos] + total[:, 1, neg]))
        actual_difference = actual[0, pos] / (actual[0, pos] + actual[0, neg]) - (
            actual[1, pos] / (actual[1, pos] + actual[1, neg]))
        intervals[name] = (actual_difference, difference)
    a, b = intervals["normal_recall"], intervals["abnormal_recall"]
    intervals["balanced_accuracy"] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return {name: {"delta": float(point), "interval_95": np.quantile(draws, [.025, .975]).tolist()}
            for name, (point, draws) in intervals.items()}


def plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    seeds = sorted(summary, key=int)
    names = sorted(set().union(*(set(models) for models in summary.values())), reverse=True)
    names.sort(key=lambda name: np.mean([
        models[name]["mean_across_folds"]["balanced_accuracy"]
        for models in summary.values() if name in models
    ]))
    fig, axes = plt.subplots(1, len(seeds), figsize=(6 * len(seeds) + 1, 5.0), squeeze=False,
                             sharey=True)
    blue, orange = "#1c5278", "#b54d24"
    for ax, seed in zip(axes.flat, seeds, strict=True):
        models = summary[seed]
        for i, name in enumerate(names):
            if name not in models:
                continue
            entry = models[name]
            folds = [100 * f["balanced_accuracy"] for f in entry["folds"].values()]
            color = orange if name.startswith("ann") else blue
            ax.hlines(i, min(folds), max(folds), color=color, linewidth=2)
            ax.scatter(folds, [i] * len(folds), facecolors="white", edgecolors=color, zorder=3)
            ax.scatter(100 * entry["mean_across_folds"]["balanced_accuracy"], i, color=color,
                       marker="D", zorder=4, s=32)
        ax.set_yticks(range(len(names)), [LABELS.get(name, name) for name in names])
        ax.set_ylim(-.45, len(names) - .55)
        ax.set_title(f"Seed {seed}")
        ax.set_xlim(0, 100)
        ax.axvline(50, color="#737373", linestyle="--", linewidth=1)
        ax.grid(axis="x", color="#e0e4e7")
        ax.set_axisbelow(True)
        ax.set_xlabel("Balanced accuracy (%)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Patient-grouped ECG development results", fontweight="bold")
    fig.legend(handles=[
        Line2D([], [], marker="o", color="#3c4247", markerfacecolor="white", linestyle="none", label="Fold"),
        Line2D([], [], marker="D", color="#3c4247", linestyle="none", label="Fold mean"),
        Line2D([], [], color="#737373", linestyle="--", label="Always-normal baseline"),
    ], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(output / "balanced_accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_checkpoint_activity(output):
    import matplotlib.pyplot as plt

    audit = RUNS / "00-audit"
    if not (audit / "audit.json").is_file():
        return
    probe = json.loads((audit / "audit.json").read_text(encoding="utf-8"))["probe"]
    groups = ("zero", "train_0", "train_1", "val_0", "val_1")
    names = ("Zero input", "Train normal", "Train abnormal", "Val. normal", "Val. abnormal")
    colors = ("#1c5278", "#b54d24")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    index = np.arange(len(groups))
    for i in (1, 2):
        rates = [100 * probe[g]["hidden"][f"hidden{i}"]["rate"] for g in groups]
        axes[0].bar(index + (i - 1.5) * .36, rates, .36, label=f"Hidden layer {i}", color=colors[i - 1])
    axes[0].set_xticks(index, names, rotation=25, ha="right")
    axes[0].set_ylabel("Mean firing (% of neuron steps)")
    axes[0].legend(frameon=False)
    with np.load(audit / "rasters.npz") as rasters:
        for i in (1, 2):
            layer = rasters[f"zero_hidden{i}"][0]
            t, unit = np.nonzero(layer)
            offset = 128 if i == 2 else 0
            axes[1].scatter(t / 360 * 1000, unit + 1 + offset, s=2, color=colors[i - 1],
                            rasterized=True)
    axes[1].set_ylabel("Hidden unit")
    axes[1].set_xlabel("Time within zero-input beat window (ms)")
    axes[1].set_ylim(0, 193)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Input-independent firing in the official SNN checkpoint", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output / "checkpoint_activity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--output", default="summary")
    args = parser.parse_args()
    if any(Path(name).name != name or name in {"", ".", ".."} for name in [args.output, *args.run_ids]):
        parser.error("Supply run directory names inside runs/experimental.")
    output = RUNS / args.output
    output.mkdir(parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str((output / ".mplconfig").resolve()))
    frames, entries = {}, {}
    for run in args.run_ids:
        for config in sorted((RUNS / run).glob("*/config.json")):
            cfg = json.loads(config.read_text(encoding="utf-8"))
            if cfg["smoke"]:
                raise ValueError("Use full development runs.")
            seed, variant, fold = str(cfg["seed"]), cfg["variant"], str(cfg["fold"])
            key = (seed, variant)
            entry = entries.setdefault(key, {})
            if fold in entry:
                raise ValueError(f"Duplicate seed, variant and fold: {key}, {fold}")
            result = json.loads((config.parent / "metrics.json").read_text(encoding="utf-8"))
            frame = pd.read_csv(config.parent / "predictions.csv")
            entry[fold] = {**{name: result[name] for name in METRICS},
                           "epoch": result["selected_epoch"], "parameters": result["parameters"],
                           "seconds": result["seconds"], "run": run}
            frames.setdefault(key, []).append(frame.assign(fold=int(fold)))
    if not entries:
        raise ValueError("No completed experiments found.")
    pooled = {key: pd.concat(parts, ignore_index=True) for key, parts in frames.items()}
    summary = {}
    for (seed, variant), folds in entries.items():
        result = pooled[(seed, variant)]
        if result.beat_id.duplicated().any():
            raise ValueError("Each validation beat may occur only once per variant and seed.")
        aggregate = {
            "folds": folds,
            "mean_across_folds": {m: float(np.mean([f[m] for f in folds.values()])) for m in METRICS},
            "sample_sd_across_folds": {m: float(np.std([f[m] for f in folds.values()], ddof=1))
                                       if len(folds) > 1 else None for m in METRICS},
            "pooled": scores(result),
            "pooled_subtypes": {symbol: {"n": len(g), "recall": float((g.y_true == g.y_pred).mean())}
                                for symbol, g in result.groupby("symbol")},
        }
        control_model = "ann" if variant.startswith("ann") else "snn"
        control = pooled.get((seed, control_model))
        if variant != control_model and control is not None:
            matched = control[control.fold.isin(result.fold)]
            if set(matched.fold) == set(result.fold):
                aggregate["matched_control"] = control_model
                aggregate["matched_patient_bootstrap"] = patient_interval(matched, result)
        summary.setdefault(seed, {})[variant] = aggregate
    save_json(output / "summary.json", summary)
    plot(summary, output)
    plot_checkpoint_activity(output)
    append_log([f"## Development aggregation",
                f"- Runs: {', '.join(args.run_ids)}. Results and plot: `{output.as_posix()}`.",
                "- Paired patient bootstrap uses 2,000 within-fold resamples and seed 31415."
                " Intervals are conditional on fixed models and epochs."])
    print(output / "summary.json")


if __name__ == "__main__":
    main()
