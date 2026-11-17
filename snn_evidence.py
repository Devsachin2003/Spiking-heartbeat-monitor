"""Training-only spike figures and statistics for a saved SNN checkpoint."""

import argparse
import csv
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data import get_datasets
from snn import SpikingHeartbeatClassifier


@torch.no_grad()
def write_evidence(model, dataset, output_dir, *, max_beats=512):
    """Deterministically sample training beats without consuming runner RNGs."""
    if max_beats < 2:
        raise ValueError("Use at least two diagnostic beats.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir.resolve() / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(dataset), generator=generator)[:max_beats].tolist()
    diagnostic_loader = DataLoader(Subset(dataset, indices), batch_size=64,
                                   shuffle=False, generator=generator)
    rows = []
    for batch in diagnostic_loader:
        result = model(batch["x"].to(device), collect_stats=True)
        for i, beat_id in enumerate(batch["beat_id"]):
            rows.append({"beat_id": beat_id, "record_id": batch["record_id"][i],
                         "sample_index": int(batch["sample_index"][i]),
                         "y_true": int(batch["y"][i]),
                         **{k: int(v[i]) for k, v in result["stats"].items()}})
    with (output_dir / "training_spike_stats.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stat_keys = list(result["stats"])
    summary = {
        "scope": "Deterministic training-only diagnostic subset; not held-out results",
        "beats": len(rows), "sampling_seed": 42,
        "class_counts": [sum(r["y_true"] == label for r in rows) for label in (0, 1)],
        "mean_per_beat": {k: sum(r[k] for r in rows) / len(rows) for k in stat_keys},
        "readout_extra_additions_per_beat": 510,
        "readout_extra_divisions_per_beat": 2,
        "figures": [],
    }
    summary["hidden1_firing_fraction"] = summary["mean_per_beat"]["hidden1_spikes"] / (256 * 128)
    summary["hidden2_firing_fraction"] = summary["mean_per_beat"]["hidden2_spikes"] / (256 * 64)
    times = (torch.arange(256) - 90).numpy() / 360 * 1000
    example_ids = []
    for label, class_name in enumerate(("normal", "abnormal")):
        candidates = (dataset.y == label).nonzero().flatten()
        if not len(candidates):
            continue
        example = dataset[int(candidates[0])]
        trace = model.spike_traces(example["x"].unsqueeze(0).to(device))["traces"]
        fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1, 2, 2]}, layout="constrained")
        axes[0].plot(times, example["x"][0].numpy(), color="#154c79", linewidth=1.5)
        axes[0].set_ylabel("Normalized ECG")
        axes[0].set_title(f"Training diagnostic: {class_name} beat {example['beat_id']}", loc="left")
        for channel, color in enumerate(("#188455", "#bf4a3a")):
            event_times = times[trace["input"][0, :, channel].cpu().bool().numpy()]
            axes[1].vlines(event_times, channel - .3, channel + .3, color=color)
        axes[1].set_yticks([0, 1], ["Rising", "Falling"])
        axes[1].set_ylim(-.6, 1.6)
        for ax, layer, count in zip(axes[2:], ("hidden1", "hidden2"), (128, 64)):
            steps, neurons = trace[layer][0].cpu().nonzero(as_tuple=True)
            ax.scatter(times[steps.numpy()], neurons.numpy(), s=2, color="#154c79", rasterized=True)
            ax.set_ylabel(f"{layer}\nneuron index")
            ax.set_ylim(-1, count)
        for ax in axes:
            ax.axvline(0, linestyle=":", linewidth=.8, color="0.5")
            ax.spines[["top", "right"]].set_visible(False)
        axes[-1].set_xlabel("Time relative to annotation (ms)")
        filename = f"spikes_{class_name}.png"
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)
        summary["figures"].append(filename)
        example_ids.append(example["beat_id"])

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, key, title in zip(axes, ("input_spikes", "hidden1_spikes", "hidden2_spikes"),
                              ("Encoder events", "Hidden layer 1 spikes", "Hidden layer 2 spikes")):
        ax.hist([r[key] for r in rows], bins=20, color="#154c79", edgecolor="white")
        ax.set_title(title)
        ax.set_xlabel("Count per beat")
        ax.set_ylabel("Training beats")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Training-only activity diagnostics ({len(rows)} beats)")
    fig.savefig(output_dir / "spike_distributions.png", dpi=160)
    plt.close(fig)
    summary["figures"].append("spike_distributions.png")
    summary["example_beat_ids"] = example_ids
    (output_dir / "spike_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=["sample", "full"], default="full")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-beats", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = SpikingHeartbeatClassifier()
    model.load_state_dict(checkpoint["model_state"])
    if checkpoint.get("loader_config", {}).get("mode") != args.mode:
        raise ValueError("Evidence mode must match the checkpoint's normalization mode.")
    summary = write_evidence(model, get_datasets({"mode": args.mode})["train"],
                             args.output_dir, max_beats=args.max_beats)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
