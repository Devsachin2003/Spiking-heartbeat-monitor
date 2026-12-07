"""Compare the two selected models on the same held-out heartbeat IDs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def read_predictions(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    predictions = {row["beat_id"]: row for row in rows}
    if len(predictions) != len(rows):
        raise ValueError(f"Duplicate beat IDs in {path}")
    return predictions


def write_report(path, report):
    models = report["models"]
    snn, baseline = models["snn"], models["baseline"]
    lines = [
        "# Held-out heartbeat comparison",
        "",
        f"Both validation-selected models were evaluated on the same {report['n_beats']:,} test beats.",
        "",
        "| Metric | SNN | Baseline |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("balanced_accuracy", "Balanced accuracy"), ("abnormal_recall", "Abnormal recall"),
        ("abnormal_precision", "Abnormal precision"), ("abnormal_f1", "Abnormal F1"),
    ):
        lines.append(f"| {label} | {snn['metrics'][key]:.2%} | {baseline['metrics'][key]:.2%} |")
    snn_matrix = snn["metrics"]["confusion_matrix"]
    baseline_matrix = baseline["metrics"]["confusion_matrix"]
    lines += [
        f"| False positives | {snn_matrix[0][1]:,} | {baseline_matrix[0][1]:,} |",
        f"| False negatives | {snn_matrix[1][0]:,} | {baseline_matrix[1][0]:,} |",
        f"| Trainable parameters | {snn['trainable_parameters']:,} | {baseline['trainable_parameters']:,} |",
        f"| Dense MACs per beat | {snn['mean_per_beat']['dense_macs']:,.0f} | "
        f"{baseline['mean_per_beat']['dense_macs']:,.0f} |",
        "",
        f"The SNN averaged {snn['mean_per_beat']['event_synaptic_acs']:,.0f} estimated event-driven "
        "synaptic additions per beat. A synaptic addition and a dense MAC represent different "
        "execution assumptions. The operation counts do not measure energy or runtime.",
        "",
        "The paired errors are tabulated by recording and beat annotation in "
        "`errors_by_record_and_annotation.csv`. Beats within a recording are correlated, so "
        "the number of beats alone does not establish confidence in a difference between models.",
        "",
    ]
    path.write_text("\n".join(lines))


def compare(snn, baseline, manifest, output):
    snn_rows = read_predictions(snn / "predictions.csv")
    baseline_rows = read_predictions(baseline / "predictions.csv")
    with manifest.open(newline="") as handle:
        test_rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    expected_ids = {row["beat_id"] for row in test_rows}
    if len(expected_ids) != len(test_rows) or snn_rows.keys() != expected_ids or baseline_rows.keys() != expected_ids:
        raise ValueError("Both prediction files must contain exactly the held-out manifest IDs.")

    groups = defaultdict(lambda: {"beats": 0, "normal": 0, "abnormal": 0,
                                  "snn_fp": 0, "baseline_fp": 0, "snn_fn": 0, "baseline_fn": 0})
    paired = dict.fromkeys(("both_correct", "snn_only_correct", "baseline_only_correct", "both_wrong"), 0)
    for row in test_rows:
        label = int(row["label"])
        beat_id = row["beat_id"]
        predictions = {}
        for name, rows in (("snn", snn_rows), ("baseline", baseline_rows)):
            prediction = rows[beat_id]
            if (prediction["record_id"], int(prediction["sample_index"]), int(prediction["y_true"])) != (
                row["record_id"], int(row["sample_index"]), label
            ):
                raise ValueError(f"Prediction metadata differs from the manifest for {beat_id}")
            predictions[name] = int(prediction["y_pred"])
            if predictions[name] not in (0, 1):
                raise ValueError(f"Invalid predicted label for {beat_id}")
        snn_correct = predictions["snn"] == label
        baseline_correct = predictions["baseline"] == label
        key = {
            (True, True): "both_correct", (True, False): "snn_only_correct",
            (False, True): "baseline_only_correct", (False, False): "both_wrong",
        }[snn_correct, baseline_correct]
        paired[key] += 1
        for group in (("record", row["record_id"]), ("annotation", row["symbol"])):
            counts = groups[group]
            counts["beats"] += 1
            counts["abnormal" if label else "normal"] += 1
            for name, prediction in predictions.items():
                if prediction != label:
                    counts[f"{name}_{'fn' if label else 'fp'}"] += 1

    output.mkdir(parents=True)
    with (output / "errors_by_record_and_annotation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group", "value", *next(iter(groups.values()))],
                                lineterminator="\n")
        writer.writeheader()
        for (group, value), counts in sorted(groups.items()):
            writer.writerow({"group": group, "value": value, **counts})

    report = {"n_beats": len(test_rows), "paired_outcomes": paired, "models": {}}
    for name, folder in (("snn", snn), ("baseline", baseline)):
        metrics = read_json(folder / "metrics.json")
        cost = read_json(folder / "cost.json")
        if metrics["split"] != "test" or cost["split"] != "test" or (
            metrics["n_beats"] != len(test_rows) or cost["n_beats"] != len(test_rows)
        ):
            raise ValueError(f"{name} metrics and cost must match the full held-out split.")
        report["models"][name] = {
            "metrics": {key: metrics[key] for key in ("balanced_accuracy", "abnormal_recall",
                        "abnormal_precision", "abnormal_f1", "confusion_matrix")},
            "trainable_parameters": cost["trainable_parameters"],
            "mean_per_beat": cost["mean_per_beat"],
            "additional_overhead_per_beat": cost["additional_overhead_per_beat"],
        }
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_report(output / "comparison.md", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snn", type=Path, default=Path("runs/snn_final/selected/evaluation/test"))
    parser.add_argument("--baseline", type=Path, default=Path("results/role3/test"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/v1_full/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/snn_final/comparison"))
    args = parser.parse_args()
    compare(args.snn, args.baseline, args.manifest, args.output_dir)
