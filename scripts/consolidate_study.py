"""Package Phase 8 development evidence from a preserved experimental runs tree."""

import argparse
from contextlib import contextmanager
import csv
import gzip
import io
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np
import pandas as pd

from src.artifacts import digest, frozen_config_digest, save_json
from src.evaluation import metrics

ROOT = Path(__file__).resolve().parents[1]
OPTIMIZED = "configs/experimental_optimized_candidates.json"
EFFICIENT = "configs/experimental_efficiency_candidate.json"
FULL_FITS = {
    "optimized_ann": ("optimized-dev-fit", "ann", OPTIMIZED),
    "accuracy_snn": ("optimized-dev-fit", "snn_bins", OPTIMIZED),
    "efficiency_snn": ("p8-efficiency-dev-fit", "snn_bins", EFFICIENT),
}
EVIDENCE = (
    "frozen-summary/summary.json", "optimization-summary/rhythm-subtype-diagnostic.json",
    "optimization-summary/efficiency.json", "optimization-summary/combined-bootstrap.json",
    "optimization-summary/temporal-bootstrap.json", "phase8/paired_bootstrap.json",
    "phase8/profiles.json", "phase8/protected-artifacts.json",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def gzip_text(path):
    with path.open("xb") as binary, gzip.GzipFile(fileobj=binary, mode="wb", mtime=0) as packed:
        with io.TextIOWrapper(packed, encoding="utf-8", newline="") as text:
            yield text


def original_runs():
    return [f"frozen-seed{seed}-fold{fold}" for seed in (42, 43) for fold in range(3)]


def selected_cells(source):
    optimized = read(ROOT / OPTIMIZED)["selected_run_ids"]
    efficient = read(ROOT / EFFICIENT)["selected_run_ids"]
    compact = read(source / "optimization-summary/final-refined.json")["compact"]
    runs = {
        "original_ann": (original_runs(), "ann"),
        "optimized_ann": (optimized["ann"], "ann"),
        "original_snn": (original_runs(), "snn"),
        "accuracy_snn": (optimized["snn_bins"], "snn_bins"),
        "compact_snn": ([cell["run"] for cell in compact], "snn_bins"),
        "efficiency_snn": (efficient["snn_bins"], "snn_bins"),
    }
    return {name: [f"{run}/{variant}" for run in ids] for name, (ids, variant) in runs.items()}


def copy_checked(source, target, expected):
    if digest(source) != expected:
        raise ValueError(f"Unexpected source hash for {source}")
    shutil.copyfile(source, target)
    if digest(target) != expected:
        raise ValueError(f"Copy verification failed for {target}")


def package_fits(source, destination):
    manifest = {}
    for name, (run, variant, recipe) in FULL_FITS.items():
        fit = read(source / run / "fit.json")
        path = source / run / variant
        entry = fit["models"][variant]
        recipe_hash = frozen_config_digest(ROOT / recipe)
        config = read(path / "config.json")
        if recipe_hash != fit["recipe_sha256"] or config["recipe_sha256"] != recipe_hash:
            raise ValueError(f"Inconsistent recipe for {name}")
        checkpoint = f"{name}.pt"
        copy_checked(path / entry["checkpoint"], destination / checkpoint, entry["checkpoint_sha256"])
        manifest[name] = {
            **entry, "checkpoint": checkpoint, "recipe": recipe, "recipe_sha256": recipe_hash,
            "source": f"runs/experimental/{run}/{variant}", "config": config,
            "config_sha256": digest(path / "config.json"), "fit_sha256": digest(source / run / "fit.json"),
        }
    save_json(destination / "manifest.json", manifest)


def export_predictions(output, source, cells, trials, protocol):
    columns = ("run", "seed", "fold", "beat_id", "record_id", "sample_index", "symbol",
               "y_true", "y_pred", "p_abnormal")
    with gzip_text(output) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for cell in cells:
            trial = trials[cell]
            config = trial["config"]
            path = source / cell / "predictions.csv"
            frame = pd.read_csv(path, dtype={"p_abnormal": str})
            fold, seed = config["fold"], config["seed"]
            y = frame.y_true.to_numpy()
            prediction = frame.y_pred.to_numpy()
            score = frame.p_abnormal.to_numpy(dtype=np.float32)
            recalculated = metrics(y, prediction, score)
            for key, value in recalculated.items():
                expected = trial["metrics"][key]
                matches = (np.isclose(value, expected, rtol=0, atol=1e-12)
                           if isinstance(value, float) else value == expected)
                if not matches:
                    raise ValueError(f"{cell} {key}: {value} != {expected}")
            if (frame.beat_id.duplicated().any()
                    or set(frame.record_id) != set(protocol["validation_records"][fold])):
                raise ValueError(f"Inconsistent validation membership in {cell}")
            for row in frame.to_dict(orient="records"):
                record, sample = map(int, row["beat_id"].split(":"))
                if row["record_id"] != record:
                    raise ValueError(f"Invalid beat ID in {cell}")
                writer.writerow({**row, "sample_index": sample, "run": cell, "seed": seed, "fold": fold})


def consolidate(source, destination, model_dir):
    for path in (destination, model_dir):
        path.mkdir(parents=True)
    for name in ("predictions", "checkpoints", "analyses", "figures"):
        (destination / name).mkdir()
    package_fits(source, model_dir)
    protocol_path = ROOT / "configs/experimental_development_v1.json"
    protocol = read(protocol_path)
    locked = set(protocol["locked_test_records"])
    protocol_hash = frozen_config_digest(protocol_path)
    trials = {}
    for path in sorted(source.glob("*/*/metrics.json")):
        cell = path.parent.relative_to(source).as_posix()
        config_path = path.with_name("config.json")
        config = read(config_path)
        if config["smoke"]:
            continue
        pred_path = path.with_name("predictions.csv")
        result = read(path)
        if locked & {int(r) for r in result["per_record"]}:
            raise ValueError(f"Unexpected locked-test predictions in {cell}")
        match = config.get("protocol", {})
        scope = ("frozen development" if match and match["sha256"] == protocol_hash
                 else "preliminary screening")
        trials[cell] = {
            "source": f"runs/experimental/{cell}", "scope": scope, "config": config, "metrics": result,
            "source_hashes": {p.name: digest(p) for p in (config_path, path, pred_path)},
        }
    with gzip_text(destination / "trials.json.gz") as handle:
        json.dump(trials, handle, indent=2, allow_nan=False)
    summary = {}
    for name, cells in selected_cells(source).items():
        pair_ids = {(trials[cell]["config"]["seed"], trials[cell]["config"]["fold"]) for cell in cells}
        if pair_ids != {(seed, fold) for seed in (42, 43) for fold in range(3)}:
            raise ValueError(f"Incomplete paired evaluation for {name}")
        export_predictions(destination / f"predictions/{name}.csv.gz", source, cells, trials, protocol)
        rows = []
        for cell in cells:
            trial = trials[cell]
            row = {key: trial["config"][key] for key in ("seed", "fold")}
            row.update({key: trial["metrics"][key] for key in
                        ("balanced_accuracy", "normal_recall", "abnormal_recall", "abnormal_f1",
                         "roc_auc", "average_precision", "parameters")})
            row["source"] = cell
            if name != "compact_snn":
                original = source / cell / "best.pt"
                checkpoint = f"checkpoints/{name}-s{row['seed']}-f{row['fold']}.pt"
                row.update(checkpoint=checkpoint, checkpoint_sha256=digest(original))
                copy_checked(original, destination / checkpoint, row["checkpoint_sha256"])
            rows.append(row)
        summary[name] = {
            "folds": rows,
            "mean": {key: mean(row[key] for row in rows) for key in
                     ("balanced_accuracy", "normal_recall", "abnormal_recall", "abnormal_f1",
                      "roc_auc", "average_precision", "parameters")},
        }
    save_json(destination / "comparison.json", summary)
    archive_sources = {}
    for name in EVIDENCE:
        source_path = source / name
        target = destination / "analyses" / source_path.name
        copy_checked(source_path, target, digest(source_path))
        archive_sources[target.relative_to(destination).as_posix()] = f"runs/experimental/{name}"
    for name in ("phase8/accuracy_efficiency.png", "phase8/computational_reductions.png",
                 "frozen-summary/checkpoint_activity.png", "frozen-summary/balanced_accuracy.png",
                 "optimization-summary/optimization_comparison.png"):
        source_path = source / name
        target = destination / "figures" / source_path.name
        copy_checked(source_path, target, digest(source_path))
        archive_sources[target.relative_to(destination).as_posix()] = f"runs/experimental/{name}"
    save_json(destination / "source-index.json", archive_sources)
    print(f"Packaged {len(trials)} development trial cells and {len(summary)} paired prediction tables.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    consolidate(args.source, args.results / "study", args.results / "models")


if __name__ == "__main__":
    main()
