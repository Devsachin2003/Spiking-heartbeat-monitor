"""Audit, profile, report and fit the selected efficiency recipe."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

import numpy as np
import pandas as pd
import torch

from baseline import count_trainable_parameters
from .audit import digest, save_json
from .models import build_model, encode, forward_logits
from .phase8 import HANDOFF, MODEL, REPORT, ROOT, Phase8, mean
from .protocol import PROTOCOL_PATH
from .run import RUNS, append_log
from .settings import read_settings
from .summarize import patient_interval

EFFICIENCY_RECIPE = Path("configs/experimental_efficiency_candidate.json")
FIT = RUNS / "p8-efficiency-dev-fit"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_exports(manifest):
    snapshot = load(ROOT / "protected-artifacts.json")
    for path, checksum in snapshot.items():
        if digest(Path(path)) != checksum:
            raise ValueError(f"Protected artifact changed: {path}")
    protocol = load(PROTOCOL_PATH)
    checked, beats = 0, 0
    for table in RUNS.glob("p8-*/snn_bins/predictions.csv"):
        cfg = load(table.parent / "config.json")
        metrics = load(table.parent / "metrics.json")
        preds = pd.read_csv(table)
        val = protocol["folds"][cfg["fold"]]["val"]["records"]
        candidates = manifest[manifest.record_id.isin(val)]
        if preds.beat_id.duplicated().any() or not set(preds.beat_id) <= set(candidates.index):
            raise ValueError(f"Unexpected patients or beats: {table}")
        if not cfg["smoke"] and set(preds.beat_id) != set(candidates.index):
            raise ValueError(f"Incomplete validation fold: {table}")
        if cfg["protocol"]["sha256"] != digest(PROTOCOL_PATH) or set(cfg["split"]["train"]["records"]) & set(val):
            raise ValueError(f"Unexpected split or cohort: {table}")
        np.testing.assert_array_equal(candidates.loc[preds.beat_id, "label"], preds.y_true)
        np.testing.assert_array_equal(candidates.loc[preds.beat_id, "symbol"], preds.symbol)
        correct = (preds.y_true == preds.y_pred).groupby(preds.y_true).mean()
        np.testing.assert_allclose([correct[0], correct[1], correct.mean()],
                                   [metrics["normal_recall"], metrics["abnormal_recall"],
                                    metrics["balanced_accuracy"]])
        if metrics["selected_epoch"] != cfg["epochs"]:
            raise ValueError(f"Verification requires the fixed final epoch: {table}")
        checked += 1
        beats += len(preds)
    return checked, beats, len(snapshot)


def fit_candidate(study, state):
    name = state.get("selected")
    if not name:
        return None
    recipe = {
        "protocol_sha256": digest(PROTOCOL_PATH), "training_cohort": "official train plus validation",
        "epochs": 5, "batch_size": 1024, "seed": 42, "decision": "logit argmax, abnormal if p > 0.5",
        "settings": {MODEL: load(ROOT / "settings" / f"p8-{name}-s42-f0.json")[MODEL]},
        "lr": {MODEL: .0003}, "selected_run_ids": {MODEL: [c["run"] for c in state["verification"][name]]},
    }
    if EFFICIENCY_RECIPE.exists() and load(EFFICIENCY_RECIPE) != recipe:
        raise ValueError("The saved recipe differs from the verified candidate.")
    save_json(EFFICIENCY_RECIPE, recipe)
    if not FIT.exists():
        if time() + 5 * 60 >= study.deadline:
            return None
        subprocess.run([sys.executable, "-B", "-u", "-m", "experimental.release", "fit", FIT.name,
                        "--recipe", str(EFFICIENCY_RECIPE)], check=True)
    record = load(FIT / "fit.json")
    metadata = load(FIT / MODEL / "config.json")
    cohort = set(sum((f["val"]["records"] for f in load(PROTOCOL_PATH)["folds"]), []))
    assert set(metadata["fit_records"]) == cohort
    assert sum(metadata["training_counts"]) == 80455
    assert record["recipe_sha256"] == digest(EFFICIENCY_RECIPE)
    artifact = record["models"][MODEL]
    weight_path = FIT / MODEL / artifact["checkpoint"]
    assert artifact["checkpoint_sha256"] == digest(weight_path)
    settings = read_settings(FIT / "settings.json", [MODEL])[MODEL]
    model = build_model(MODEL, settings.model).eval()
    state = torch.load(weight_path, weights_only=True, map_location="cpu")
    model.load_state_dict(state["model_state"], strict=True)
    with torch.no_grad():
        logits = forward_logits(model, encode(torch.zeros(2, 1, 256), MODEL, settings.model))
    assert logits.shape == (2, 2) and logits.isfinite().all()
    assert count_trainable_parameters(model) == artifact["parameters"] and state["epoch"] == 5
    return artifact


def bootstrap(rows, accuracy):
    results = {}
    for seed in (42, 43):
        tables = [pd.concat([
            pd.read_csv(RUNS / row["run"] / row["model"] / "predictions.csv").assign(fold=row["fold"])
            for row in cells if row["seed"] == seed
        ], ignore_index=True) for cells in (accuracy, rows)]
        results[str(seed)] = patient_interval(*tables)
    return results


def plot(comparisons, profiles, selected):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    short = {
        "Original ANN": "Original ANN", "Optimized ANN": "Optimized ANN", "Original SNN": "Original SNN",
        "Accuracy-focused SNN": "Accuracy SNN", "Previous compact SNN": "Previous compact",
    }
    colors = {"Original ANN": "#b2a17c", "Optimized ANN": "#a45227", "Original SNN": "#9ca8ae",
              "Accuracy-focused SNN": "#255e7e", "Previous compact SNN": "#73778b", selected: "#14704d"}
    for label, rows in comparisons.items():
        profile = profiles[label]
        ba = 100 * mean(rows, "balanced_accuracy")
        latency = profile["timings"]["1"]["end_to_end"]["median_ms"]
        color = colors.get(label, "#5b7080")
        marker = "D" if label == selected else "o"
        for ax, value in zip(axes, (mean(rows, "dense_macs"), latency), strict=True):
            ax.scatter(value, ba, s=50, marker=marker, color=color, label=short.get(label, "Efficiency SNN"))
    for ax, title in zip(axes, ("Dense MACs per beat", "Batch-1 end-to-end median (ms)"), strict=True):
        ax.set_xscale("log")
        ax.set_xlabel(title)
        ax.set_ylabel("Mean fold balanced accuracy (%)")
        ax.grid(alpha=.23)
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=3)
    fig.tight_layout(rect=(0, .16, 1, 1))
    fig.savefig(ROOT / "accuracy_efficiency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    def measures(name):
        profile = profiles[name]
        activity = profile["activity"]
        cost = activity["analytical_cost"]
        return np.array([
            cost["dense_macs"], cost["binary_input_synaptic_acs"] + cost["binary_hidden1_synaptic_acs"],
            cost["neuron_updates"], sum(activity["zero"][k] for k in ("hidden1_spikes", "hidden2_spikes")),
            profile["timings"]["1"]["end_to_end"]["median_ms"],
        ])

    reference = measures("Accuracy-focused SNN")
    candidates = [("Previous compact SNN", "Previous compact")]
    if selected:
        candidates.append((selected, f"Efficiency SNN ({selected})"))
    else:
        candidates.append(("half-mid", "128 steps, screened"))
        if "intermediate" in profiles:
            candidates.append(("intermediate", "192 steps, screened"))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(reference))
    width = .25
    for i, (name, label) in enumerate(candidates):
        values = 100 * (1 - measures(name) / reference)
        ax.bar(x + (i - (len(candidates)-1)/2) * width, values, width, label=label,
               color=("#748499", "#14704d", "#b86a34")[i])
    ax.axhline(0, color="#60686a", linewidth=1)
    ax.set_xticks(x, ["Dense MACs", "Hidden event adds", "Neuron updates",
                      "Zero-input spikes", "Batch-1 latency"])
    ax.set_ylabel("Reduction relative to accuracy SNN (%)")
    ax.set_title("Computational reductions on a common development cohort")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "computational_reductions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def report(study, state, measured, fit_info, audit):
    selected = state.get("selected")
    comparisons = dict(study.references)
    if selected:
        comparisons[selected] = state["verification"][selected]
    profiles = measured["profiles"]
    if selected:
        intervals = bootstrap(comparisons[selected], study.accuracy)
        save_json(ROOT / "paired_bootstrap.json", intervals)
    else:
        intervals = {}
    plot(comparisons, profiles, selected)
    base = REPORT.read_text(encoding="utf-8").split("## Final comparison and inference audit", 1)[0].rstrip()
    lines = [
        "", "", "## Final comparison and inference audit", "",
        "All rows summarize six matched frozen development cells. BA, normal recall, abnormal recall, A recall "
        "and F1 are means over folds and seeds. Original ANN and SNN rows use the original architectures "
        "retrained on the same frozen folds. Dense projection MACs and neuron steps are analytical. Event "
        "additions count only the two binary-input hidden projections. The common development inference "
        "path applies the linear classifier after aggregating each bin. The one-bin original SNN uses "
        "H2 × 2 readout MACs and each four-bin candidate uses 4 × H2 × 2, once per beat. "
        "The historical submission SNN counted a readout at every step. Rates use the actual number of "
        "SNN steps. Zero-input firing is measured with a zero event sequence. No arithmetic-energy "
        "coefficients are applied.", "",
        "| Model | BA | Normal recall | Abnormal recall | A recall | F1 | Parameters | Steps | Neuron updates | Dense MACs | Event adds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, rows in comparisons.items():
        quality = " | ".join(f"{100*mean(rows, key):.2f}%" for key in
                            ("balanced_accuracy", "normal_recall", "abnormal_recall", "A_recall", "abnormal_f1"))
        additions = f"{mean(rows, 'event_adds'):,.0f}" if rows[0]["event_adds"] is not None else "—"
        label = f"Efficiency SNN ({name})" if name == selected else name
        lines.append(f"| {label} | {quality} | {rows[0]['parameters']:,} | {rows[0]['steps']} | {rows[0]['updates']:,} | "
                     f"{rows[0]['dense_macs']:,} | {additions} |")
    if selected:
        lines.extend(["", "### Matched seed-level scores", "",
                      "| Model | Seed | BA | Normal recall | Abnormal recall | A recall |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for name in ("Optimized ANN", "Accuracy-focused SNN", selected):
            for seed in (42, 43):
                cohort = [row for row in comparisons[name] if row["seed"] == seed]
                stats = " | ".join(f"{100*mean(cohort,key):.2f}%" for key in
                                  ("balanced_accuracy","normal_recall","abnormal_recall","A_recall"))
                lines.append(f"| {name} | {seed} | {stats} |")
    lines.extend(["", "### Common-cohort activity", "",
                  "A seeded common sample of 64 normal and 64 abnormal fold-0 beats was passed through saved "
                  "seed-42, fold-0 checkpoints. Event counts and hidden firing rates below use this same sample. The reduction figure also uses this sample, while the "
                  "final table averages event counts over full validation folds.",
                  "",
                  "| Model | Input events | H1 / H2 mean spikes | H1 / H2 rate (%) | H1 / H2 zero-input spikes |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name in comparisons:
        act = profiles[name]["activity"]
        h = act.get("class_activity", {}).get("all")
        label = f"Efficiency SNN ({name})" if name == selected else name
        if h is None:
            lines.append(f"| {label} | — | — | — | — |")
            continue
        layers = [h[f"hidden{i}"] for i in (1, 2)]
        counts = " / ".join(f"{row['mean_spikes_per_beat']:.0f}" for row in layers)
        rate = " / ".join(f"{100*np.mean(row['per_neuron_rate']):.2f}" for row in layers)
        zero = " / ".join(str(act["zero"][f"hidden{i}_spikes"]) for i in (1, 2))
        lines.append(f"| {label} | {h['input_nonzero_steps_per_beat']:.1f} | {counts} | {rate} | {zero} |")

    lines.extend(["", "### Inference latency, throughput and allocation", "",
                  f"Device: {measured['device']}. Synchronized wall times use two warmups and seven repetitions. "
                  "End-to-end includes CPU filtering and scaling, host-to-device transfer, device encoding, "
                  "classifier and returning logits to the host. The pre-encoded timing includes only the classifier. "
                  "Throughput is batch size divided by median batch latency. Memory is incremental peak PyTorch "
                  "allocation during the batch-128 path. Model state and CUDA context also occupy memory, and "
                  "allocated bytes exclude the CUDA context and cached unallocated blocks. Throughput reflects "
                  "this eager dense software path, including its dispatch overhead.", "",
                  "| Model | Preprocess / encode batch-1 ms | Forward batch-1 ms | E2E batch-1 ms | E2E batch-128 ms | E2E beats/s at 128 | Batch-128 peak extra MiB |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name in comparisons:
        one, batch = (profiles[name]["timings"][size] for size in ("1", "128"))
        enc = one.get("device_encoding", {}).get("median_ms")
        enc_str = f"{enc:.2f}" if enc is not None else "—"
        end = batch["end_to_end"]
        label = f"Efficiency SNN ({name})" if name == selected else name
        lines.append(f"| {label} | {one['cpu_preprocessing']['median_ms']:.2f} / {enc_str} | "
                     f"{one['pre_encoded_forward']['median_ms']:.2f} | {one['end_to_end']['median_ms']:.2f} | "
                     f"{end['median_ms']:.2f} | {end['beats_per_second']:.1f} | "
                     f"{end['peak_incremental_bytes'] / 2**20:.2f} |")
    lines.extend(["", "![Accuracy, dense work and measured inference latency](../runs/experimental/phase8/accuracy_efficiency.png)",
                  "", "![Computational reductions relative to the accuracy SNN](../runs/experimental/phase8/computational_reductions.png)",
                  "", "### Selection and limitations", ""])
    folded = state["screen"]
    half, sparse, quarter, fine = (folded[key][0] for key in ("half", "half-sparse", "quarter", "half-fine-delta"))
    sparse_delta = 100 * (sparse["balanced_accuracy"] - half["balanced_accuracy"])
    sparse_event = 100 * (1 - sparse["event_adds"] / half["event_adds"])
    sparse_change = "less than 0.01" if abs(sparse_delta) < .005 else f"{sparse_delta:+.2f}"
    lines.extend([f"On fold 0, the activity penalty changed the 128-step full-width BA by {sparse_change} pp "
                  f"and reduced estimated hidden-projection event additions by {sparse_event:.1f}% relative to "
                  "the unregularized 128-step model. It did not resolve the normal-recall loss on the second fold.",
                  "",
                  f"The 64-step grid reached {100*quarter['balanced_accuracy']:.2f}% BA. Reducing the event threshold "
                  f"on the 128-step grid reached {100*fine['balanced_accuracy']:.2f}% BA. These variants did not "
                  "advance from the first fold.", ""])
    if selected:
        rows = comparisons[selected]
        ref = study.accuracy
        ba = 100 * (mean(rows, "balanced_accuracy") - mean(ref, "balanced_accuracy"))
        ar = 100 * (mean(rows, "abnormal_recall") - mean(ref, "abnormal_recall"))
        atrial = 100 * (mean(rows, "A_recall") - mean(ref, "A_recall"))
        dense = 100 * (1 - mean(rows, "dense_macs") / mean(ref, "dense_macs"))
        events = 100 * (1 - mean(rows, "event_adds") / mean(ref, "event_adds"))
        speed = (profiles["Accuracy-focused SNN"]["timings"]["1"]["end_to_end"]["median_ms"] /
                 profiles[selected]["timings"]["1"]["end_to_end"]["median_ms"])
        lines.append(f"`{selected}` passed the declared trade-off criteria. Against the accuracy-focused SNN, "
                     f"it changed BA by {ba:+.2f} pp, abnormal recall by {ar:+.2f} pp and A recall by {atrial:+.2f} pp. "
                     f"It reduced dense MACs by {dense:.1f}% and event-driven hidden additions by {events:.1f}%. "
                     f"Measured batch-1 end-to-end speedup was {speed:.2f}×.")
        efficiency = profiles[selected]["timings"]
        baseline = profiles["Optimized ANN"]["timings"]
        ratio = efficiency["1"]["end_to_end"]["median_ms"] / baseline["1"]["end_to_end"]["median_ms"]
        if ratio >= 1:
            lines.append(f"The efficiency SNN still took {ratio:.1f} times the optimized ANN's batch-1 end-to-end time.")
        else:
            lines.append(f"The efficiency SNN took {ratio:.2f} times the optimized ANN's batch-1 end-to-end time.")
        lines.extend(["", "Pooled BA differences use a paired 95% patient bootstrap within folds, conditional "
                      "on these fitted models and development partitions.", "",
                      "| Seed | Pooled BA delta (pp) | 95% interval (pp) |",
                      "| --- | ---: | ---: |"])
        for seed, metrics in intervals.items():
            x = metrics["balanced_accuracy"]
            low, high = x["interval_95"]
            lines.append(f"| {seed} | {100*x['delta']:+.2f} | {100*low:+.2f} to {100*high:+.2f} |")
    else:
        lines.append("No candidate passed the joint threshold on the available development comparisons. "
                     "The reported savings quantify the negative result. The project retains its two existing selections.")
        lines.extend(["", "| Screened candidate | Fold-0 BA | Batch-1 E2E ms | Batch-128 E2E ms |",
                      "| --- | ---: | ---: | ---: |"])
        for name, rows in state["screen"].items():
            one = profiles[name]["timings"]["1"]["end_to_end"]["median_ms"]
            batch = profiles[name]["timings"]["128"]["end_to_end"]["median_ms"]
            lines.append(f"| {name} | {100*rows[0]['balanced_accuracy']:.2f}% | {one:.2f} | {batch:.2f} |")
    lines.extend(["", "The optimized ANN remains the measured execution baseline. SNN event additions and ANN "
                  "dense MACs describe different arithmetic. The two SNN hidden layers executed densely on CUDA. "
                  "These experiments cover already-annotated beat windows and development patients. "
                  "No electrical energy measurements or locked-test scores are part of Phase 8.", "",
                  "### Reproduction", "",
                  "- `.venv/Scripts/python.exe -B -u -m experimental.phase8` uses the frozen development folds.",
                  "- `.venv/Scripts/python.exe -B -u -m experimental.phase8_followup` runs the intermediate-grid fallback when the coarse shortlist misses.",
                  "- `.venv/Scripts/python.exe -B -u -m experimental.phase8_profile` writes the common-cohort profiles.",
                  "- `.venv/Scripts/python.exe -B -u -m experimental.phase8_finalize` verifies the exports and prepares the final fit.",
                  f"- Audited {audit[0]} Phase 8 exports with {audit[1]:,} prediction rows and {audit[2]} protected earlier artifacts."])
    if fit_info:
        lines.append("- Full-development epoch-5 checkpoint: `runs/experimental/p8-efficiency-dev-fit/snn_bins/best.pt`. "
                     "Its recipe and content hashes passed strict reload with a synthetic input.")
    elif selected:
        lines.append("- The efficiency recipe is saved. The full-development fit is pending the session allowance.")
    REPORT.write_text(base + "\n".join(lines) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(1)
    study = Phase8(120)
    state = load(ROOT / "progress.json")
    if state["status"] not in {"selected", "completed"}:
        raise ValueError("Finish the matched Phase 8 comparison before finalizing.")
    if not (ROOT / "profiles.json").exists():
        if time() + 5 * 60 >= study.deadline:
            raise TimeoutError("The session allowance is insufficient for the common-cohort profiling pass.")
        subprocess.run([sys.executable, "-B", "-u", "-m", "experimental.phase8_profile"], check=True)
    manifest = pd.read_csv("data/processed/v1_full/manifest.csv").set_index("beat_id")
    verified = audit_exports(manifest)
    measured = load(ROOT / "profiles.json")
    fitted = fit_candidate(study, state)
    report(study, state, measured, fitted, verified)
    title = "## Phase 8 outcome"
    selected = state.get("selected") or "no candidate passed"
    for file in (Path("docs/experimental_results.md"), HANDOFF):
        body = file.read_text(encoding="utf-8").split(title, 1)[0].rstrip()
        final = [
            "", "", title, "", f"Efficiency study result: `{selected}`. The optimized ANN and accuracy-focused "
            "SNN recipes and checkpoints retain their previous hashes. The locked test remains approval-gated.",
            "", "Full trade-offs, common-cohort profiles and verification are in `docs/efficiency_optimization.md`. "
            "Reproducible outputs are under `runs/experimental/phase8`.",
        ]
        if fitted:
            rows = state["verification"][selected]
            baseline = mean(study.accuracy, "balanced_accuracy")
            score = mean(rows, "balanced_accuracy")
            work = 100 * (1 - mean(rows, "dense_macs") / mean(study.accuracy, "dense_macs"))
            final += ["", f"The efficiency SNN uses {rows[0]['steps']} simulation steps and "
                      f"{rows[0]['parameters']:,} trainable parameters. It reached {100*score:.2f}% mean development BA "
                      f"versus {100*baseline:.2f}% for the accuracy SNN, with {work:.1f}% fewer dense MACs.",
                      "", "The efficiency recipe and verified full-development fit are in "
                      "`configs/experimental_efficiency_candidate.json` and `runs/experimental/p8-efficiency-dev-fit`."]
        file.write_text(body + "\n".join(final) + "\n", encoding="utf-8")
    state["finalized"] = {"report": REPORT.as_posix(), "fit": FIT.as_posix() if fitted else None}
    save_json(ROOT / "progress.json", state)
    append_log(["## Phase 8 verification and conclusion", f"- Efficiency outcome: `{selected}`.",
                f"- Verified {verified[0]} exports, {verified[1]:,} prediction rows and {verified[2]} protected artifacts.",
                "- Common-cohort preprocessing, encoding, latency, throughput, allocation and spike measurements "
                "are in `runs/experimental/phase8/profiles.json`.",
                "- The efficiency report and handoff were updated. The locked test was excluded."])


if __name__ == "__main__":
    main()

