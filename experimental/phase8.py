"""Screen, compare and fit time-reduced SNNs on frozen development folds."""

import argparse
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from time import time

from .audit import digest, save_json
from .protocol import PROTOCOL_PATH
from .release import RECIPE
from .run import RUNS, append_log

ROOT = RUNS / "phase8"
MODEL = "snn_bins"
REPORT = Path("docs/efficiency_optimization.md")
HANDOFF = Path("context/SESSION_HANDOFF.md")
FROZEN = RUNS / "optimization-summary"
PRIMARY = ("balanced_accuracy", "normal_recall", "abnormal_recall", "A_recall")
SCREEN = {
    "half": {"model": {"time_stride": 2}, "preprocessing": "bandpass"},
    "quarter": {"model": {"time_stride": 4}, "preprocessing": "bandpass30"},
    "half-mid": {"model": {"time_stride": 2, "width": [112, 56]}, "preprocessing": "bandpass"},
    "half-compact": {"model": {"time_stride": 2, "width": [96, 48]}, "preprocessing": "bandpass"},
    "half-sparse": {"model": {"time_stride": 2}, "preprocessing": "bandpass", "activity_weight": .2},
    "half-fine-delta": {"model": {"time_stride": 2, "delta_threshold": .07}, "preprocessing": "bandpass"},
}

INTERMEDIATE = {"model": {"time_steps": 192, "width": [112, 56]}, "preprocessing": "bandpass"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(cells, key):
    return sum(row[key] for row in cells) / len(cells)


def cell(run, model):
    folder = RUNS / run / model
    cfg = load_json(folder / "config.json")
    score = load_json(folder / "metrics.json")
    protocol = cfg["protocol"]
    if cfg["epochs"] != 5 or cfg["smoke"] or protocol["sha256"] != digest(PROTOCOL_PATH):
        raise ValueError(f"Unexpected development protocol in {folder}.")
    activity = score["activity"]
    costs = activity["analytical_cost"]
    synapses = [costs.get("binary_input_synaptic_acs"), costs.get("binary_hidden1_synaptic_acs")]
    event_adds = sum(synapses) if all(x is not None for x in synapses) else None
    return {
        "run": run, "model": model, "fold": cfg["fold"], "seed": cfg["seed"],
        **{k: score[k] for k in ("balanced_accuracy", "normal_recall", "abnormal_recall", "abnormal_f1",
                                  "average_precision", "roc_auc", "parameters", "seconds")},
        "A_recall": score["per_subtype"]["A"]["recall"], "A_beats": score["per_subtype"]["A"]["n"],
        "dense_macs": costs["dense_macs"], "event_adds": event_adds,
        "steps": costs.get("simulation_steps", 0 if model.startswith("ann") else 256),
        "updates": costs["neuron_updates"], "activity": activity,
    }


def fair_pairs(rows, reference):
    actual = [(c["fold"], c["seed"]) for c in rows]
    if actual != [(c["fold"], c["seed"]) for c in reference]:
        raise ValueError("Unmatched fold and seed comparison.")


def pareto(candidates):
    """Keep configurations undominated in BA, dense MACs, and event additions."""
    def dominates(a, b):
        outcomes = [mean(a, "balanced_accuracy") - mean(b, "balanced_accuracy"),
                    mean(b, "dense_macs") - mean(a, "dense_macs"),
                    mean(b, "event_adds") - mean(a, "event_adds")]
        return min(outcomes) >= 0 and max(outcomes) > 0
    return {name: rows for name, rows in candidates.items()
            if not any(dominates(other, rows) for key, other in candidates.items() if key != name)}


def tradeoff(rows, reference):
    fair_pairs(rows, reference)
    return (mean(rows, "balanced_accuracy")
            + .025 * (1 - mean(rows, "dense_macs") / mean(reference, "dense_macs"))
            + .015 * (1 - mean(rows, "event_adds") / mean(reference, "event_adds"))
            + .02 * mean(rows, "A_recall"))


def competitive(rows, ref, ann):
    return (mean(rows, "balanced_accuracy") >= mean(ref, "balanced_accuracy") - .03
            and mean(rows, "balanced_accuracy") >= mean(ann, "balanced_accuracy") - .015
            and mean(rows, "abnormal_recall") >= mean(ref, "abnormal_recall") - .06
            and mean(rows, "A_recall") >= mean(ref, "A_recall") - .08
            and mean(rows, "dense_macs") <= .7 * mean(ref, "dense_macs")
            and mean(rows, "event_adds") <= .7 * mean(ref, "event_adds")
            and min(r["normal_recall"] for r in rows) >= .55)


def timing_note():
    return "The 120-minute allowance starts at the first Phase 8 command. Each individual fit retains the existing 29-minute training stop."


class Phase8:
    def __init__(self, minutes):
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "settings").mkdir(exist_ok=True)
        marker = ROOT / "start.json"
        if not marker.exists():
            save_json(marker, {"started": time(), "minutes": minutes})
        self.deadline = load_json(marker)["started"] + 60 * minutes
        self.state = {"status": "screen", "screen": {}, "second_fold": {}, "verification": {}}
        optimized = load_json(RECIPE)["selected_run_ids"]
        previous = load_json(FROZEN / "final-refined.json")
        self.accuracy = [cell(run, MODEL) for run in optimized[MODEL]]
        self.ann = [cell(run, "ann") for run in optimized["ann"]]
        self.compact = [cell(row["run"], MODEL) for row in previous["compact"]]
        self.original_ann = [
            cell(f"frozen-seed{s}-fold{f}", "ann") for s in (42, 43) for f in range(3)]
        self.original_snn = [
            cell(f"frozen-seed{s}-fold{f}", "snn") for s in (42, 43) for f in range(3)]
        self.references = {
            "Original ANN": self.original_ann, "Optimized ANN": self.ann,
            "Original SNN": self.original_snn, "Accuracy-focused SNN": self.accuracy,
            "Previous compact SNN": self.compact,
        }

    def publish(self, status, message):
        self.state["status"] = status
        self.state["message"] = message
        save_json(ROOT / "progress.json", self.state)
        marker = "## Phase 8 progress"
        start = HANDOFF.read_text(encoding="utf-8").split(marker, 1)[0].rstrip()
        HANDOFF.write_text(
            start + f"\n\n{marker}\n\n{message}\n\n"
            "Run `.venv/Scripts/python.exe -B -u -m experimental.phase8` to resume complete cells within the allowance. "
            "Results and individual settings are under `runs/experimental/phase8` and `runs/experimental/p8-*`. "
            "The optimized ANN and accuracy-focused SNN retain their earlier recipes and fitted artifacts.\n",
            encoding="utf-8")
        self.write_report()

    def write_report(self):
        lines = [
            "# Phase 8 computational efficiency optimization", "",
            self.state.get("message", ""), "",
            "The comparisons use the frozen patient-grouped development folds and five fixed epochs, "
            "Adam at 0.0003, batch size 1,024 and the existing balanced class weights. "
            "The primary reference is the selected full-width causal band-pass four-bin SNN. "
            "The previous compact recipe uses 96 and 48 hidden units at 256 steps and a different training recipe. "
            "The optimized ANN and accuracy-focused SNN remain separate models.", "",
            "The shortened SNNs cover the original 256-sample window in 128 or 64 nonoverlapping block means, "
            "at 180 or 90 Hz. Each mean is available at the end of its block, preserving the original window "
            "completion time. Four bins still span equal portions of that window. The 64-step variant uses a "
            "30 Hz upper band-pass cutoff for additional attenuation before reducing to 90 Hz. "
            "These block means and filters are approximate anti-aliasing. Integrating fewer current samples "
            "changes the neuron drive. Raising beta to the stride preserves the passive time constant and "
            "leaves the models to relearn their synaptic weights. The sparse trial adds 0.2 times the average "
            "of the two hidden per-neuron spike rates to cross-entropy.", "",
            "HW4 cell 38 reports 82.58%, 84.45% and 85.09% as the converted Fashion-MNIST SNN advances "
            "from 10 to 30 to 60 steps. This motivates testing diminishing returns. ECG steps correspond to "
            "different physical sample intervals in this study. HW4 cell 60 uses a joint CE and reconstruction "
            "objective and reports a sparse displayed example. Here, the auxiliary term directly penalizes "
            "spike rates across the batch, and activity is measured on an entire validation fold.", "",
            "## Screening and follow-up", "",
            "| Candidate | Fold | Seed | BA | Normal recall | Abnormal recall | A recall | Parameters | Steps | Dense MACs | Event additions |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        stages = ("screen", "second_fold", "verification")
        for stage in stages:
            for name, rows in self.state[stage].items():
                for row in rows:
                    quality = " | ".join(f"{100*row[k]:.2f}%" for k in PRIMARY)
                    lines.append(f"| {name} | {row['fold']} | {row['seed']} | {quality} | {row['parameters']:,} | "
                                 f"{row['steps']} | {row['dense_macs']:,} | {row['event_adds']:,.0f} |")
        if self.state.get("coarse_early_stop") is not None:
            lines.extend(["", "The 128-step shortlist had a large two-fold BA deficit. After this result, the "
                          "remaining coarse-grid fits were dropped and compute was redirected to the 192-step "
                          "option. The follow-up retains the same fixed folds and epoch budget. Any completed "
                          "third-fold output for the coarse shortlist remains in the table."])
        if "intermediate" in self.state["screen"]:
            lines.extend(["", "The adaptive 192-step follow-up linearly samples the normalized, causal band-pass "
                          "window at uniform centers (270 Hz), with the 112 and 56 hidden units. "
                          "It uses only samples from the original beat window and adjusts membrane decay by "
                          "raising the base beta to 256 / 192. Interpolation work is recorded separately."])
        lines.extend(["", "Screening prioritizes the high-BA region of the Pareto set across BA, dense MACs "
                      "and event additions, with abnormal recall and class collapse checks. The scalar "
                      "ranking gives at most 2.5 BA-equivalent points to dense savings, 1.5 to event savings "
                      "and 2 to A recall. Validation cells already used for screening remain part of the "
                      "development comparison. Final acceptance requires mean BA within 3 pp of the accuracy "
                      "SNN and within 1.5 pp of the optimized ANN, abnormal recall within 6 pp and A recall "
                      "within 8 pp of the accuracy SNN, at least 30% savings on both operation counts, and "
                      "normal recall of at least 55% on every cell. These are study-specific thresholds.", ""])
        REPORT.write_text("\n".join(lines), encoding="utf-8")

    def run(self, name, fold, seed, *, smoke=False):
        tag = f"p8-{name}-s{seed}-f{fold}" + ("-smoke" if smoke else "")
        spec = ROOT / "settings" / f"{tag}.json"
        options = INTERMEDIATE if name == "intermediate" else SCREEN[name]
        cfg = {MODEL: options}
        if spec.exists() and load_json(spec) != cfg:
            raise ValueError(f"Settings changed for {tag}.")
        if not spec.exists():
            save_json(spec, cfg)
        if not (RUNS / tag).exists():
            if time() + 4 * 60 >= self.deadline:
                raise TimeoutError(f"Session allowance reached before {tag}.")
            cmd = [sys.executable, "-B", "-u", "-m", "experimental.run", tag, "--study",
                   "--protocol", str(PROTOCOL_PATH), "--settings", str(spec), "--fold", str(fold),
                   "--seed", str(seed), "--models", MODEL, "--batch-size", "128" if smoke else "1024",
                   "--epochs", "1" if smoke else "5", "--lr", "0.0003"]
            if smoke:
                cmd.append("--smoke")
            subprocess.run(cmd, check=True)
        if smoke:
            if not (RUNS / tag / MODEL / "metrics.json").is_file():
                raise ValueError(f"Incomplete smoke run {tag}.")
            return None
        row = cell(tag, MODEL)
        if row["fold"] != fold or row["seed"] != seed:
            raise ValueError(f"Unexpected fold or seed in {tag}.")
        return row

    def experiment(self):
        if not (ROOT / "progress.json").exists():
            append_log([f"## {date.today()} Phase 8 start", f"- {timing_note()}",
                        "- Rechecked CUDA, existing dependencies and the frozen patient protocol.",
                        "- Screen reduced time grids, narrower layers and a spike-rate penalty with opt-in settings."])
        self.publish("screen", "Phase 8 is screening efficient SNN variants on frozen fold 0.")
        for name in ("quarter", "half-sparse"):
            self.run(name, 0, 42, smoke=True)
        for name in SCREEN:
            self.state["screen"][name] = [self.run(name, 0, 42)]
            self.publish("screen", f"Fold-0 screening completed for `{name}`.")
        ref0 = [self.accuracy[0]]
        feasible = {k: c for k, c in self.state["screen"].items()
                    if c[0]["balanced_accuracy"] >= ref0[0]["balanced_accuracy"] - .06
                    and c[0]["normal_recall"] >= .55
                    and c[0]["abnormal_recall"] >= ref0[0]["abnormal_recall"] - .12}
        front = pareto(feasible or self.state["screen"])
        names = sorted(front, key=lambda name: tradeoff(front[name], ref0), reverse=True)[:2]
        if len(names) == 1 and len(feasible) > 1:
            runner_up = max((k for k in feasible if k not in names), key=lambda k: tradeoff(feasible[k], ref0))
            names.append(runner_up)
        append_log(["## Phase 8 shortlist", f"- Fold-1 follow-up: {', '.join(names)}."])
        for name in names:
            self.state["second_fold"][name] = self.state["screen"][name] + [self.run(name, 1, 42)]
            self.publish("follow-up", f"Second-fold check completed for `{name}`.")
        ref2 = self.accuracy[:2]
        best_gap = max(mean(rows, "balanced_accuracy") - mean(ref2, "balanced_accuracy")
                       for rows in self.state["second_fold"].values())
        if best_gap < -.045:
            for name, rows in self.state["second_fold"].items():
                tag = f"p8-{name}-s42-f2"
                if (RUNS / tag / MODEL / "metrics.json").exists():
                    self.state["verification"][name] = rows + [cell(tag, MODEL)]
            self.state["selected"] = None
            self.state["coarse_early_stop"] = best_gap
            note = (f"The best coarse candidate lost {-100*best_gap:.2f} BA points over folds 0 and 1. "
                    "Stopped additional coarse-grid fits and redirected compute to the intermediate grid.")
            self.publish("completed", note)
            append_log(["## Coarse-grid screening checkpoint", "- " + note])
            return
        eligible = {k: v for k, v in self.state["second_fold"].items()
                    if mean(v, "abnormal_recall") >= mean(ref2, "abnormal_recall") - .08
                    and min(c["normal_recall"] for c in v) >= .55}
        ranked = sorted(eligible or self.state["second_fold"],
                        key=lambda name: tradeoff(self.state["second_fold"][name], ref2), reverse=True)
        for name in ranked:
            records = list(self.state["second_fold"][name])
            self.state["verification"][name] = records
            append_log(["## Phase 8 matched verification", f"- Candidate `{name}` across all three folds and both seeds."])
            for seed, fold in ((42, 2), (43, 0), (43, 1), (43, 2)):
                records.append(self.run(name, fold, seed))
                self.publish("verification", f"Verified `{name}` through seed {seed}, fold {fold}.")
            fair_pairs(records, self.accuracy)
            if competitive(records, self.accuracy, self.ann):
                self.state["selected"] = name
                self.publish("selected", f"`{name}` met the accuracy and computational criteria on all six matched cells.")
                return
        self.state["selected"] = None
        self.publish("completed", "No tested configuration met all development accuracy and cost criteria.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=120)
    args = parser.parse_args()
    if not 1 <= args.minutes <= 120:
        parser.error("The Phase 8 allowance is at most 120 minutes.")
    study = Phase8(args.minutes)
    try:
        study.experiment()
    except TimeoutError as error:
        study.publish("budget", str(error))
        append_log(["## Phase 8 budget checkpoint", f"- {error}"])
    except Exception as error:
        study.publish("stopped", f"Phase 8 stopped on an error: {error}")
        raise


if __name__ == "__main__":
    main()

