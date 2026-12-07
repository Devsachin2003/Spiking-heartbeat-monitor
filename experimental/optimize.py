"""Bounded model and input selection on the frozen development folds."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from .audit import digest, save_json
from .protocol import PROTOCOL_PATH
from .run import RUNS, append_log

REPORT = Path("docs/experimental_results.md")
HANDOFF = Path("context/SESSION_HANDOFF.md")
SETTINGS = RUNS / "optimization-settings"
SUMMARY = RUNS / "optimization-summary"


def metric(run, model):
    path = RUNS / run / model / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_cell(run, model, fold, seed):
    root = RUNS / run / model
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    result = metric(run, model)
    if (cfg["fold"] != fold or cfg["seed"] != seed or cfg["smoke"]
            or cfg["protocol"]["sha256"] != digest(PROTOCOL_PATH)):
        raise ValueError(f"Unexpected experiment identity in {root}.")
    return {
        "run": run, "model": model, "fold": fold, "seed": seed,
        "balanced_accuracy": result["balanced_accuracy"], "normal_recall": result["normal_recall"],
        "abnormal_recall": result["abnormal_recall"], "abnormal_f1": result["abnormal_f1"],
        "A_count": result["per_subtype"]["A"]["n"], "A_recall": result["per_subtype"]["A"]["recall"],
        "params": result["parameters"], "seconds": result["seconds"],
        "activity": result["activity"], "gpu_inference": result.get("gpu_inference"),
    }


def average(cells, name):
    return sum(cell[name] for cell in cells) / len(cells)


def choose(candidates, *, window=0.):
    """Within the BA tolerance, prefer atrial premature recall and fewer parameters."""
    best = max(average(c, "balanced_accuracy") for c in candidates.values())
    eligible = [name for name, cells in candidates.items()
                if average(cells, "balanced_accuracy") >= best - window]
    return min(eligible, key=lambda name: (
        -average(candidates[name], "A_recall"), average(candidates[name], "params"),
        -average(candidates[name], "balanced_accuracy"), name,
    ))


def changed(base, *, model=None, **values):
    updated = deepcopy(base)
    if model:
        updated.setdefault("model", {}).update(model)
    updated.update(values)
    return updated


class BudgetExhausted(Exception):
    pass


class Study:
    def __init__(self, minutes, resume=False):
        sentinel = RUNS / "opt-01-smoke" / "setup.json"
        start = time() if resume else sentinel.stat().st_mtime
        self.deadline = start + 60 * minutes
        self.control_deadline = min(self.deadline, start + 40 * 60)
        self.completed = {}
        self.decisions = {}
        self.models = {}
        self.input_names = {}
        self.phase = "Temporal order"
        SETTINGS.mkdir(parents=True, exist_ok=True)
        SUMMARY.mkdir(parents=True, exist_ok=True)

    def publish(self, note):
        """Persist accepted cells and current references before starting another phase."""
        save_json(SUMMARY / "progress.json", {"phase": self.phase, "completed": self.completed,
                                              "decisions": self.decisions, "models": self.models})
        content = [
            "# Pipeline optimization handoff", "", "Experimental branch `experiment/improve-heartbeat-models`.",
            "", f"Current phase: {self.phase}.", "", note, "",
            "## Reproducible artifacts", "",
            "- Frozen fold assignment: `configs/experimental_development_v1.json`.",
            "- Orchestrator: `.venv/Scripts/python.exe -B -u -m experimental.optimize`.",
            "- Exact configurations and commands live beside the outputs in `runs/experimental`.",
            "- Completed cases, input decisions and leading model settings: `runs/experimental/optimization-summary/progress.json`.",
            "- Historical artifacts are in `results/role2` and `results/role3`. The locked test is pending explicit approval.",
            "", "## Decisions and next work", "",
        ]
        content.extend(f"- {title}: {value}" for title, value in self.decisions.items())
        content.extend(["", "For a new session after the allowance expires, rerun the orchestrator with `--resume`.",
                        "", "The frozen fold hash and evaluation membership apply throughout. No model selection uses locked test performance.", ""])
        HANDOFF.write_text("\n".join(content), encoding="utf-8")
        self.write_report(note)

    def write_report(self, note):
        title = "## Pipeline optimization follow-up"
        original = REPORT.read_text(encoding="utf-8").split(title, 1)[0].rstrip()
        lines = [title, "", note, "",
                 "All follow-up comparisons use the frozen patient folds and fixed final-epoch checkpoints. "
                 "Screening data also contribute to the six-cell development comparisons. The primary ranking "
                 "metric is mean fold balanced accuracy. Within the declared near-tie margins, the selection "
                 "gives priority to atrial premature beat recall and parameter count.",
                 "", "### Current decisions", ""]
        lines.extend(f"- {name}: {decision}" for name, decision in self.decisions.items())
        if "phase1" in self.completed:
            lines += ["", "| Readout | Seed | Folds | BA | Normal recall | Abnormal recall | A recall | Parameters |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for model, cells in self.completed["phase1"].items():
                for seed in sorted({cell["seed"] for cell in cells}):
                    group = [cell for cell in cells if cell["seed"] == seed]
                    values = " | ".join(f"{100*average(group, k):.2f}%" for k in
                                        ("balanced_accuracy","normal_recall","abnormal_recall","A_recall"))
                    lines.append(f"| {model} | {seed} | {len(group)} | {values} | {group[0]['params']:,} |")
            lines.extend(["", "The sorted readout retains four order statistics for each neuron and loses explicit bin "
                           "positions and cross-neuron bin co-occurrence. The repeated-global control matches the "
                           "nominal parameter count and has only 64 independent inputs. The repeated readout "
                           "can alter optimization through its redundant weights. These controls bound the "
                           "explanation for the gain without equating nominal and effective capacity."])
        runs = {run: case for run, case in self.completed.items() if run.startswith("opt-")}
        if runs:
            lines += ["", "### Screening and confirmation cells", "",
                      "| Run | Model | Fold | Seed | BA | Normal recall | Abnormal recall | A recall | F1 | Parameters |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for run, cases in runs.items():
                for model, cell in cases.items():
                    values = " | ".join(f"{100*cell[k]:.2f}%" for k in
                                         ("balanced_accuracy","normal_recall","abnormal_recall","A_recall","abnormal_f1"))
                    lines.append(f"| {run} | {model} | {cell['fold']} | {cell['seed']} | {values} | {cell['params']:,} |")
        if "final" in self.completed:
            lines += ["", "### Six-cell combined comparison", "",
                      "| Model | Recipe | Seed | BA | Normal recall | Abnormal recall | A recall | F1 |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for model, comparison in self.completed["final"].items():
                for kind in ("reference", "candidate"):
                    for seed in (42, 43):
                        group = [cell for cell in comparison[kind] if cell["seed"] == seed]
                        values = " | ".join(f"{100*average(group, k):.2f}%" for k in
                                             ("balanced_accuracy","normal_recall","abnormal_recall","A_recall","abnormal_f1"))
                        lines.append(f"| {model} | {kind} | {seed} | {values} |")
        if "efficiency" in self.completed:
            lines += ["", "### Measured and analytical inference costs", "",
                      "| Reference or selected model | Parameters | Dense MACs | Input event-channel density | Mean spikes H1/H2 | Zero spikes H1/H2 | GPU median batch-1 ms with encoding | GPU batch-128 ms with encoding |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for name, profile in self.completed["efficiency"].items():
                gpu = profile["cuda"]
                density = (f"{100*profile['input_channel_density']:.2f}%"
                           if "input_channel_density" in profile else "")
                zero = profile.get("zero")
                spike = f"{zero['hidden1_spikes']}/{zero['hidden2_spikes']}" if zero else ""
                activity = profile.get("class_activity", {}).get("all")
                hidden = ("/".join(f"{activity[f'hidden{i}']['mean_spikes_per_beat']:.0f}" for i in (1, 2))
                          if activity else "")
                lines.append(f"| {name} | {profile['parameters']:,} | {profile['cost']['dense_macs']:,} | "
                             f"{density} | {hidden} | {spike} | {gpu['with_encoder_batch_1']['median_ms_per_batch']:.2f} | "
                             f"{gpu['with_encoder_batch_128']['median_ms_per_batch']:.2f} |")
            lines.extend(["", "Timed passes use synchronized GPU wall time with normalized inputs already resident. "
                           "They include the SNN software encoder and exclude host transfer, WFDB annotation reading "
                           "and RR extraction. The profile JSON separates the pre-encoded pass and CPU waveform "
                           "preprocessing. Memory is incremental peak allocation. Event-driven synaptic operations "
                           "are analytical and do not measure physical energy."])
        if "recipe" in self.completed:
            lines.extend(["", "### Final evaluation preparation", "",
                          "The selected recipe fixes the model configurations, five epochs, seed 42, "
                          "batch size 1,024, model-specific training settings and logit argmax decision. "
                          "The final fit procedure refits preprocessing and class weights on all development beats.",
                          "", "```powershell",
                          ".venv/Scripts/python.exe -B -u -m experimental.release fit optimized-dev-fit",
                          ".venv/Scripts/python.exe -B -u -m experimental.release evaluate-locked optimized-locked-eval --fitted runs/experimental/optimized-dev-fit",
                          "```", "",
                          "The second command is reserved for explicit approval. The locked set remains outside "
                          "this study. [Final candidate recipe](../configs/experimental_optimized_candidates.json)"])
        lines.extend(["", "### Methods and scope", "",
                      "The band-pass option uses a forward Butterworth 0.5 to 40 Hz SOS filter with a "
                      "first-sample steady-state boundary. Waveform latency stays at the original "
                      "166 samples after the annotated beat. Forward filtering changes phase and can "
                      "introduce window-start transients. The baseline option subtracts the median of "
                      "the 90 pre-annotation samples. The robust option fits a median and Gaussian-equivalent "
                      "interquartile scale on training-fold windows. The rhythm branch uses the previous "
                      "interval and up to five preceding intervals, with training-only scaling and explicit missingness.",
                      "",
                      "The SNN hard-reset case uses snnTorch's delayed zero reset. HW4 uses a differentiable "
                      "multiplicative reset. The rectangular backward approximant here has half-width 0.2 and "
                      "height 0.2, with the same strict hard forward threshold. ANN temporal convolutions use "
                      "two small kernels with average pooling. All architecture screens use three epochs. "
                      "Input, training and combined comparisons use five epochs. Candidate selection occurred "
                      "on the development folds. Full metrics and compute estimates accompany each run.",
                      "",
                      "[Experiment log](../context/EXPERIMENT_LOG.md) [Session handoff](../context/SESSION_HANDOFF.md)", ""])
        REPORT.write_text(original + "\n\n" + "\n".join(lines), encoding="utf-8")

    def run(self, tag, options, fold=0, seed=42, epochs=5, lr=.0003, smoke=False):
        run_id = f"opt-{tag}-s{seed}-f{fold}"
        cfg = SETTINGS / f"{run_id}.json"
        if cfg.exists() and json.loads(cfg.read_text(encoding="utf-8")) != options:
            raise ValueError(f"Reusing a run ID with changed settings: {run_id}")
        if not cfg.exists():
            save_json(cfg, options)
        existing = RUNS / run_id
        if not existing.exists():
            expected = 12 if smoke else 25 + epochs * (45 if any(m.startswith("snn") for m in options) else 2)
            if time() + expected > self.deadline:
                raise BudgetExhausted(f"Stopped before {run_id}; insufficient session time for a complete case.")
            cmd = [sys.executable, "-B", "-u", "-m", "experimental.run", run_id,
                   "--protocol", str(PROTOCOL_PATH), "--study", "--settings", str(cfg),
                   "--fold", str(fold), "--seed", str(seed), "--epochs", str(epochs),
                   "--batch-size", "128" if smoke else "1024", "--lr", str(lr),
                   "--models", *options]
            if smoke:
                cmd.append("--smoke")
            subprocess.run(cmd, check=True)
        if smoke:
            if not all((existing / variant / "metrics.json").is_file() for variant in options):
                raise ValueError(f"Incomplete smoke output: {existing}")
            return {}
        cells = {variant: evaluate_cell(run_id, variant, fold, seed) for variant in options}
        for variant in options:
            snapshot = json.loads((existing / variant / "config.json").read_text(encoding="utf-8"))
            if snapshot["epochs"] != epochs or snapshot["lr"] != lr or not snapshot["protocol"]:
                raise ValueError(f"Unexpected settings in {existing / variant}.")
        self.completed[run_id] = cells
        self.publish(f"Most recent complete case: {run_id}.")
        return cells

    def wait_for_controls(self):
        targets = []
        for seed in (42, 43):
            for fold in range(3):
                run = RUNS / f"opt-01-seed{seed}-fold{fold}"
                models = ["snn_bins_unordered"]
                if seed == 42:
                    models.append("snn_bins_repeated")
                targets.extend((run, model) for model in models)
        while any(not (run / model / "metrics.json").is_file() for run, model in targets):
            for run, _ in targets:
                if (run / "failure.txt").exists():
                    raise ValueError(f"Temporal control failed in {run}.")
            if time() > self.control_deadline:
                raise BudgetExhausted("Temporal controls did not finish inside the 40-minute phase allowance.")
            sleep(8)

    def phase_one(self):
        cells = {kind: [] for kind in ("snn", "snn_bins", "snn_bins_unordered", "snn_bins_repeated")}
        for seed in (42, 43):
            for fold in range(3):
                frozen = f"frozen-seed{seed}-fold{fold}"
                study = f"opt-01-seed{seed}-fold{fold}"
                for model in ("snn", "snn_bins"):
                    cells[model].append(evaluate_cell(frozen, model, fold, seed))
                cells["snn_bins_unordered"].append(evaluate_cell(study, "snn_bins_unordered", fold, seed))
                if seed == 42:
                    cells["snn_bins_repeated"].append(evaluate_cell(study, "snn_bins_repeated", fold, seed))
        ordered = cells["snn_bins"]
        unordered = cells["snn_bins_unordered"]
        gains = [b["balanced_accuracy"] - a["balanced_accuracy"] for a, b in zip(ordered, unordered, strict=True)]
        ref = "snn_bins_unordered" if sum(g > 0 for g in gains) >= 4 and sum(gains) / len(gains) > .01 else "snn_bins"
        self.models = {"ann": "ann", "snn": ref}
        self.completed["phase1"] = cells
        self.decisions["SNN reference"] = (f"`{ref}` after comparing six matched ordered/unordered cells. "
                                           f"Unordered minus ordered mean BA is {100*sum(gains)/len(gains):+.2f} pp.")
        self.publish("Phase 1 complete. Starting shared inputs and SNN encoder screening.")
        append_log(["## Pipeline optimization phase 1", "- " + self.decisions["SNN reference"]])

    def input_screen(self):
        self.phase = "Inputs"
        ann, snn = self.models.values()
        shared = {
            "rhythm": {"model": {"rhythm": True}},
            "bandpass": {"preprocessing": "bandpass"},
            "baseline": {"preprocessing": "baseline"},
            "robust": {"preprocessing": "robust"},
        }
        events = {
            "residual": {"model": {"encoder": "residual"}},
            "delta-low": {"model": {"delta_threshold": .06}},
            "delta-high": {"model": {"delta_threshold": .16}},
        }
        self.run("02-smoke", {ann: changed(shared["bandpass"], model={"rhythm": True}),
                              snn: {"model": {"rhythm": True, "encoder": "residual"}}}, epochs=1, smoke=True)
        results = {m: {"reference": [self.reference_cell(m, 0, 42)]} for m in (ann, snn)}
        specs = {name: {ann: cfg, snn: cfg} for name, cfg in shared.items()}
        specs.update({name: {snn: cfg} for name, cfg in events.items()})
        for name, options in specs.items():
            for model, cell in self.run(f"02-{name}", options).items():
                results[model][name] = [cell]
        selected = {}
        for model in (ann, snn):
            pool = results[model]
            opts = {name: cells for name, cells in pool.items() if name != "reference"}
            first = choose(opts, window=.015)
            second = choose({name: cells for name, cells in opts.items() if name != first}, window=.005)
            shortlist = {"reference": pool["reference"] + [self.reference_cell(model, 1, 42)]}
            for name in (first, second):
                result = self.run(f"02-check-{name}-{model}", {model: specs[name][model]}, fold=1)
                shortlist[name] = pool[name] + [result[model]]
            winner = choose(shortlist, window=.01)
            self.input_names[model] = winner
            selected[model] = {} if winner == "reference" else specs[winner][model]
            self.decisions[f"{model} input"] = f"`{winner}` across screening folds 0 and 1."
        self.completed["input-screen"] = results
        self.publish("Phase 2 complete. Architecture screening uses the selected inputs.")
        append_log(["## Pipeline optimization phase 2", *[f"- {model}: {self.decisions[f'{model} input']}" for model in selected]])
        return selected

    def reference_cell(self, model, fold, seed):
        run = f"opt-01-seed{seed}-fold{fold}" if model == "snn_bins_unordered" else f"frozen-seed{seed}-fold{fold}"
        return evaluate_cell(run, model, fold, seed)

    def architecture_screen(self, inputs):
        self.phase = "Architectures"
        ann, snn = self.models.values()
        variations = {
            ann: {"gelu": {"ann_architecture": "gelu"}, "deep": {"ann_architecture": "deep"},
                  "temporal": {"ann_architecture": "temporal"}, "dropout": {"dropout": .15}},
            snn: {"zero-bias": {"snn_bias": "zero"}, "capped-bias": {"snn_bias": "capped"},
                  "longer-leak": {"beta": .95}, "higher-threshold": {"neuron_threshold": 1.25},
                  "learn-beta": {"learn_beta": True}, "hard-reset": {"reset": "zero"},
                  "rect-surrogate": {"surrogate_kind": "rect"},
                  "compact": {"width": [96, 48]}, "readout-8": {"bins": 8}},
        }
        self.run("03-smoke", {ann: changed(inputs[ann], model={"ann_architecture": "temporal"}),
                              snn: changed(inputs[snn], model={"width": [96, 48], "learn_beta": True,
                                             "reset": "zero", "surrogate_kind": "rect"})},
                 epochs=1, smoke=True)
        control = self.run("03-reference", inputs, epochs=3)
        selected = {}
        for model, options in variations.items():
            configs = {name: changed(inputs[model], model=arg) for name, arg in options.items()}
            scores = {"reference": [control[model]]}
            for name, cfg in configs.items():
                scores[name] = [self.run(f"03-{name}", {model: cfg}, epochs=3)[model]]
            winner = choose(scores, window=.0075)
            selected[model] = (inputs[model] if winner == "reference" else configs[winner],
                               {} if winner == "reference" else options[winner])
            self.decisions[f"{model} architecture"] = f"`{winner}` in the three-epoch screen."
        self.publish("Phase 3 complete. Training options are compared with the selected architecture.")
        append_log(["## Pipeline optimization phase 3", *[f"- {model}: {self.decisions[f'{model} architecture']}" for model in selected]])
        return selected

    def training_screen(self, architectures):
        self.phase = "Training"
        base = {name: setup for name, (setup, _) in architectures.items()}
        specs = {
            "reference": (base, .0003),
            "lr-001": (base, .001),
            "weight-decay": ({name: changed(cfg, weight_decay=.001) for name, cfg in base.items()}, .0003),
            "sqrt-weights": ({name: changed(cfg, weighting="sqrt") for name, cfg in base.items()}, .0003),
            "cosine": ({name: changed(cfg, schedule="cosine") for name, cfg in base.items()}, .0003),
        }
        scores = {name: self.run(f"04-{name}", options, lr=lr) for name, (options, lr) in specs.items()}
        selected = {}
        for model in base:
            winner = choose({name: [r[model]] for name, r in scores.items()}, window=.0075)
            configs, lr = specs[winner]
            selected[model] = (configs[model], lr, scores[winner][model])
            self.decisions[f"{model} training"] = f"`{winner}` in the matched five-epoch screen."
        self.publish("Phase 4 complete. Combined configurations are frozen for the final development comparison.")
        append_log(["## Pipeline optimization phase 4", *[f"- {model}: {self.decisions[f'{model} training']}" for model in selected]])
        return selected

    def confirm(self, inputs, architectures, selected):
        self.phase = "Combined validation"
        cross = {}
        for model, (combined, lr, first) in selected.items():
            arch = architectures[model][1]
            impact = {"incumbent": [self.reference_cell(model, 0, 42)],
                      "input_architecture": [self.completed["opt-04-reference-s42-f0"][model]],
                      "input_architecture_training": [first]}
            impact["input_only"] = ([self.reference_cell(model, 0, 42)] if not inputs[model]
                                    else [self.completed[f"opt-02-{self.input_names[model]}-s42-f0"][model]])
            impact["architecture_only"] = ([self.reference_cell(model, 0, 42)] if not arch
                                           else [self.run(f"05-arch-alone-{model}", {model: {"model": arch}})[model]])
            self.completed[f"{model}-interaction"] = impact
            proposed = [first]
            controls = []
            for seed in (42, 43):
                for fold in range(3):
                    controls.append(self.reference_cell(model, fold, seed))
                    if seed == 42 and fold == 0:
                        continue
                    if not combined and lr == .0003:
                        proposed.append(controls[-1])
                    else:
                        cell = self.run(f"05-final-{model}", {model: changed(combined, profile=True)},
                                        fold=fold, seed=seed, lr=lr)
                        proposed.append(cell[model])
            winner = choose({"incumbent": controls, "optimized": proposed}, window=.005)
            self.decisions[f"{model} final"] = (f"`{winner}` by mean six-cell BA, with a 0.5-pp near-tie "
                                                 "margin for A recall and parameter count.")
            cross[model] = {"reference": controls, "candidate": proposed, "winner": winner,
                            "options": combined if winner == "optimized" else {},
                            "lr": lr if winner == "optimized" else .0003}
        self.completed["final"] = cross
        self.publish("Completed the six-cell development comparisons. Locked-test evaluation remains approval-gated.")
        save_json(SUMMARY / "final.json", cross)
        return cross

    def prepare_release(self, cross):
        self.phase = "Efficiency and release preparation"
        if time() + 75 > self.deadline:
            raise BudgetExhausted("Session allowance reached before the saved-checkpoint profiling pass.")
        from .efficiency import profile_cell

        profiles = {}
        original_ann = evaluate_cell("frozen-seed42-fold0", "ann", 0, 42)
        original_snn = evaluate_cell("frozen-seed42-fold0", "snn", 0, 42)
        candidates = {
            "original ANN": original_ann, "original SNN": original_snn,
            "SNN readout reference": self.reference_cell(self.models["snn"], 0, 42),
        }
        for model, result in cross.items():
            chosen = "candidate" if result["winner"] == "optimized" else "reference"
            candidates[f"selected {model}"] = result[chosen][0]
        cache = {}
        for label, cell in candidates.items():
            key = (cell["run"], cell["model"])
            if key not in cache:
                cache[key] = profile_cell(cell)
            profiles[label] = cache[key]
        save_json(SUMMARY / "efficiency.json", profiles)
        self.completed["efficiency"] = profiles
        recipe = {
            "protocol_sha256": digest(PROTOCOL_PATH), "training_cohort": "official train plus validation",
            "epochs": 5, "batch_size": 1024, "seed": 42, "decision": "logit argmax, abnormal if p > 0.5",
            "settings": {model: result["options"] for model, result in cross.items()},
            "lr": {model: result["lr"] for model, result in cross.items()},
            "selected_run_ids": {
                model: [row["run"] for row in result["candidate" if result["winner"] == "optimized" else "reference"]]
                for model, result in cross.items()
            },
            "metrics": ["balanced_accuracy", "normal_recall", "abnormal_recall", "abnormal_f1",
                        "roc_auc", "average_precision", "subtype_recall"],
        }
        destination = Path("configs/experimental_optimized_candidates.json")
        if destination.exists() and json.loads(destination.read_text(encoding="utf-8")) != recipe:
            raise ValueError("The final recipe has changed since the last preparation.")
        save_json(destination, recipe)
        self.completed["recipe"] = recipe
        self.phase = "Complete"
        self.publish("All seven phases completed on development data. The final-fit and locked evaluation commands are prepared.")
        append_log(["## Pipeline optimization phases 5 to 7",
                    "- Combined six-cell comparisons: `runs/experimental/optimization-summary/final.json`.",
                    "- Saved-checkpoint timings: `runs/experimental/optimization-summary/efficiency.json`.",
                    "- Final fit recipe: `configs/experimental_optimized_candidates.json`. Locked evaluation remains pending approval."])


def experiment(args):
    study = Study(args.minutes, resume=args.resume)
    try:
        if args.wait_for_controls:
            study.wait_for_controls()
        study.phase_one()
        inputs = study.input_screen()
        architectures = study.architecture_screen(inputs)
        selected = study.training_screen(architectures)
        combined = study.confirm(inputs, architectures, selected)
        study.prepare_release(combined)
    except BudgetExhausted as error:
        study.publish(str(error))
        append_log(["## Optimization budget checkpoint", f"- {error}"])
        print(error)
    except Exception as error:
        study.publish(f"Stopped at {study.phase}: {error}")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-controls", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Start the allowance for a new session and reuse completed artifacts.")
    parser.add_argument("--minutes", default=120, type=int)
    args = parser.parse_args()
    if not 1 <= args.minutes <= 120:
        parser.error("Use at most 120 minutes for the current session.")
    experiment(args)


if __name__ == "__main__":
    main()

