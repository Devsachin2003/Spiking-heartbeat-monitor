"""Verify a supported input-only fallback when the compact combination falls short."""

import json
from time import sleep, time

from .audit import save_json
from .efficiency import profile_cell
from .optimize import REPORT, SETTINGS, SUMMARY, BudgetExhausted, Study, average, choose, evaluate_cell
from .release import RECIPE
from .run import RUNS, append_log


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def wait_for_combined(study):
    progress = SUMMARY / "progress.json"
    while time() < study.deadline:
        try:
            status = load_json(progress)
        except (FileNotFoundError, json.JSONDecodeError):
            sleep(2)
            continue
        if status["phase"] == "Complete" and RECIPE.is_file():
            return status
        sleep(8)
    raise BudgetExhausted("Combined validation did not finish within the session allowance.")


def combine(study, result):
    model = study.models["snn"]
    compact = result["candidate"]
    reference = result["reference"]
    gap = average(compact, "balanced_accuracy") - average(reference, "balanced_accuracy")
    filtered = [
        evaluate_cell("opt-02-bandpass-s42-f0", model, 0, 42),
        evaluate_cell(f"opt-02-check-bandpass-{model}-s42-f1", model, 1, 42),
    ]
    chosen_before = result["winner"]
    if gap >= -.005 and chosen_before == "optimized":
        print("The compact candidate met the fallback criterion; retaining the completed recipe.")
        return
    study.phase = "Input-only fallback validation"
    study.decisions["SNN fallback"] = (
        f"Compact mean BA was {100*gap:+.2f} pp versus reference. Verify the full-width causal "
        "band-pass configuration that improved BA in both input screening folds."
    )
    study.publish("Checking the input-only fallback on the four unused seed-and-fold cells.")
    append_log(["## Follow-up input-only fallback", "- " + study.decisions["SNN fallback"]])
    options = {model: {"preprocessing": "bandpass", "profile": True}}
    for seed, fold in ((42, 2), (43, 0), (43, 1), (43, 2)):
        filtered.append(study.run("05-filter-only", options, fold=fold, seed=seed)[model])
    comparisons = {"reference": reference, "compact": compact, "filtered": filtered}
    selected = choose(comparisons, window=.005)
    compact_run = compact[0]["run"]
    settings = {"reference": {}, "compact": load_json(SETTINGS / f"{compact_run}.json")[model],
                "filtered": {"preprocessing": "bandpass"}}
    lrs = {"reference": .0003, "filtered": .0003,
           "compact": load_json(RUNS / compact_run / model / "config.json")["lr"]}
    recipe = load_json(RECIPE)
    initial = SUMMARY / "initial-recipe.json"
    if not initial.exists():
        save_json(initial, recipe)
    recipe["settings"][model] = settings[selected]
    recipe["lr"][model] = lrs[selected]
    recipe["selected_run_ids"][model] = [cell["run"] for cell in comparisons[selected]]
    save_json(RECIPE, recipe)
    profiles = load_json(SUMMARY / "efficiency.json")
    profiles["compact SNN candidate"] = profile_cell(compact[0])
    profiles["filtered SNN candidate"] = profile_cell(filtered[0])
    if selected == "compact":
        profiles[f"selected {model}"] = profiles["compact SNN candidate"]
    elif selected == "filtered":
        profiles[f"selected {model}"] = profiles["filtered SNN candidate"]
    else:
        profiles[f"selected {model}"] = profiles["SNN readout reference"]
    save_json(SUMMARY / "efficiency.json", profiles)
    save_json(SUMMARY / "final-refined.json", {"model": model, "winner": selected, **comparisons})
    study.completed["efficiency"] = profiles
    study.completed["refinement"] = {"model": model, "winner": selected, **comparisons}
    study.completed["recipe"] = recipe
    study.decisions["SNN compact comparison"] = study.decisions.pop(f"{model} final")
    study.decisions["SNN final"] = f"`{selected}` after the fallback comparison and the prespecified 0.5-pp BA margin."
    study.phase = "Complete"
    study.publish("All development comparisons and the input-only fallback are complete. The final recipe is ready.")
    report = [
        "", "### Full-width filtered fallback", "",
        "The compact recipe had lower mean balanced accuracy than the four-bin reference. "
        "The filtered full-width SNN already had two positive matched input comparisons. Its remaining "
        "four cells were evaluated with the frozen budget. This fallback was prompted by development "
        "results, and its comparison remains exploratory.",
        "",
        "| Recipe | Seed | Mean BA | Normal recall | Abnormal recall | A recall | Parameters |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, cells in comparisons.items():
        for seed in (42, 43):
            rows = [c for c in cells if c["seed"] == seed]
            numbers = " | ".join(f"{100*average(rows,k):.2f}%" for k in
                                 ("balanced_accuracy", "normal_recall", "abnormal_recall", "A_recall"))
            report.append(f"| {name} | {seed} | {numbers} | {rows[0]['params']:,} |")
    report.extend(["", f"Selected SNN recipe: `{selected}`.", ""])
    with REPORT.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(report))
    append_log(["## Refined final SNN selection",
                f"- Selected `{selected}`. See `runs/experimental/optimization-summary/final-refined.json` for every paired cell and the final report for the comparison.",
                "- The originally prepared recipe is preserved in `runs/experimental/optimization-summary/initial-recipe.json`."])


def main():
    study = Study(120)
    try:
        status = wait_for_combined(study)
        study.completed = status["completed"]
        study.decisions = status["decisions"]
        study.models = status["models"]
        combine(study, load_json(SUMMARY / "final.json")[study.models["snn"]])
    except BudgetExhausted as error:
        study.publish(str(error))
        append_log(["## Fallback budget checkpoint", f"- {error}"])
        print(error)


if __name__ == "__main__":
    main()

