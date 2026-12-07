"""Test one less aggressive time reduction if the coarse grids miss the criteria."""

from time import sleep, time

from .phase8 import ROOT, Phase8, competitive, load_json, mean
from .run import append_log


def wait(study):
    while time() < study.deadline:
        try:
            data = load_json(ROOT / "progress.json")
        except (FileNotFoundError, ValueError):
            sleep(4)
            continue
        if data["status"] in {"selected", "completed", "budget", "stopped"}:
            return data
        sleep(8)
    raise TimeoutError("The initial Phase 8 study did not reach a stopping point.")


def main():
    study = Phase8(120)
    study.state = wait(study)
    if study.state["status"] != "completed" or study.state.get("selected"):
        return
    name = "intermediate"
    append_log(["## Phase 8 intermediate-grid follow-up",
                "- The initial reductions missed the joint criteria. Test one 192-step, 112×56 SNN with the "
                "same band-pass preprocessing. Uniform linear interpolation uses adjacent in-window samples "
                "and beta is adjusted to the effective 270 Hz grid."])
    try:
        study.run(name, 0, 42, smoke=True)
        cells = [study.run(name, 0, 42)]
        study.state["screen"][name] = list(cells)
        study.publish("screen", "Completed the intermediate-grid fold-0 follow-up.")
        if cells[0]["balanced_accuracy"] < study.accuracy[0]["balanced_accuracy"] - .05:
            study.publish("completed", "The intermediate grid lost more than five BA points on the screening fold.")
            return
        cells.append(study.run(name, 1, 42))
        study.state["second_fold"][name] = list(cells)
        study.publish("follow-up", "Completed the second-fold intermediate-grid check.")
        if mean(cells, "balanced_accuracy") < mean(study.accuracy[:2], "balanced_accuracy") - .035:
            study.publish("completed", "The intermediate grid missed the two-fold screening margin.")
            return
        study.state["verification"][name] = cells
        for seed, fold in ((42, 2), (43, 0), (43, 1), (43, 2)):
            cells.append(study.run(name, fold, seed))
            study.publish("verification", f"Intermediate grid verified through seed {seed}, fold {fold}.")
        if competitive(cells, study.accuracy, study.ann):
            study.state["selected"] = name
            study.publish("selected", "The intermediate grid met the six-cell efficiency trade-off criteria.")
        else:
            study.publish("completed", "The initial and intermediate-grid recipes missed the six-cell criteria.")
    except TimeoutError as error:
        study.publish("budget", str(error))
        append_log(["## Phase 8 intermediate-grid checkpoint", f"- {error}"])


if __name__ == "__main__":
    main()

