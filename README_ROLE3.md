# Role 3: baseline workflow

The baseline uses Role 1's merged `data.py` and Role 4's shared `fit()` and
`evaluate()`. No separate data pipeline, trainer or metric implementation is
needed. `baseline.py` remains the 256 → 34 → 2 MLP: 8,808 parameters, 8,772 MACs,
36 bias additions and 34 ReLU activations per heartbeat.

## Setup and data checks

Run these commands from the team repository, not the earlier independent project:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data.py --download --prepare --check
python -m pytest -q -p no:cacheprovider
python baseline_train.py --check-only
```

`--prepare` rebuilds processed files. Do it before training, not while an
experiment is running. Raw data and full processed data stay out of Git.
The small committed sample is only for debugging; it has no validation/test set.
The Role 3 audit requires full data. Loader defaults come from
`configs/role1_data_v1.json`: full mode, batch 64, seed 42, zero workers.
The adapter reads class counts and normalization automatically. The old explicit
`--loader-file`, `--config`, `--class-counts` and `--normalization` arguments still
work; supplied counts/scaler must match the files actually used by the loader.

| Split | Normal | Abnormal | Total |
| --- | ---: | ---: | ---: |
| Train | 51,961 | 15,086 | 67,047 |
| Validation | 4,868 | 8,540 | 13,408 |
| Test | 17,687 | 2,537 | 20,224 |

The loader already normalizes inputs using training-window statistics. Do not
normalize again. `x` is float32 `[B,1,256]`, `y` is int64 `[B]`. Beat/record/sample
IDs remain available for the common evaluator and Role 1's error analysis.
The audit traverses all splits for integrity but runs no model on validation/test.

## One-epoch integration smoke check

```bash
python baseline_train.py --protocol smoke --run-dir runs/baseline/smoke
```

This calls shared `fit()` on training data only, checks gradients, parameter
updates and checkpoint reload, and saves `last.pt`, `training.log`, configuration,
normalization and `verification.json`. It is not a final selected model.
The adapter defaults to CPU and one thread; use `--device cuda` explicitly if
needed. CUDA/Colab have not been verified by the CPU checks.

## Validation-selected training

Start from fresh initialization in a new directory:

```bash
python baseline_train.py --protocol validation --run-dir runs/baseline/seed42_lr001
```

The shared trainer uses weighted cross-entropy, Adam lr=0.001, seed 42,
maximum 30 epochs, and patience five. The highest validation balanced accuracy
wins, with the earlier epoch retained on ties. Outputs include:

- `best.pt`: selected weights, epoch and validation score.
- `history.csv`: full-precision training loss and validation balanced accuracy.
- `learning_curves.png`: plots from that history, marking the selected epoch.
- `config.json`, `loader_config.json`, `normalization.json`: settings and provenance.
- `verification.json`: selected-checkpoint hash, gradient/update/reload evidence.

`--epochs N` can shorten a diagnostic run, but that is not the default final
experiment. Existing run directories are refused; partial/failed runs are
preserved for inspection. Choose a new name when retrying.

Only if validation behavior justifies it, use the one allowed second trial:

```bash
python baseline_train.py --protocol validation --lr 0.0003 \
  --trial-note "Describe the observed validation behavior justifying this trial" \
  --run-dir runs/baseline/seed42_lr0003
```

Replace the note with the real reason. Compare the selected validation scores
in each `verification.json`; choose the higher score, retaining the default-lr
trial on a tie. The CLI records the reason but does not enforce a global trial
budget across folders: keep the agreed maximum of two learning rates per model.
Never use test results to choose a trial, epoch or architecture.

## Shared evaluation and team handoff

Validation exports can be generated without accessing test predictions:

```bash
python baseline_train.py --evaluate-run runs/baseline/seed42_lr001 --split val
```

After freezing the baseline choice using validation, coordinate with Role 4 and
evaluate the chosen baseline once. The completed handoff already contains this
result; the command below is for a new, independently reproduced experiment:

```bash
python baseline_train.py --evaluate-run runs/baseline/seed42_lr001 --split test \
  --selection-note "Record the compared validation scores and why this run was selected"
```

Replace the path with the selected trial and the note with the actual decision.
For test, the adapter writes `selection.json` before calling shared `evaluate()`.
This records the baseline choice; Role 4 coordinates the SNN choice separately.
It refuses changed checkpoint/configuration/source/data files, smoke checkpoints,
and an existing output folder. Evaluation uses the saved run's loader settings,
not a newer config passed at the command line. These integrity checks require
keeping the training source and data available; moving to another machine may
require reproducing the run or deliberately migrating/validating its provenance.

The shared evaluator writes `<run>/val/` or `<run>/test/` containing:

- `predictions.csv`: beat ID, record ID, sample index, true/predicted label and
  abnormal probability; give this to Role 1 for error analysis.
- `metrics.json`: balanced accuracy, abnormal recall/precision/F1, accuracy and
  confusion matrix; give this to Role 4 for comparison.
- `cost.json`: parameter count and per-beat operation counts.

The finalized compact handoff is tracked under `results/role3/`, including one
small selected checkpoint via an explicit ignore-rule exception. Other run folders,
weights and raw ECG data remain ignored. Earlier independent local experiments
are not team results. Use `docs/baseline_results.md` for the measured results.

## Verification status

See `verification/role3-workflow.json` for this update's tests and actual smoke
verification. Older `verification/status.json` describes the historical November
12 synthetic-only handoff. Final training and one official test evaluation are
complete: lr=0.0003, epoch 1; test balanced accuracy 55.33%, abnormal recall 30.07%.
See [results](docs/baseline_results.md), [handoff](results/role3/README.md), and
`verification/role3-final-verification.json`. All 13,408 validation and 20,224
test predictions were replay-verified; no further training followed test inspection.
