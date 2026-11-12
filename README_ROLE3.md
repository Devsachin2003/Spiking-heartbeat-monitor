# Role 3: conventional baseline integration

Prepared from `origin/main`, commit `4261abe`, after Role 4’s
`feature/training-evaluation` branch was merged. This contribution is on
`feature/role3-baseline-integration`.

The baseline and a guarded integration entry point are ready for handoff.
**Actual Role 1 integration and real ECG training are pending:** the inspected
remote branches contain no `get_loaders(config)`, data config, training counts,
or preprocessing implementation. Do not substitute the earlier independent
local pipeline. No real-data checkpoint or classification results are supplied.

## What is preserved

- `baseline.py`: byte-for-byte copy of the existing Role 3 model.
- `tests/test_baseline.py`: existing tests retained.
- `train_eval.py` and `README_ROLE4.md`: unchanged teammate files.
- Architecture: Flatten → Linear(256,34) → ReLU → Linear(34,2).
- 8,808 parameters; 8,772 MACs, 36 bias additions, 34 ReLUs per beat.
- Raw logits and the existing `forward(x, collect_stats=False)` dictionary interface.

The earlier local directory contains an independently authored `train_eval.py`
and other project modules. Those were not copied into this checkout. The adapter
loads the exact sibling shared `train_eval.py` by resolved path, even if an
unrelated module called `train_eval` is already imported. Execution evidence
records source paths and SHA-256 hashes.

## Run the software checks now

From the isolated repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_role3.txt
python -m pytest -q -p no:cacheprovider
python baseline_train.py --help
```

The supplied verification used the already available Python 3.11 / PyTorch 2.14.1
CPU environment, without installing packages. Dependencies above cover only
Role 3; Role 1 must supply any data dependencies. Tests use synthetic tensors
and temporary checkpoints. They establish software compatibility, not ECG accuracy.

## When Role 1 supplies the actual implementation

First read its preprocessing code, actual configuration type, label mapping,
split provenance and normalization implementation. The current entry point
accepts an explicit Python source file exporting `get_loaders(config)` and a JSON
config decoded to a dictionary. **This is a provisional integration adapter, not
an assertion that Role 1 uses a JSON dictionary.** Adapt just this boundary if
Role 1 uses a dataclass, package imports or another confirmed API. Do not rewrite
the data module.

The teammate's documented loader output is `(train, val, test)` and batch keys
`x`, `y`. The stricter audit additionally uses `record_id` and `beat_id` to check
leakage. Those extra keys are audit requirements drawn from the earlier plan,
not keys verified in Role 1's absent implementation. If provenance is delivered
as a separate manifest, adapt the audit to that actual manifest rather than
forcing changes to the teammate's batches. Beat identity is `(record_id, beat_id)`.

Current audit settings implement the prior planning guide's fixed-v1 protocol:
float32 `[B,1,256]`, int64 binary labels, the 28/6/10 recording split from slide 15,
201/202 treated as one patient, global train-window mean/population standard
deviation normalization, no replacement sampling, and no dropped batches.
**Role 1 must confirm that these planning settings are still the team agreement.**
The audit uses zero workers for reproducibility. This is an adapter constraint,
not a newly imposed course or team requirement. An early subset would require
an explicit sample protocol; it must not pass as the full-data split.

Supply a normalization evidence JSON containing the *actual* `mean`, `std`,
`fit_split` ("train"), and `ddof` (0). This is the adapter's evidence format, not a
claimed Role 1 file schema. Do not make up values. The audit checks aggregate
normalized moments, but source review must establish that scaling was fitted on
training data only, the label mapping is correct, and the ECG data are authentic.

The command below is a template: every uppercase value/path must be replaced
with the actual Role 1 input. It is intentionally not a ready-to-run data command.

```bash
python baseline_train.py \
  --loader-file /ACTUAL/ROLE1/LOADER.py \
  --config /ACTUAL/ROLE1/CONFIG.json \
  --class-counts NORMAL_TRAIN_TOTAL ABNORMAL_TRAIN_TOTAL \
  --normalization /ACTUAL/TRAIN_SCALER_EVIDENCE.json \
  --check-only
```

For the real one-epoch smoke check, use the same arguments, remove `--check-only`,
and add `--epochs 1 --lr 0.001 --run-dir runs/baseline/smoke`. Choose a new run
folder if it exists: the adapter refuses to overwrite any existing run directory.
It uses CUDA if available, otherwise CPU; `--device cpu` is explicit and supported.

The adapter seeds Python/NumPy/PyTorch with 42 before loader construction,
resets explicit loader/sampler generators to 42, preserves RNG state around the
preflight traversal, and seeds again before model construction. It records the
shuffle policy. Cross-device bitwise reproducibility is not guaranteed.

The actual shared `fit()` then runs with the supplied full-training counts.
Gradient hooks check all parameter gradients for finiteness. Verification checks
changed parameters, finite weights/logits, checkpoint keys/epoch, and a fresh
model's reloaded logits (rtol 1e-6, atol 1e-7) on the same fixed batch.
Expected run files: `last.pt`, `training.log`, `verification.json`.
No validation/test model predictions or metrics are produced by this adapter.
Dataset inspection does not perform model selection or test-set tuning.

## Full training is pending the team protocol decision

The shared `fit()` is a final-epoch trainer. It has no validation argument,
validation selection, early stopping or history return. Nothing implementing
those features was present elsewhere in either inspected remote branch.

The earlier plan calls for validation balanced-accuracy selection, patience five,
and a maximum of 30 epochs. These protocols are not equivalent. Do not label
`last.pt` as `best.pt`, and do not run `fit(epochs=1)` repeatedly to emulate
continuous training: each call recreates Adam and resets its optimizer state.

Role 4 must either implement the agreed selection logic in the shared module
or explicitly confirm fixed-epoch training for both models. If fixed epochs are
confirmed, record that decision in a text file, then use a separate run directory,
`--protocol fixed-epochs --protocol-note /ACTUAL/DECISION.txt --epochs N` (N ≤ 30).
This records the experimental protocol; it does not substitute for a team decision.
Evaluation must then use the shared agreed evaluator and untouched test split.
If Role 4 changes the API, adapt this entry point and rerun the focused tests.

See `docs/ROLE3_HANDOFF.md`, `docs/baseline_methods.md`, and `docs/GIT_WORKFLOW.md`.

## Optional demonstration

`notebooks/baseline_demo.ipynb` imports the unchanged model and shared-trainer
entry point. Its executable cells use synthetic inputs and do not train a model.
See the root README for the common project structure and execution order.

## Preparation while data is pending

- [Study notes and presentation script](docs/baseline_study_notes.md) explain the model, training and limitations.
- [Results template](docs/baseline_results_template.md) is ready for actual experiment evidence; pending values are not zero.
- [Execution plan](docs/role3_execution_plan.md) lists the next steps when shared inputs arrive.
