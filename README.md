# Spiking Heartbeat Monitor

A course comparison of a conventional MLP and a spiking neural network on
MIT-BIH heartbeat windows. Operation counts are analytical; no measured energy
or battery-life advantage is claimed.

## Team modules

| Owner | Files | Handoff |
| --- | --- | --- |
| Role 1 | `data.py`, `configs/role1_data_v1.json` | Shared loaders, class counts, manifest and training normalizer |
| Role 2 | `snn.py`, SNN training/diagnostic scripts | Spiking classifier and spike/cost statistics |
| Role 3 | `baseline.py`, `baseline_train.py` | Baseline training, selected checkpoint and evaluation exports |
| Role 4 | `train_eval.py` | Shared validation selection, early stopping and metric/cost exports |

Role 1's loader and Role 4's validation/evaluation APIs are available. Both models
must use the same data and runner. Role 3 now has a finalized selected checkpoint
and held-out results; the SNN result and combined analysis remain team work. Follow each role's README; for SNN
final training, use Role 4's validation-enabled example rather than treating the
one-epoch `snn_train.py` integration diagnostic as a final selected experiment.

## Start here

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data.py --download --prepare --check
python -m pytest -q -p no:cacheprovider
python baseline_train.py --check-only
python baseline_train.py --protocol smoke --run-dir runs/baseline/smoke
```

Continue with [Role 3's validation training and evaluation commands](README_ROLE3.md).
See [Role 1 data instructions](README_ROLE1.md), [Role 2 model instructions](README_ROLE2.md)
and [Role 4 shared API instructions](README_ROLE4.md).

Keep downloaded/full data and run folders local. The 256-beat sample stays in
Git for quick software checks. Run directories must be fresh; preserve existing
experiments. Arbitrary checkpoints and run folders remain local; the finalized small baseline
checkpoint and compact results are intentionally tracked under `results/role3/`.
The optional notebook imports the same model and demonstrates synthetic inputs;
it does not replace the real-data command-line workflow.

## Final Role 3 result

The baseline selected lr=0.0003, epoch 1 using validation balanced accuracy
(80.79%). On 20,224 held-out beats it achieved 55.33% balanced accuracy and
30.07% abnormal recall. Generalization is weak; see the limitations in the
[final baseline report](docs/baseline_results.md).

The [portable handoff](results/role3/README.md) includes the selected small
checkpoint, normalization, histories, predictions, metrics and figures. Verify it
with `python scripts/verify_baseline_handoff.py` after preparing full data.
