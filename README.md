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

Both models use Role 1's data and Role 4's shared validation and evaluation
runner. Each has a selected checkpoint, held-out predictions and cost exports.
See [the paired held-out comparison](results/role2/comparison/comparison.md).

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
experiments. Arbitrary checkpoints and run folders remain local; the two selected checkpoints
and accompanying results are tracked under `results/role2/` and `results/role3/`.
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

## Final Role 2 result

The SNN selected lr=0.0003, epoch 1 (78.80% validation balanced accuracy).
On the same held-out split it achieved 45.56% balanced accuracy and 7.13%
abnormal recall. See the [SNN handoff](results/role2/README.md) for the checkpoint,
predictions, error analysis and spike figures.
