# Role 4 handoff: training with validation

`train_eval.fit()` now accepts an optional `val_loader`. Pass it to select
the best checkpoint by validation balanced accuracy. Training runs for up to
30 epochs and stops after five consecutive epochs without improvement.
Ties keep the earlier checkpoint.

## Use it in your training code

If you haven’t prepared the full MIT-BIH dataset yet, run this from the repo root:

```sh
python data.py --download --prepare --check
```

In your existing training code, pass your SNN or baseline instance as `model`
and your PyTorch device as `device`.

```python
from data import get_class_counts, get_loaders
from train_eval import fit

config = {"mode": "full", "batch_size": 64, "seed": 42}
train_loader, val_loader, _ = get_loaders(config)

fit(
    model,
    train_loader,
    get_class_counts(config),
    device,
    val_loader=val_loader,
    checkpoint_path="runs/snn/best.pt",
)
```

For the baseline, use `runs/baseline/best.pt`. The runner saves the selected
weights, epoch, and validation score to `best.pt`. It writes the per-epoch
training loss and validation scores to `history.csv` in the same directory.

Existing calls without `val_loader` still save the final epoch’s weights
to the requested path. For final test evaluation, load the selected `best.pt`.

## Evaluation outputs

Role 4 uses `evaluate()` to load a selected checkpoint and export results
for each model. It produces:

- `predictions.csv` with
  `beat_id,record_id,sample_index,y_true,y_pred,p_abnormal`
  for Role 1's error analysis.
- `metrics.json` with classification metrics and the confusion matrix.
- `cost.json` with parameter counts and computational cost estimates.

The evaluator has been checked using the SNN checkpoint and validation data.
Final test evaluation follows selection of both models' checkpoints.