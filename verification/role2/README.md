# Role 2 verification

These records describe a **one-epoch integration diagnostic**, not the final
validation-selected experiment. The run used all 67,047 training beats, the
shared `train_eval.fit()`, seed 42, batch size 64, Adam lr=0.001, and train-only
class weights. Validation and test inputs were not passed to the model.

## Verified behavior

- All 13 model/data tests passed, including the full-data checks.
- All six trainable tensors received finite, nonzero gradients on all 1,048
  batches and changed during training.
- The model has 8,770 trainable parameters.
- The final-epoch checkpoint reloaded with exactly matching logits.
- Printed epoch weighted training loss was 0.5826. This is training loss only.

`config.json` records package versions, model/loader settings, source/data hashes
and the Git commit at execution time. Local source hashes identify the
uncommitted implementation used by that run. `integration.json` records the
gradient/update/reload evidence and checkpoint hash. `normalization.json`,
`history.csv` and `training-output.txt` retain preprocessing and training evidence.

The checkpoint is local at `runs/snn_full_integration/last.pt`. It includes
normalization, loader mode and model configuration. Dataset files and model
weights are not included in this verification folder.

## Training-only activity

`training_spike_stats.csv` contains 512 seeded training beats: 383 normal and
129 abnormal. `spike_summary.json` records the subset and aggregate statistics.
Mean counts per beat were:

| Quantity | Mean |
|---|---:|
| Encoder events | 52.15 |
| Hidden layer 1 spikes | 4,705.75 |
| Hidden layer 2 spikes | 4,150.60 |
| Hypothetical event-driven synaptic additions | 316,144.32 |
| Dense simulation MACs | 2,195,456 |

Hidden firing fractions were 14.36% and 25.33% of neuron-time positions.
Hidden spikes also occur between input events because biases drive the
membranes. These observations characterize this preliminary checkpoint and
subset; they do not establish classification quality or energy savings.

- [Normal training beat and spike rasters](../../docs/figures/role2/spikes_normal.png)
- [Abnormal training beat and spike rasters](../../docs/figures/role2/spikes_abnormal.png)
- [Training spike distributions](../../docs/figures/role2/spike_distributions.png)

The examples are the first normal/abnormal beats in the full training dataset,
not examples selected for correct predictions. Neither held-out classification
metrics nor a final selected model are claimed here.

## Reproduce

Follow `README_ROLE2.md`. Use a new output directory for each integration run.
Run `python -m pytest tests/test_snn.py tests/test_data.py -q` after preparing
the full data to include the full-data contract test.
