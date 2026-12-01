# Role 2 handoff

Owner: Benjamin (`benjaminyu14`).

## Files and interface

- `snn.py`: `SpikingHeartbeatClassifier` and `delta_encode`.
- `snn_smoke.py`: sample-only one-epoch check using the shared runner.
- `snn_train.py`: full-data integration adapter using that same runner.
- `snn_evidence.py`: training-only spike plots and per-beat cost CSV.
- `tests/test_snn.py`: encoding, model shape, cost, state isolation, gradients,
  diagnostic traces and checkpoint tests.
- `docs/snn_methods.md`: methods draft and limitations for the report.

Import `SpikingHeartbeatClassifier` from `snn`. Calling
`model(x, collect_stats=False)` returns `{"logits": ..., "stats": {}}`.
With `collect_stats=True`, all eight statistics in slide 17 are returned as
detached per-beat tensors. Input is raw normalized ECG `[B,1,256]`, not a
pre-encoded tensor. Output scores are raw logits `[B,2]`.

The SNN uses 8,770 trainable parameters. Beta, threshold, reset mechanism and
surrogate settings are fixed. Reset subtraction is explicitly delayed one
update (`reset_delay=True`); both neuron and encoder state start fresh per beat.

For plotting only, `model.spike_traces(x)` additionally returns binary activity
rasters `[B,256,2]`, `[B,256,128]`, and `[B,256,64]`. The shared runner does not
need this method or retain these traces.

## Role 4 integration and final selection

The existing `train_eval.fit()` is unchanged. It currently trains and saves final
weights, with no validation/early stopping. The integration checkpoint therefore
must not be labeled `best.pt` or used as a selected final comparison model.

Role 4's final runner must use the planned validation balanced accuracy and
patience 5, up to 30 epochs, with train-only class weights and training shuffle.
Use validation only for selecting the checkpoint and allowed learning rate.
After selection, export one test prediction per beat with columns:
`beat_id,record_id,sample_index,y_true,y_pred,p_abnormal`.
Apply softmax to logits to obtain `p_abnormal`; prediction is argmax(logits).

The fixed cost fields exclude the temporal averaging cost (510 additions and
two divisions per beat). Include that work separately in the shared cost report.
Event ACs and dense MACs describe alternative execution assumptions; do not sum
them or interpret them as measured energy savings.

## Evidence storage

Full data, checkpoints and raw run artifacts stay in ignored local folders.
`runs/snn_full_integration/config.json` records settings, source/data hashes and
package versions. `integration.json` records gradient/update/reload checks and
`training.log` records progress. `last.pt` stores final-epoch weights plus the
normalization, loader mode and fixed model settings.

The figures command produces normal/abnormal rasters, training spike-count
distributions, per-beat cost CSV and a JSON summary. Figures and statistics use
training beats only. They do not evaluate validation or test classification.

The [completed verification summary](../verification/role2/README.md) includes
the diagnostic figures, source/data hashes, settings and per-beat cost CSV.
All 13 model/data tests passed. A one-epoch full-data run completed all 1,048
batches with finite, nonzero gradients for all six trainable tensors and an
exact checkpoint reload. Its weighted training loss was 0.5826. Validation and
test performance remain unmeasured.
