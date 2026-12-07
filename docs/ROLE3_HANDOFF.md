# Role 3 baseline handoff

The baseline uses Role 1's data and Role 4's shared trainer and evaluator.
The baseline architecture and cost contract are unchanged. The entry point now
uses actual loader defaults, performs full-data preflight, supports smoke and
validation-selected training, and delegates evaluation to the shared evaluator.
See `README_ROLE3.md` for the authoritative commands.

## Delivered in this update

- Resolved shared dependency and Git-ignore conflicts, retaining Role 1's sample.
- Automatic training counts and scaler discovery with optional explicit assertions.
- Full-data audit of tensor contracts, patient split, beat IDs and normalization.
- Best-checkpoint verification that reloads selected weights, not final weights.
- Learning curves, saved settings/source/data fingerprints and evaluation exports.
- Regression coverage for earlier best epochs, tie behavior, changed artifacts,
  overwrite refusal and explicit validation-only selection before test exports.

`verification/role3-workflow.json` records executed checks. Historical evidence
under `verification/status.json` describes the original synthetic-only handoff.
It is retained for traceability, not as the current dependency status.

## Final experiment and handoff

Role 3 trained the two allowed learning-rate trials and selected lr=0.0003,
epoch 1 using validation balanced accuracy 80.79%. One official held-out test
evaluation produced 55.33% balanced accuracy and 30.07% abnormal recall.
Generalization is weak; report it accurately without test-driven retuning.

The [portable handoff](../results/role3/README.md) includes the selected weights,
normalization, histories, original trial logs, settings, predictions, metrics,
costs and figures.
The [final results section](baseline_results.md) is ready for the combined report.
Every saved validation/test prediction and metric was independently verified;
see `verification/role3-final-verification.json`.

Colab Tesla T4 verification: both baseline CUDA tests passed.

## Baseline presentation notes

- The conventional reference was an 8,808-parameter MLP that classified a
  256-sample ECG window. We selected its checkpoint by validation balanced
  accuracy, which was 80.79% at epoch 1.
- On held-out patients, balanced accuracy fell to 55.33%. The MLP detected
  30.07% of abnormal beats versus 7.13% for the SNN on the same test set.
- `A` and `R` beats accounted for 94.7% of the baseline's misses. The baseline
  used 8,772 dense MACs per beat. The operation counts describe inference work
  under the stated execution assumptions.

See the [paired results](../results/role2/comparison/comparison.md) for the
combined report and the [baseline report](baseline_results.md) for figures and
the analysis behind these notes.
