# Baseline results — reusable template

The completed Role 3 experiment is in [baseline_results.md](baseline_results.md).
This file remains a blank template for future experiments, not the current status.

This is a report template. **PENDING means unmeasured, not zero.** Populate it
only from the agreed shared data/training/evaluation pipeline. Synthetic test
losses and earlier independent experiments do not belong in this table.

## Experiment identity

| Item | Value |
| --- | --- |
| Baseline architecture | Flatten → Linear(256,34) → ReLU → Linear(34,2) |
| Trainable parameters | 8,808 |
| Initialization seed | 42 in the integration entry point |
| Actual run ID / source commit | PENDING |
| Data source, version and preprocessing source commit | PENDING |
| Train / validation / test retained beat counts | 67,047 / 13,408 / 20,224 (verify against run audit) |
| Training class counts [normal, abnormal] | [51,961, 15,086] |
| Patient split and label mapping | Role 1 fixed v1, patient-disjoint; literal N vs listed abnormal symbols |
| Training-only normalizer and saved statistics | PENDING |
| Actual epochs / learning rate / batch size | PENDING |
| Checkpoint selection | Maximum validation balanced accuracy; earlier epoch on ties |
| Checkpoint path and SHA-256 | PENDING |
| Device and package versions | PENDING actual run record |
| Prediction decision rule | Argmax of raw logits; softmax for abnormal probability |

## Classification results

Use abnormal as the positive class (1), normal as class 0. Both models must use
the same test split, preprocessing and agreed evaluation rule. Report the run
identifier and checkpoint alongside metrics; do not mix results across runs.

| Metric | Baseline | SNN (provided by team) |
| --- | --- | --- |
| Balanced accuracy | PENDING | PENDING |
| Abnormal recall / sensitivity | PENDING | PENDING |
| Abnormal precision | PENDING | PENDING |
| Abnormal F1 | PENDING | PENDING |
| Ordinary accuracy | PENDING | PENDING |
| Number of evaluated beats | PENDING | PENDING |

Confusion matrix: rows = true class, columns = predicted class, order [0,1].

| | Predicted normal | Predicted abnormal |
| --- | --- | --- |
| True normal | TN: PENDING | FP: PENDING |
| True abnormal | FN: PENDING | TP: PENDING |

For interpreting the team's evaluator:
- Abnormal recall = TP / (TP + FN).
- Abnormal precision = TP / (TP + FP).
- Abnormal F1 = 2TP / (2TP + FP + FN).
- Normal recall (specificity) = TN / (TN + FP).
- Balanced accuracy = (abnormal recall + normal recall) / 2.
- Accuracy = (TP + TN) / (TP + TN + FP + FN).

If a denominator is zero, use the common evaluator's documented policy and
report it; do not silently invent a value. These definitions explain the planned
metrics and do not introduce a competing evaluation implementation.

## Figures to insert once measurements exist

1. Training weighted-loss curve from the shared runner's full-precision `history.csv`.
2. Validation balanced-accuracy curve from the same run; `learning_curves.png`
   plots both curves and marks the selected epoch.
3. Test confusion matrix with the class order and axis directions shown above.
4. Baseline/SNN metric comparison after both agreed runs are available.

Do not draw invented curves or use synthetic demonstration results as examples
in the final results section.

## Computational work

| Quantity per heartbeat | Baseline | Meaning |
| --- | --- | --- |
| Dense MACs | 8,772 | Analytical forward-pass count |
| Bias additions | 36 | Analytical forward-pass count |
| ReLU activations | 34 | Analytical forward-pass count |
| Measured latency | PENDING | Requires a defined timing procedure |
| Measured energy | Not measured | Cannot be inferred from MACs alone |

For an SNN comparison, obtain its timestep/encoding settings and actual event
counts from Role 2. MACs, additions, neuron updates and encoding costs are distinct
categories. Parameter matching alone establishes neither equal computation nor
energy savings. Timing or energy experiments require a common agreed procedure.

## Results paragraph to complete

“Using [actual shared protocol] and checkpoint [identifier, selection rule], the
baseline achieved [balanced accuracy], [abnormal recall], [precision] and [F1]
on [N] held-out test beats from [patient split]. The SNN achieved [team results]
under the same evaluation protocol. The baseline requires 8,772 analytical MACs
per beat, plus 36 bias additions and 34 ReLUs. [Measured or explicitly limited
comparison].”

Leave this paragraph unfilled until the evidence exists.
