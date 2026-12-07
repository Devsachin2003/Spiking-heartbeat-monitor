# Final Role 3 baseline results

The conventional baseline is finalized on the team's shared data and trainer.
Its selected checkpoint is epoch 1 at learning rate 0.0003. The held-out result
shows weak generalization: **55.33% balanced accuracy**
and **30.07% abnormal recall**. Overall accuracy is higher
because most test beats are normal. These results are not evidence of a clinically
reliable detector or of an energy/battery advantage.

## Selection before test

| Learning rate | Epochs run | Selected epoch | Validation balanced accuracy |
| --- | ---: | ---: | ---: |
| 0.001 | 9 | 4 | 79.69% |
| 0.0003 | 6 | 1 | 80.79% |

The first trial's validation score fluctuated and declined while training loss
fell. This justified the single permitted lower-learning-rate trial; the decision
was recorded before that trial. The lower-rate run won on validation. The
selection record was written before the one official held-out evaluation. No
architecture, hyperparameter or checkpoint changes followed test inspection.
Selection uses maximum validation balanced accuracy, earliest epoch on ties,
and default learning rate on a cross-trial tie. The two-trial budget is exhausted.

## Classification metrics

| Metric | Validation (13,408 beats) | Test (20,224 beats) |
| --- | ---: | ---: |
| Balanced accuracy | 80.79% | 55.33% |
| Abnormal recall | 96.91% | 30.07% |
| Abnormal precision | 82.79% | 18.18% |
| Abnormal F1 | 89.30% | 22.66% |
| Overall accuracy | 85.20% | 74.25% |

Test confusion matrix, true labels in rows and predictions in columns:

| | Predicted normal | Predicted abnormal |
| --- | ---: | ---: |
| True normal | 14,254 | 3,433 |
| True abnormal | 1,774 | 763 |

![Test confusion matrix](../results/role3/confusion_matrix.png)

The baseline misses 1,774 of 2,537 abnormal test beats and raises 3,433 false
alarms among 17,687 normal beats. Balanced accuracy drops by 25.46 percentage
points from validation to test. Abnormal recall falls from 96.91% to 30.07%,
while normal recall rises from 64.67% to 80.59%. Abnormal beats make up 63.7% of
validation and 12.5% of test. This prevalence shift affects ordinary accuracy
and precision. Balanced accuracy weights both recalls equally, so the drop
reflects the large decline in abnormal recall despite higher normal recall.

### Where the baseline makes errors

We joined the [saved test predictions](../results/role3/test/predictions.csv) to
the full-data manifest by `beat_id`. The baseline flags ventricular premature
beats (`V`) much more often than atrial premature beats (`A`) or right bundle
branch block beats (`R`) in this test set.

| Test annotation | Abnormal beats | Detected | Missed | Detection rate |
| --- | ---: | ---: | ---: | ---: |
| `V` | 477 | 453 | 24 | 94.97% |
| `A` | 1,492 | 177 | 1,315 | 11.86% |
| `R` | 397 | 32 | 365 | 8.06% |

`A` and `R` account for 1,680 of the 1,774 missed abnormal beats (94.7%).
Records `219` and `117` account for 2,831 of the 3,433 false alarms (82.5%):
2,027 of 2,082 normal beats in `219` and 804 of 1,533 in `117` were flagged.
Validation contains 7,451 `L` or `R` beats, whereas test contains 397 `R` beats
and zero `L` beats. This difference in beat mix makes the validation score a
limited guide to test performance. The table describes associations in this
split. The model uses one heartbeat window without rhythm or RR context, and
the test set covers nine patients. Both limit what we can conclude about why
the model fails or how well it would generalize to another cohort.

![Selected-run learning curves](../results/role3/learning_curves.png)

## Architecture, cost and reproducibility

Architecture: Flatten → Linear(256,34) → ReLU → Linear(34,2), with biases and
raw logits. Parameters: 8,808. Per heartbeat: 8,772 dense MACs, 36 bias additions,
34 ReLU activations. Memory traffic, latency and energy are unmeasured.

Training used seed 42, batch 64, CPU/one thread, weighted cross-entropy, Adam,
zero weight decay, maximum 30 epochs and patience five. The data uses MLII,
256-sample windows, training-only global normalization and the fixed patient
split. Counts: 67,047 train / 13,408 validation / 20,224 test. Both trials and
selected weights were produced by the merged team pipeline, not copied from
prior independent local experiments.

The [portable handoff](../results/role3/README.md) contains the selected checkpoint,
normalization, source/data hashes, histories, original logs, validation/test
predictions and metrics, selection evidence and figures. The current
`python -m src.cli reproduce` command verifies the portable package and
checkpoint. The saved report describes the historical prediction replay.
[Original replay record](../results/study/analyses/historical-verification/role3-final-verification.json)

## Comparison with the final SNN

On the same 20,224 held-out beats, the MLP reached 55.33% balanced accuracy
and 30.07% abnormal recall versus 45.56% and 7.13% for the SNN. The MLP detected
763 abnormal beats and raised 3,433 false alarms. The SNN detected 181 abnormal
beats and raised 2,833 false alarms. Both models missed most abnormal beats.
These results describe the two selected models on the fixed split of nine test
patients. See the [paired comparison](../results/role2/comparison/comparison.md)
for the full metric and operation counts, and the
[record and annotation breakdown](../results/role2/comparison/errors_by_record_and_annotation.csv)
for model-specific error counts.
