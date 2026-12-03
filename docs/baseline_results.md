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
alarms among 17,687 normal beats. Validation balanced accuracy drops by 25.46
percentage points on test. The validation split is 63.7% abnormal versus 12.5%
in test; prevalence affects overall accuracy/precision, while the lower balanced
accuracy also reflects weaker class-specific performance. The model uses one
heartbeat window and no rhythm/RR context. A single patient split and seed limit
generalization claims. Role 1 can investigate patient/subtype differences using
the provided predictions and manifest; causal explanations require that analysis.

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
normalization, source/data hashes, histories, validation/test predictions and
metrics, selection evidence and figures. Run `python scripts/verify_baseline_handoff.py`
after preparing full data to verify every prediction and recompute saved metrics
and operation counts. Verification does not retrain or choose a new model.

## Team completion boundary

Role 3's implementation, real-data integration, final baseline training, selected
checkpoint, held-out results and baseline report section are complete. The SNN
comparison, patient/subtype analysis, combined report and final presentation
remain team work. No final SNN metrics or comparative superiority are claimed here.
