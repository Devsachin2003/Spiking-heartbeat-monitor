# Baseline methods — report-ready draft

The conventional classifier is a two-layer multilayer perceptron. Each normalized
single-lead window has shape 1 × 256. Flattening is followed by Linear(256,34),
ReLU and Linear(34,2), with biases and raw output logits. The model has 8,808
trainable parameters. No softmax is applied before cross-entropy.

The MIT-BIH loader selects MLII by name at 360 Hz and extracts windows
`signal[r-90:r+166]`. Literal N beats are normal; the eleven listed abnormal
symbols are class 1. Other symbols and incomplete windows are excluded. Paced
records 102/104/107/217 are omitted. Patient-disjoint train/validation/test splits
contain 67,047 / 13,408 / 20,224 retained beats. Records 201/202 stay together.
One training-window mean and population standard deviation normalize all splits.
The model performs no additional normalization.

Role 4's shared `fit()` uses Adam, initial lr=0.001, zero weight decay and
class-weighted cross-entropy. For class c, weight is N/(2 n_c), using training
counts [51,961, 15,086]. Batch loss is the sum of weighted losses divided by the
sum of target-class weights; epoch loss aggregates those same quantities.
Role 3 seeds initialization/data order with 42 and uses batches of 64.

Final training uses a maximum of 30 epochs, validation balanced-accuracy
selection and patience-five early stopping. Only a strict improvement replaces
the best checkpoint, so ties retain the earlier epoch. A single lr=0.0003 trial
is permitted when justified by validation behavior, with fresh initialization.
Select the trial by validation balanced accuracy, preferring the default learning
rate on a tie. Report the actual settings and selected epoch from the run records.

The shared evaluator loads selected weights, predicts by argmax of raw logits
and reports softmax abnormal probability, balanced accuracy, abnormal recall,
precision/F1, accuracy and confusion matrix. Rows are true classes, columns
predictions, class order [0,1]. Undefined precision/F1 are zero; absent-class
recall/balanced accuracy are unavailable. Final test evaluation follows selection.

Analytical forward cost is 8,772 MACs, 36 bias additions and 34 ReLU activations
per heartbeat. These exclude preprocessing, training, memory traffic and hardware
overheads, and do not measure energy, latency or battery life. Parameter matching
with the 8,770-parameter SNN does not equalize inductive bias or computation.

## Final evidence

The [workflow record](../results/study/analyses/historical-verification/role3-workflow.json)
describes the original software and real-data smoke checks.
The two final trials ran for 9 and 6 epochs. The lr=0.0003 trial selected epoch 1
with validation balanced accuracy 80.79%, exceeding lr=0.001's 79.69% at epoch 4.
The selected model achieved 55.33% test balanced accuracy and 30.07% abnormal
recall. See `baseline_results.md` for full results and limitations,
`results/role3/` for evidence, and the [original replay record](../results/study/analyses/historical-verification/role3-final-verification.json)
for independent replay of every saved validation/test prediction. No post-test tuning
was performed. The [paired comparison](../results/role2/comparison/comparison.md)
reports the final SNN and baseline metrics on the same held-out beats.
