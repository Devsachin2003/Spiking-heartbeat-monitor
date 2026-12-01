# Understanding and presenting your Role 3 contribution

## Your contribution in plain language

You built a conventional neural network to provide a reference for the team's
spiking neural network. Both are intended to classify a heartbeat window as
normal or abnormal. Your implementation and synthetic compatibility checks are
complete. The shared data and trainer are available; the selected baseline checkpoint and held-out results are now available.

## Follow one batch through the model

An input of shape [B,1,256] contains B heartbeat windows, one channel per window,
and 256 samples. Flatten removes the channel dimension and produces [B,256].
The first linear layer produces [B,34]. ReLU replaces negative hidden values with
zero. The last linear layer produces [B,2]: one raw score (logit) per class.
The model returns those scores and an optional statistics dictionary.

The model does not identify heartbeat boundaries or normalize the raw ECG.
Those are preprocessing responsibilities. It also has no recurrent state,
spike encoding or membrane dynamics.

## Explain the numbers

| Layer | Weights | Biases | Total parameters |
| --- | ---: | ---: | ---: |
| Linear 256 → 34 | 8,704 | 34 | 8,738 |
| Linear 34 → 2 | 68 | 2 | 70 |
| Total | 8,772 | 36 | 8,808 |

ReLU and Flatten have no trainable parameters. For one heartbeat, each weight
contributes one multiply-accumulate in the dense layers: 8,772 MACs. The bias
adds and ReLUs are reported separately. These are inference counts, not training
cost or measurements of hardware energy.

## What happens during training

Role 4's fit() gets a batch, obtains logits, computes weighted cross-entropy,
backpropagates the loss and uses Adam to update model parameters. This repeats
for every training batch and epoch. An epoch is one pass through the loader.
A batch is a small group processed together. Learning rate controls the scale
of updates; the shared default is 0.001.

Cross-entropy consumes raw logits. Applying softmax before this loss would not
match the current training contract. Softmax may be used later to interpret
scores as probabilities, but those probabilities are not automatically calibrated.

Training class weights are N/(2*n_c). A rarer class gets a larger weight to
increase its contribution to the loss. Counts must come from all retained
training beats. Weighted loss does not guarantee improved recall or balanced
accuracy; those outcomes must be measured.

## Why the checks matter

- Shape checks catch incompatible inputs before training starts.
- Patient separation helps prevent evaluation on patients seen in training.
- A training-only normalizer avoids using held-out statistics during fitting.
- A fixed seed helps reproduce initialization and data order on a given setup.
- Finite gradients and changed parameters show that the optimization path works.
- Reload agreement shows that saved weights reproduce the same model output.
- Synthetic fixtures establish software behavior, not ECG classification quality.

## Why accuracy alone is insufficient

If one class dominates, a model that predicts only that class can have high
ordinary accuracy. Balanced accuracy gives equal weight to the recall of each
class. Abnormal recall asks how many abnormal beats were found; precision asks
how many predicted abnormal beats were actually abnormal. F1 summarizes the
precision/recall tradeoff. The confusion matrix shows the underlying counts.

## Checkpoint selection

The shared trainer selects by validation balanced accuracy and stops after five
epochs without improvement, up to 30 epochs. Ties keep the earlier checkpoint.
The smoke protocol intentionally saves one-epoch diagnostic weights instead.
Validation guides selection; the test set is reserved for final evaluation and
is not used to choose epochs or tune settings.

## A short presentation script

“My contribution is the conventional baseline for our spiking heartbeat study.
It takes a 256-sample heartbeat window and uses a 34-unit hidden layer to produce
two class scores. The model has 8,808 trainable parameters. I integrated it with
the shared training function and added checks for data compatibility, gradients,
weight updates and checkpoint reloads. The latest checks are recorded in
verification/role3-workflow.json, including actual data and smoke verification.
The final baseline achieved 55.33% test balanced accuracy and 30.07% abnormal
recall, so it generalizes poorly. The analytical
forward cost is 8,772 MACs per heartbeat, plus bias additions and ReLUs. We will
compare classification results under a common data and training protocol, and
keep operation estimates distinct from measured energy.”

## Questions you should be able to answer

**Why 34 hidden units?** It is the existing agreed baseline architecture. The
model was designed as the conventional reference; exact matching to the final
SNN must be checked against Role 2's implementation.

**Have you proved that it detects abnormal beats well?** No. Test balanced accuracy is 55.33% and abnormal recall is 30.07%; the
completed experiment shows weak generalization.

**Does lower operation count mean lower energy?** Not by itself. Hardware,
memory access, encoding and neuron-update costs also matter.

**What do you need next?** Give the final prediction CSV to Role 1 for error analysis and the
metrics/figures to Role 4. The baseline experiment and results section are complete.

**Do you need the SNN to start baseline training?** No. Baseline training can
proceed now. The final comparison needs Role 2's selected model and shared results.
