# Baseline methods — report-ready draft

Our conventional classifier is a two-layer multilayer perceptron. Each
normalized single-lead heartbeat window has shape 1 × 256. After flattening,
a fully connected layer maps 256 inputs to 34 hidden units, followed by ReLU
and a two-output linear layer. The outputs are raw normal/abnormal logits;
no softmax is applied before cross-entropy. The model contains
256×34 + 34 + 34×2 + 2 = **8,808 trainable parameters**.

The integration uses the team's shared `fit()` from commit
`32a72785e40b87faf9e4de5f8e3adf7b588d8e57`. It uses Adam (initial learning
rate 0.001) and class-weighted cross-entropy. For class c, the weight is
N/(2 n_c), where n_c is the retained training-split class count and N is the
sum of the two counts. Each batch loss is the sum of weighted losses divided
by the sum of its target-class weights. The printed epoch loss aggregates the
same numerator and denominator over all training batches. Seed 42 is used
for initialization and data ordering in the Role 3 entry point.

At this inspected revision the trainer saves the **final epoch**, not the best
validation epoch. The earlier plan's validation balanced-accuracy selection and
patience-five early stopping remain unresolved team dependencies. Consequently,
final training duration and checkpoint-selection claims must be updated after
Role 4 confirms or implements the common protocol.

The analytical forward cost is 256×34 + 34×2 = **8,772 MACs** per heartbeat,
plus **36 bias additions** and **34 ReLU activations**. These counts exclude
training, preprocessing, memory transfers and hardware overhead. A MAC is
reported as one multiply-accumulate, not implicitly as one FLOP. They are not
measurements of energy, battery life, latency, or proof of an SNN efficiency gain.
The existing optional statistics instrumentation is retained.

## Evidence available now

Software tests exercise model shape/output contracts, parameter and operation
counts, and compatibility with the unchanged shared trainer. Synthetic fixture
training verifies finite gradients, parameter changes, checkpoint structure and
reload agreement. These fixtures contain no ECG evidence.

**Real-data smoke training, final training, learning curves, confusion matrix,
balanced accuracy, abnormal recall, precision and F1 remain pending.** No results
from earlier independent local experiments are reused as shared-pipeline results.
After the team's real-data run, insert the actual split/counts, normalization
provenance, selected protocol/checkpoint and measured metrics here. Compare the
baseline and SNN only under the same agreed data and evaluation protocol.
