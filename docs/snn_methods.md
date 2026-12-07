# Spiking neural network methods

## Delta encoding

The classifier receives MLII ECG heartbeat windows with 256 samples, normalized
using the training split's global mean and population standard deviation. For
each window, the encoder initializes a reference to the first sample and emits
no event at that sample. For each later sample x[t], it compares x[t] with the
reference. A difference of at least +0.1 normalized units emits a rising event
`[1,0]`; a difference of at most -0.1 emits a falling event `[0,1]`. Otherwise
it emits `[0,0]`. On either event, the reference becomes x[t]. Large differences
still emit only one event per time step. Consequently, a heartbeat has at most
255 input events, and slow changes can accumulate until they cross the threshold.

The reference is independent for every heartbeat. The encoder is deterministic
and has no trainable parameters. Its binary events feed the first linear layer;
gradient propagation through the encoder is unnecessary for training the
network's linear weights.

## Network and neuron dynamics

At each of 256 time steps the event pair passes through a biased linear layer
with 128 outputs, a leaky integrate-and-fire (LIF) layer, a biased linear layer
with 64 outputs, another LIF layer, and a biased linear readout with two outputs.
All linear weights and biases are trainable. Parameter counts are:

| Layer | Weights | Biases | Total |
|---|---:|---:|---:|
| 2 to 128 | 256 | 128 | 384 |
| 128 to 64 | 8,192 | 64 | 8,256 |
| 64 to 2 | 128 | 2 | 130 |
| Total | 8,576 | 194 | 8,770 |

Both LIF layers use fixed decay beta=0.9 and threshold theta=1.0. This
implementation uses snnTorch 1.0.0's subtract reset with `reset_delay=True`.
In each layer, the update is `u[t] = 0.9*u[t-1] + current[t] - theta*R[t-1]`,
where R[t-1] indicates whether the previous membrane exceeded threshold. The
current spike is determined by whether u[t] exceeds theta. The guide specifies
subtract reset but does not specify reset timing; delayed subtraction is an
explicit implementation choice using the library default. Both membranes start
at zero for each heartbeat and their stored states are discarded after each
forward call. Even at t=0, when the encoder emits no event, biases contribute
to the neuron updates.

The readout produces two raw class scores at every time step. Their temporal
mean forms the final logits, shaped `[B,2]`. The model does not apply softmax
before weighted cross-entropy. Class 0 denotes normal and class 1 abnormal.

## Surrogate-gradient learning

Forward propagation uses binary spikes. During backpropagation, the fast-sigmoid
surrogate replaces the spike derivative with
`1 / (1 + 25*abs(u - theta))**2`. Gradients propagate through all 256 recurrent
steps; there is no truncation within a heartbeat. Membrane decay and threshold
remain non-trainable buffers, preserving the planned parameter count.

The team protocol calls for seed 42, batch size 64, Adam with learning rate
0.001 and zero weight decay, and class weights `N_train/(2*class_count)`.
For the full training split, class counts are `[51961,15086]`. The final
experiment must select checkpoints using validation balanced accuracy, stop
after five epochs without improvement, and use at most 30 epochs. If required,
the only second learning rate allowed by the guide is 0.0003. The default
trial's declining validation scores prompted that second trial, and the
strongest validation checkpoint across the two trials was selected before
held-out evaluation.

## Activity and computational cost

The model optionally returns per-heartbeat counts of input events and spikes in
both hidden layers. Assuming event-driven synaptic execution, synaptic additions
are estimated as `128*input_spikes + 64*hidden1_spikes + 2*hidden2_spikes`.
These estimates include the synaptic readout but exclude biases and neuron work,
which are counted separately.

Dense simulation evaluates every layer at every time step, yielding 2,195,456
MACs, 49,664 bias additions, 49,152 neuron updates and 255 encoder comparison
steps per heartbeat. Averaging the 256 two-class readouts additionally requires
510 nontrivial additions and two divisions per heartbeat. These are analytical
operation counts. Neither sparse operation estimates nor dense simulation
runtime establish energy consumption or wearable battery life.

Spike plots display the normalized ECG, input events and hidden-layer rasters
for one normal and one abnormal training example. Activity histograms use a
seeded subset of up to 512 training beats. These are diagnostics; they are not
held-out classification results.

## Results and limitations

The selected SNN used learning rate 0.0003 and epoch 1, with validation
balanced accuracy of 78.80%. On 20,224 held-out beats it reached 45.56%
balanced accuracy and 7.13% abnormal recall. The baseline reached 55.33%
balanced accuracy and 30.07% abnormal recall on the same beats. The
[final handoff](../results/role2/README.md) documents selection, operation
counts and the concentration of errors by recording and annotation.

The SNN has nearly the same parameter count as the planned baseline but uses a
different architecture and input representation. Delta encoding discards
subthreshold changes and absolute signal level; one event per sample also
discards the magnitude of large jumps. The 256-step SNN required about 250
times the baseline's dense MAC count per beat. Event-driven synaptic additions
are reported separately under their own execution assumptions.
Patient and beat-type differences across the fixed splits further limit
generalization claims. This is an educational classification experiment, with
no evidence establishing clinical suitability.

## References

- Team implementation guide, slides 2, 4, 6, 14, 16 and 17.
- [snnTorch Leaky neuron documentation](https://snntorch.readthedocs.io/en/latest/snn.neurons_leaky.html).
- [snnTorch fast-sigmoid surrogate documentation](https://snntorch.readthedocs.io/en/latest/snntorch.surrogate.html#snntorch.surrogate.FastSigmoid).
