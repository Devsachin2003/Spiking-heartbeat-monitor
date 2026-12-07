# Role 2: spiking ECG classifier

Benjamin (`benjaminyu14`) owns `snn.py`. This implementation follows slides 2, 4,
6 and 17 of the team plan and uses Faisal's role 1 loader and sample.

## Setup and checks

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests/test_snn.py tests/test_data.py -q
python snn_smoke.py
```

The smoke command trains for one epoch using the committed 256-beat sample,
reloads the checkpoint, and saves `runs/snn_smoke/last.pt` and `smoke.json`.
These outputs are for debugging only. Sample mode has no validation/test set.

## Full-data integration and spike figures

```bash
python data.py --download --prepare --check
python snn_train.py --mode full --epochs 1 --output-dir runs/snn_full_integration
python snn_evidence.py --mode full \
  --checkpoint runs/snn_full_integration/last.pt \
  --output-dir runs/snn_full_integration/figures
```

`snn_train.py` calls the existing shared `train_eval.fit()` without modifying
its training behavior. It records configuration, package versions, source/data
hashes, finite/nonzero gradient counts, updated parameter tensors and a verified
checkpoint reload. It refuses to overwrite an existing run directory. The saved
checkpoint is the final epoch, **not a validation-selected best model**.

`snn_evidence.py` plots one normal and one abnormal training heartbeat, their
rising/falling encoder events and both hidden spike rasters. It also exports
per-beat cost statistics and activity distributions for a deterministic subset
of up to 512 training beats. No validation/test predictions are generated.
The checkpoint and evidence must use the same normalization mode.

See [SNN methods draft](docs/snn_methods.md) for the report section and
[SNN handoff](docs/ROLE2_HANDOFF.md) for integration details and current evidence.
The [verification record](verification/role2/README.md) includes the completed
one-epoch full-data check and three spike figures.

## Shared model interface

```python
from snn import SpikingHeartbeatClassifier

model = SpikingHeartbeatClassifier()
output = model(batch["x"], collect_stats=True)
logits = output["logits"]  # float32 [B,2], raw scores for weighted cross-entropy
stats = output["stats"]    # eight per-beat tensors, each [B]
```

Input is a normalized float32 ECG batch `[B,1,256]`. Encoding compares each
sample with the last event reference, initially the first sample. Differences
at least +0.1 emit a rising event, differences at most -0.1 a falling event.
An event resets the reference to the current sample. The first step emits no
event, and even a large jump emits only one event.

At each of 256 steps the two channels pass through Linear(2,128), LIF,
Linear(128,64), LIF and Linear(64,2), with biases throughout. The raw output
scores are averaged over time. There are exactly 8,770 trainable parameters.

Both LIF layers use beta 0.9, threshold 1.0, subtract reset, and snnTorch's
fast-sigmoid surrogate with slope 25. Beta and threshold are fixed. The plan
does not specify reset timing, so this implementation explicitly uses
snnTorch's default `reset_delay=True`: reset subtraction acts on the following
update. Membranes start at zero for every forward call; the encoder reference
is also local to each window. Gradients propagate through all 256 steps.

References: [snnTorch Leaky](https://snntorch.readthedocs.io/en/latest/snn.neurons_leaky.html)
and [surrogate gradients](https://snntorch.readthedocs.io/en/latest/snntorch.surrogate.html).

## Cost statistics

With `collect_stats=False`, stats is `{}`. When requested it contains
`input_spikes`, `hidden1_spikes`, `hidden2_spikes`, `event_synaptic_acs`,
`dense_macs`, `bias_adds`, `neuron_updates` and `encoder_steps`.

Per beat, event synaptic additions are `128*input_spikes + 64*hidden1_spikes
+ 2*hidden2_spikes`. Dense simulation has 2,195,456 MACs, 49,664 bias additions,
49,152 neuron updates and 255 encoder comparisons. The readout additionally
sums 256 two-element score vectors and divides by 256 (510 nontrivial additions
and 2 divisions per beat); report that work separately from the fixed stats.
Counts are computational estimates, not measured energy or battery life.

## Final experiment

Use the full Role 1 data and the validation-enabled shared runner through
`snn_final.py`. The default trial uses seed 42, batch size 64, and Adam with
learning rate 0.001. The runner selects by validation balanced accuracy with
patience five and a 30-epoch cap.

```bash
python -u snn_final.py train
python snn_final.py select
python snn_final.py export
python scripts/compare_heartbeat_results.py
```

If validation behavior warrants the permitted second learning rate, run
`python -u snn_final.py train --lr 0.0003` before selection and use
`python snn_final.py select --include-lower-lr`. Selection uses validation
scores and keeps the default-rate trial on ties.

The default output root is `runs/snn_final/`. The `selected/` directory
contains `best.pt`, the configuration, normalization, validation history,
and the selection record. Its `evaluation/` subdirectory contains validation
and test predictions, metrics, costs, and training spike plots for that
checkpoint. The comparison command also exports paired errors by recording
and annotation from the held-out manifest.

The completed run is packaged in the [final SNN handoff](results/role2/README.md).
