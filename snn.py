"""Role 2: fixed-v1 delta encoder and spiking ECG classifier."""

import torch
from torch import nn
import snntorch as snn
from snntorch import surrogate


def delta_encode(x: torch.Tensor) -> torch.Tensor:
    """Encode [B,1,256] ECG windows as [B,256,2] rising/falling events.

    Each window starts at its own first sample, with no event at t=0.
    An event updates the reference to the current sample, even for a large
    jump: at most one event is emitted at each time step.
    """
    if x.ndim != 3 or x.shape[1:] != (1, 256) or x.shape[0] == 0:
        raise ValueError("Expected a nonempty ECG batch shaped [B,1,256].")
    if x.dtype != torch.float32:
        raise ValueError("Expected float32 ECG inputs.")
    if not torch.isfinite(x).all():
        raise ValueError("ECG inputs must be finite.")
    with torch.no_grad():
        signal = x[:, 0]
        reference = signal[:, 0].clone()
        events = x.new_zeros((x.shape[0], 256, 2))
        for t in range(1, 256):
            difference = signal[:, t] - reference
            rising = difference >= 0.1
            falling = difference <= -0.1
            events[:, t, 0] = rising
            events[:, t, 1] = falling
            reference = torch.where(rising | falling, signal[:, t], reference)
    return events


class SpikingHeartbeatClassifier(nn.Module):
    """2 -> 128 LIF -> 64 LIF -> 2 scores, averaged over 256 steps.

    snnTorch's subtract reset uses its explicit default reset_delay=True.
    Beta and threshold are buffers, not trainable parameters. Each forward
    starts both membranes at zero and discards their state afterwards.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 128)
        self.lif1 = snn.Leaky(
            beta=0.9, threshold=1.0, reset_mechanism="subtract",
            spike_grad=surrogate.fast_sigmoid(slope=25),
            learn_beta=False, learn_threshold=False, reset_delay=True,
        )
        self.fc2 = nn.Linear(128, 64)
        self.lif2 = snn.Leaky(
            beta=0.9, threshold=1.0, reset_mechanism="subtract",
            spike_grad=surrogate.fast_sigmoid(slope=25),
            learn_beta=False, learn_threshold=False, reset_delay=True,
        )
        self.fc3 = nn.Linear(64, 2)

    def forward(self, x, collect_stats=False):
        return self._run(x, collect_stats=collect_stats, collect_traces=False)

    @torch.no_grad()
    def spike_traces(self, x):
        """Return detached per-neuron activity for diagnostic plots only.

        The runner's forward interface stays unchanged. Trace collection is
        opt-in because retaining rasters for every beat would be expensive.
        """
        return self._run(x, collect_stats=True, collect_traces=True)

    def _run(self, x, *, collect_stats, collect_traces):
        events = delta_encode(x)
        mem1 = x.new_zeros((x.shape[0], 128))
        mem2 = x.new_zeros((x.shape[0], 64))
        scores = x.new_zeros((x.shape[0], 2))
        if collect_stats:
            hidden1 = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
            hidden2 = torch.zeros_like(hidden1)
        if collect_traces:
            traces1, traces2 = [], []

        for t in range(256):
            spk1, mem1 = self.lif1(self.fc1(events[:, t]), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            scores = scores + self.fc3(spk2)
            if collect_stats:
                hidden1 += spk1.detach().sum(dim=1).to(torch.int64)
                hidden2 += spk2.detach().sum(dim=1).to(torch.int64)
            if collect_traces:
                traces1.append(spk1.detach())
                traces2.append(spk2.detach())

        # snnTorch also keeps references to the supplied membranes internally.
        # Clear these without detaching the graph used by the returned logits.
        self.lif1.reset_mem()
        self.lif2.reset_mem()
        stats = {}
        if collect_stats:
            input_spikes = events.sum(dim=(1, 2)).to(torch.int64)
            constant = lambda n: torch.full_like(input_spikes, n)
            stats = {
                "input_spikes": input_spikes,
                "hidden1_spikes": hidden1,
                "hidden2_spikes": hidden2,
                "event_synaptic_acs": 128 * input_spikes + 64 * hidden1 + 2 * hidden2,
                "dense_macs": constant(256 * (2 * 128 + 128 * 64 + 64 * 2)),
                "bias_adds": constant(256 * (128 + 64 + 2)),
                "neuron_updates": constant(256 * (128 + 64)),
                "encoder_steps": constant(255),
            }
        result = {"logits": scores / 256, "stats": stats}
        if collect_traces:
            result["traces"] = {
                "input": events,
                "hidden1": torch.stack(traces1, dim=1),
                "hidden2": torch.stack(traces2, dim=1),
            }
        return result
