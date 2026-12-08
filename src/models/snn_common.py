"""Two-layer leaky integrate-and-fire network and rate aggregation."""

import snntorch
from snntorch import surrogate
import torch
from torch import nn

from ..data.mitbih import WINDOW

from .ann import rhythm_head
from .encoding import delta_encode, simulation_steps
from .options import DEFAULT, uses_rhythm


class RectangularSpike(torch.autograd.Function):
    """Strict hard spike with a rectangular surrogate of area 0.08."""

    @staticmethod
    def forward(ctx, voltage):
        ctx.save_for_backward(voltage)
        return (voltage > 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad):
        (voltage,) = ctx.saved_tensors
        return .2 * grad * (voltage.abs() < .2)


class SpikingHeartbeatClassifier(nn.Module):
    """2 -> 128 LIF -> 64 LIF -> 2 scores, averaged over 256 steps.

    snnTorch's subtract reset uses its explicit default reset_delay=True.
    Beta and threshold are buffers, not trainable parameters. Each forward
    starts both membranes at zero and discards their state afterwards.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 128)
        self.lif1 = snntorch.Leaky(
            beta=0.9, threshold=1.0, reset_mechanism="subtract",
            spike_grad=surrogate.fast_sigmoid(slope=25),
            learn_beta=False, learn_threshold=False, reset_delay=True,
        )
        self.fc2 = nn.Linear(128, 64)
        self.lif2 = snntorch.Leaky(
            beta=0.9, threshold=1.0, reset_mechanism="subtract",
            spike_grad=surrogate.fast_sigmoid(slope=25),
            learn_beta=False, learn_threshold=False, reset_delay=True,
        )
        self.fc3 = nn.Linear(64, 2)

    def forward(self, x, collect_stats=False):
        """Preserve the historical per-step affine sum for official checkpoints."""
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


class DevelopmentSNN(SpikingHeartbeatClassifier):
    """Project pre-encoded [B,T,2] input through two LIF layers."""

    def __init__(self, variant, options=DEFAULT):
        super().__init__()
        self.variant = variant
        self.width = options.width
        self.steps = simulation_steps(options)
        h1, h2 = self.width
        self.bins = options.bins or (4 if variant.startswith("snn_bins") else 1)
        if self.width != DEFAULT.width:
            self.fc1 = nn.Linear(2, h1)
            self.fc2 = nn.Linear(h1, h2)
            self.fc3 = nn.Linear(h2, 2)
        # Preserve total passive membrane decay when changing the number of time steps.
        beta = options.beta ** (WINDOW / self.steps)
        if (beta, options.neuron_threshold, options.reset, options.surrogate_kind,
            options.slope, options.learn_beta) != (.9, 1., "subtract", "fast", 25., False):
            spike_grad = (RectangularSpike.apply if options.surrogate_kind == "rect"
                          else surrogate.fast_sigmoid(slope=options.slope))
            self.lif1 = snntorch.Leaky(beta, threshold=options.neuron_threshold,
                                      reset_mechanism=options.reset, spike_grad=spike_grad,
                                      learn_beta=options.learn_beta, reset_delay=True)
            self.lif2 = snntorch.Leaky(beta, threshold=options.neuron_threshold,
                                      reset_mechanism=options.reset, spike_grad=spike_grad,
                                      learn_beta=options.learn_beta, reset_delay=True)
        if variant == "snn_no_bias":
            for layer in (self.fc1, self.fc2):
                layer.register_parameter("bias", None)
        if variant == "snn_zero_bias" or options.snn_bias in ("zero", "capped"):
            for layer in (self.fc1, self.fc2):
                nn.init.zeros_(layer.bias)
        if self.bins > 1:
            original = self.fc3
            self.fc3 = nn.Linear(self.bins * h2, 2)
            # Equal bin weights recover the global-rate readout at initialization.
            with torch.no_grad():
                self.fc3.weight.copy_(original.weight.repeat(1, self.bins) / self.bins)
                self.fc3.bias.copy_(original.bias)
        if uses_rhythm(variant, options):
            self.rhythm = rhythm_head()
        self.bias_cap = .03 if options.snn_bias == "capped" else None

    @torch.no_grad()
    def constrain(self):
        if self.bias_cap is not None:
            for layer in (self.fc1, self.fc2):
                layer.bias.clamp_(-self.bias_cap, self.bias_cap)

    def forward(self, events, rr=None, *, traces=False):
        """Return logits and optional [B, T, H] spike rasters for independent beats."""
        if events.ndim != 3 or events.shape[1:] != (self.steps, 2):
            raise ValueError(f"Expected encoded [B,{self.steps},2] events.")
        # Batch the input projection across time before running the LIF recurrence.
        current = self.fc1(events.transpose(0, 1).contiguous()).unbind(0)
        h1, h2 = self.width
        mem1 = events.new_zeros((len(events), h1))
        mem2 = events.new_zeros((len(events), h2))
        hidden1, hidden2 = [], []
        for i in current:
            spikes1, mem1 = self.lif1(i, mem1)
            spikes2, mem2 = self.lif2(self.fc2(spikes1), mem2)
            hidden2.append(spikes2)
            if traces:
                hidden1.append(spikes1)

        # Averaging commutes with the affine readout.
        second = torch.stack(hidden2, dim=1)
        logits = self.fc3(readout_rates(second, self.bins, self.variant))
        if rr is not None:
            logits = logits + self.rhythm(rr)
        self.lif1.reset_mem()
        self.lif2.reset_mem()
        if traces:
            return logits, torch.stack(hidden1, dim=1), second
        return logits


def readout_rates(spikes, bins, variant):
    """Average equal-duration bins of [B, T, H] spikes into [B, bins * H].

    Sorting removes bin order for each neuron. Repeating the global mean
    removes bin differences while retaining the same readout width.
    """
    rates = spikes.reshape(len(spikes), bins, -1, spikes.shape[-1]).mean(2)
    if variant == "snn_bins_unordered":
        rates = rates.sort(dim=1, stable=True).values
    if variant == "snn_bins_repeated":
        rates = rates.mean(dim=1, keepdim=True).expand(-1, bins, -1)
    return rates.flatten(1)


def spike_rate_penalty(first, second):
    """Weight the two hidden layers equally by their per-neuron step rates."""
    return (first.mean() + second.mean()) * .5
