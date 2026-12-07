"""Two-layer leaky integrate-and-fire network and rate aggregation."""

import snntorch
from snntorch import surrogate
import torch
from torch import nn

from data import WINDOW
from snn import SpikingHeartbeatClassifier

from .ann import rhythm_head
from .encoding import simulation_steps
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
        # Keep the passive decay over a fixed physical interval.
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
        """Return logits, optionally with hidden rasters [B,T,H]."""
        if events.ndim != 3 or events.shape[1:] != (self.steps, 2):
            raise ValueError(f"Expected encoded [B,{self.steps},2] events.")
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
    """Aggregate [B,T,H] rasters into the selected rate representation."""
    rates = spikes.reshape(len(spikes), bins, -1, spikes.shape[-1]).mean(2)
    if variant == "snn_bins_unordered":
        rates = rates.sort(dim=1, stable=True).values
    if variant == "snn_bins_repeated":
        rates = rates.mean(dim=1, keepdim=True).expand(-1, bins, -1)
    return rates.flatten(1)


def spike_rate_penalty(first, second):
    """Weight the two hidden layers equally by their per-neuron step rates."""
    return (first.mean() + second.mean()) * .5
