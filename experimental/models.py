"""Opt-in ECG models, event encoders and analytical forward costs."""

from dataclasses import asdict, dataclass

import snntorch
from snntorch import surrogate
import torch
from torch import nn

from baseline import BaselineMLP, STATS_PER_BEAT
from data import FS, WINDOW
from snn import SpikingHeartbeatClassifier, delta_encode

VARIANTS = ("ann", "ann_rr", "snn", "snn_no_bias", "snn_zero_bias",
            "snn_analog", "snn_residual", "snn_rr", "snn_bins", "snn_bins_unordered",
            "snn_bins_repeated")


@dataclass(frozen=True)
class ModelOptions:
    rhythm: bool = False
    encoder: str = "delta"
    delta_threshold: float = .1
    ann_architecture: str = "mlp"
    dropout: float = 0.
    snn_bias: str = "default"
    beta: float = .9
    neuron_threshold: float = 1.
    reset: str = "subtract"
    surrogate_kind: str = "fast"
    slope: float = 25.
    learn_beta: bool = False
    width: tuple[int, int] = (128, 64)
    bins: int | None = None
    time_stride: int = 1
    time_steps: int | None = None


DEFAULT = ModelOptions()


def uses_rhythm(variant, options):
    return options.rhythm or variant.endswith("_rr")


def input_encoder(variant, options):
    return {"snn_analog": "current", "snn_residual": "residual"}.get(variant, options.encoder)


class StudyANN(BaselineMLP):
    """ANN morphology logits with optional dropout or additive rhythm logits."""

    def __init__(self, rhythm, options):
        super().__init__()
        self.architecture = options.ann_architecture
        self.dropout = nn.Dropout(options.dropout)
        if self.architecture == "deep":
            self.fc1 = nn.Linear(256, 32)
            self.fc2 = nn.Sequential(nn.Linear(32, 14), nn.ReLU(), nn.Dropout(options.dropout),
                                     nn.Linear(14, 2))
        if self.architecture == "temporal":
            del self.fc1, self.fc2
            self.morphology = nn.Sequential(
                nn.Conv1d(1, 24, 7, padding=3), nn.ReLU(), nn.AvgPool1d(4),
                nn.Conv1d(24, 36, 9, padding=4), nn.ReLU(), nn.AvgPool1d(8),
                nn.Flatten(1), self.dropout, nn.Linear(288, 2),
            )
        if self.architecture == "gelu":
            self.relu = nn.GELU()
        self.rhythm = rhythm_head() if rhythm else None

    def forward(self, x, rr=None):
        if self.architecture == "temporal":
            logits = self.morphology(x)
        else:
            logits = self.fc2(self.dropout(self.relu(self.fc1(self.flatten(x)))))
        return logits if rr is None else logits + self.rhythm(rr)


def rhythm_head():
    layer = nn.Linear(5, 2, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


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


def build_model(variant, options=DEFAULT):
    if variant.startswith("ann"):
        rhythm = uses_rhythm(variant, options)
        if not rhythm and options.ann_architecture == "mlp" and options.dropout == 0:
            return BaselineMLP()
        return StudyANN(rhythm, options)
    return DevelopmentSNN(variant, options)


def threshold_encode(x, threshold, *, residual=False):
    """Encode a signed excursion with at most one event per sample."""
    if not residual and threshold == .1 and x.shape[-1] == WINDOW:
        return delta_encode(x)
    with torch.no_grad():
        signal = x[:, 0]
        reference = signal[:, 0]
        steps = signal.shape[-1]
        events = x.new_zeros((len(x), steps, 2))
        for t in range(1, steps):
            delta = signal[:, t] - reference
            rising, falling = delta >= threshold, delta <= -threshold
            events[:, t, 0] = rising
            events[:, t, 1] = falling
            if residual:
                reference = reference + threshold * (rising.to(x.dtype) - falling.to(x.dtype))
            else:
                reference = torch.where(rising | falling, signal[:, t], reference)
    return events


def residual_encode(x):
    return threshold_encode(x, .1, residual=True)


def encoding_name(variant, options=DEFAULT):
    encoder = input_encoder(variant, options)
    if encoder == "current":
        return "signed continuous current"
    name = "residual" if encoder == "residual" else "last-reference"
    return f"binary {name} delta, threshold {options.delta_threshold:g}"


def temporal_average(x, stride):
    """Reduce complete, nonoverlapping blocks, available at each block's end."""
    if stride == 1:
        return x
    return x.reshape(*x.shape[:-1], -1, stride).mean(-1)


def simulation_steps(options):
    return options.time_steps or WINDOW // options.time_stride


def time_grid(x, options):
    """Apply block reduction or sample a uniformly interpolated beat window."""
    if options.time_steps is not None:
        return nn.functional.interpolate(x, size=options.time_steps, mode="linear", align_corners=False)
    return temporal_average(x, options.time_stride)


def spike_rate_penalty(first, second):
    """Weight the two hidden layers equally by their per-neuron step rates."""
    return (first.mean() + second.mean()) * .5


def encode(x, variant, options=DEFAULT):
    if variant.startswith("ann"):
        return x
    x = time_grid(x, options)
    encoder = input_encoder(variant, options)
    if encoder == "current":
        signed = x.transpose(1, 2)
        return torch.cat([signed.relu(), (-signed).relu()], dim=2)
    return threshold_encode(x, options.delta_threshold, residual=encoder == "residual")


def forward_logits(model, x, rr=None):
    if type(model) is BaselineMLP:
        return model(x)["logits"]
    return model(x, rr)


def describe_model(variant, model, options):
    return {
        **asdict(options),
        "rhythm": uses_rhythm(variant, options),
        "actual_encoder": None if variant.startswith("ann") else encoding_name(variant, options),
        "bins": model.bins if isinstance(model, DevelopmentSNN) else None,
        "simulation_steps": model.steps if isinstance(model, DevelopmentSNN) else 0,
        "effective_snn_hz": FS * model.steps / WINDOW if isinstance(model, DevelopmentSNN) else None,
        "effective_beta": options.beta ** (WINDOW / model.steps) if isinstance(model, DevelopmentSNN) else None,
        "readout_control": variant if variant in ("snn_bins_unordered", "snn_bins_repeated") else None,
    }


def compute_cost(variant, input_mean, hidden1_mean, hidden2_mean, options=DEFAULT):
    """Count per-beat dense work and optionally event-based first projections."""
    rhythm = uses_rhythm(variant, options)
    if variant.startswith("ann"):
        arch = options.ann_architecture
        macs, biases, activations = {
            "mlp": (8772, 36, 34),
            "gelu": (8772, 36, 34),
            "deep": (256 * 32 + 32 * 14 + 14 * 2, 48, 46),
            "temporal": (256 * 24 * 7 + 64 * 36 * 24 * 9 + 288 * 2,
                         256 * 24 + 64 * 36 + 2, 256 * 24 + 64 * 36),
        }[arch]
        return {**dict(STATS_PER_BEAT), "dense_macs": macs + 10 * rhythm,
                "bias_adds": biases, "nonlinear_activations": activations,
                "pool_adds": 64 * 24 * 3 + 8 * 36 * 7 if arch == "temporal" else 0,
                "pool_divisions": 64 * 24 + 8 * 36 if arch == "temporal" else 0,
                "rhythm_logit_adds": 2 * rhythm}
    bins = options.bins or (4 if variant.startswith("snn_bins") else 1)
    h1, h2 = options.width
    analog = input_encoder(variant, options) == "current"
    repeated = variant == "snn_bins_repeated"
    steps = simulation_steps(options)
    return {
        "simulation_steps": steps,
        "temporal_reduction_adds": steps if options.time_steps is not None else WINDOW - steps,
        "temporal_reduction_multiplies": 2 * steps if options.time_steps is not None else 0,
        "temporal_reduction_divisions": steps if options.time_stride > 1 else 0,
        "dense_macs": steps * (2 * h1 + h1 * h2) + bins * h2 * 2 + 10 * rhythm,
        "bias_adds": 2 + steps * (0 if variant == "snn_no_bias" else h1 + h2),
        "neuron_updates": steps * (h1 + h2),
        "encoder_steps": steps if analog else steps - 1,
        "rate_adds": (steps - 1 if repeated else steps - bins) * h2,
        "rate_divisions": (bins + repeated) * h2,
        "rate_sorts": h2 if variant == "snn_bins_unordered" else 0,
        "rate_sort_length": bins if variant == "snn_bins_unordered" else 0,
        "rhythm_logit_adds": 2 * rhythm,
        "binary_input_synaptic_acs": None if analog else h1 * input_mean,
        "binary_hidden1_synaptic_acs": h2 * hidden1_mean,
        "hidden2_spikes_per_beat": hidden2_mean,
    }

