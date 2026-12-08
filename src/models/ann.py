"""Original and optimized morphology MLPs for binary ECG classification."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, TypedDict

import torch
from torch import Tensor, nn

from .options import ModelOptions


INPUT_LENGTH = 256
HIDDEN_UNITS = 34
NUM_CLASSES = 2

# The shared contract retains zero-valued SNN counters for the ANN.
STATS_PER_BEAT: Mapping[str, int] = MappingProxyType(
    {
        "input_spikes": 0,
        "hidden1_spikes": 0,
        "hidden2_spikes": 0,
        "event_synaptic_acs": 0,
        "dense_macs": INPUT_LENGTH * HIDDEN_UNITS + HIDDEN_UNITS * NUM_CLASSES,
        "bias_adds": HIDDEN_UNITS + NUM_CLASSES,
        "neuron_updates": 0,
        "encoder_steps": 0,
    }
)

# ReLU operations are outside the shared eight-counter contract.
RELU_ACTIVATIONS_PER_BEAT = HIDDEN_UNITS


class BaselineOutput(TypedDict):
    """Return type shared by the baseline and the spiking model."""

    logits: Tensor
    stats: dict[str, Tensor]


def cost_per_heartbeat() -> dict[str, int]:
    """Return the analytical inference cost of one heartbeat.

    Includes the dense multiply-accumulates, bias additions and ReLU
    activations. Batch size and input values do not affect these counts.
    """
    return {
        "dense_macs": STATS_PER_BEAT["dense_macs"],
        "bias_adds": STATS_PER_BEAT["bias_adds"],
        "relu_activations": RELU_ACTIVATIONS_PER_BEAT,
    }


class BaselineMLP(nn.Module):
    """Two-layer MLP mapping a heartbeat window to normal/abnormal logits.

    Architecture: ``Flatten -> Linear(256, 34) -> ReLU -> Linear(34, 2)``,
    with biases in both linear layers (8,808 trainable parameters). The model
    applies no input normalization and no softmax; logits are intended for
    ``nn.CrossEntropyLoss``. Device and dtype placement are the caller's
    responsibility.
    """

    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(INPUT_LENGTH, HIDDEN_UNITS, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(HIDDEN_UNITS, NUM_CLASSES, bias=True)

    def forward(
        self, x: Tensor, collect_stats: bool = False
    ) -> BaselineOutput:
        """Return raw logits and optional per-heartbeat operation counts.

        Args:
            x: Floating-point tensor of shape ``[B, 1, 256]`` on the model's
                device, with a dtype matching the model or an active autocast.
            collect_stats: If true, populate ``stats`` with the eight shared
                counters as detached ``int64`` tensors of shape ``[B]`` on the
                logits' device. Integer storage keeps counts exact under
                reduced-precision inference.

        Returns:
            ``{"logits": Tensor[B, 2], "stats": dict[str, Tensor]}``. Logits
            keep their autograd graph; ``stats`` is empty when disabled.

        Raises:
            TypeError: If ``x`` is not a tensor or is not floating point.
            ValueError: If ``x`` does not have shape ``[B, 1, 256]``.
        """
        if not isinstance(x, Tensor):
            raise TypeError(
                "Expected x to be a torch.Tensor of shape [B, 1, 256]."
            )
        if x.ndim != 3 or tuple(x.shape[1:]) != (1, INPUT_LENGTH):
            raise ValueError(
                f"Expected x with shape [B, 1, {INPUT_LENGTH}]; "
                f"received {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError(
                f"Expected floating-point ECG input; received {x.dtype}."
            )

        logits = self.fc2(self.relu(self.fc1(self.flatten(x))))

        stats: dict[str, Tensor] = {}
        if collect_stats:
            batch_size = x.shape[0]
            stats = {
                name: torch.full(
                    (batch_size,),
                    count,
                    dtype=torch.int64,
                    device=logits.device,
                )
                for name, count in STATS_PER_BEAT.items()
            }
        return {"logits": logits, "stats": stats}


def rhythm_head():
    """Start the rhythm ablation with zero contribution to the waveform logits."""
    layer = nn.Linear(5, 2, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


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


class OptimizedANN(StudyANN):
    """Original morphology MLP with 0.15 hidden activation dropout."""

    OPTIONS = ModelOptions(dropout=.15)

    def __init__(self):
        super().__init__(False, self.OPTIONS)
