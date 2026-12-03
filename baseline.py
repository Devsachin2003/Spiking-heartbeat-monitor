"""Baseline multilayer perceptron for the Spiking Heartbeat Monitor.

The model classifies normalized single-lead (MLII) ECG heartbeat windows from
the MIT-BIH Arrhythmia Database as normal (class 0) or abnormal (class 1). It
serves as the conventional, parameter-matched reference for the spiking neural
network (SNN) classifier and shares the SNN's forward interface:

    model(x, collect_stats=False) -> {"logits": Tensor[B, 2], "stats": dict}

Operation counts reported by the model are analytical, per-heartbeat estimates
of forward-pass work. They are not measurements of latency or energy.

Workflow: Role 1's ``data.get_loaders`` supplies normalized windows; do not
normalize them again here. ``baseline_train.py`` calls Role 4's shared trainer
and evaluator. Use ``python baseline_train.py --check-only`` to audit full data,
then the documented smoke and validation protocols in README_ROLE3.md.
The model owns neither preprocessing nor checkpoint selection. During final
evaluation, use the validation-selected checkpoint and its saved normalizer.
"""

from __future__ import annotations

import random
from types import MappingProxyType
from typing import Mapping, TypedDict

import torch
from torch import Tensor, nn

INPUT_LENGTH = 256
HIDDEN_UNITS = 34
NUM_CLASSES = 2
CLASS_NAMES = ("normal", "abnormal")
DEFAULT_SEED = 42

# Per-heartbeat counts for the eight-key statistics contract shared with the
# SNN. Spike, event and neuron-update fields are zero because the MLP performs
# none of those operations; they are not a claim of zero computational cost.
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

# Reported alongside, not inside, the shared statistics so that the contract
# keeps exactly eight keys for both models.
RELU_ACTIVATIONS_PER_BEAT = HIDDEN_UNITS


class BaselineOutput(TypedDict):
    """Return type shared by the baseline and the spiking model."""

    logits: Tensor
    stats: dict[str, Tensor]


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of scalar parameters with ``requires_grad=True``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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


def seed_everything(
    seed: int = DEFAULT_SEED, deterministic: bool = True
) -> None:
    """Seed Python, NumPy (if installed) and PyTorch random number generators.

    Args:
        seed: Seed applied to every generator.
        deterministic: If true, disable cuDNN autotuning and request
            deterministic cuDNN kernels. This improves run-to-run repeatability
            on one machine but does not guarantee bitwise identity across
            devices or PyTorch versions.
    """
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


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
