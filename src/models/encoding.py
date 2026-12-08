"""Temporal sampling and signed ECG event encoding."""

import torch
from torch import nn

from ..data.mitbih import WINDOW

from .options import DEFAULT, input_encoder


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
    return _threshold_events(x, .1, residual=False)


def threshold_encode(x, threshold, *, residual=False):
    """Encode threshold crossings as [B, T, 2] rising/falling events,
    with at most one event per sample.
    """
    if not residual and threshold == .1 and x.shape[-1] == WINDOW:
        return delta_encode(x)
    return _threshold_events(x, threshold, residual=residual)


def _threshold_events(x, threshold, *, residual):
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
                # Advance by one threshold to carry any overshoot to the next sample.
                reference = reference + threshold * (rising.to(x.dtype) - falling.to(x.dtype))
            else:
                reference = torch.where(rising | falling, signal[:, t], reference)
    return events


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
    """Resample [B, 1, 256] over the same beat duration.

    Linear interpolation places samples at the centers of equal-width output bins.
    Stride-based reduction averages complete blocks of original samples.
    """
    if options.time_steps is not None:
        return nn.functional.interpolate(x, size=options.time_steps, mode="linear", align_corners=False)
    return temporal_average(x, options.time_stride)


def encode(x, variant, options=DEFAULT):
    if variant.startswith("ann"):
        return x
    x = time_grid(x, options)
    encoder = input_encoder(variant, options)
    if encoder == "current":
        signed = x.transpose(1, 2)
        return torch.cat([signed.relu(), (-signed).relu()], dim=2)
    return threshold_encode(x, options.delta_threshold, residual=encoder == "residual")
