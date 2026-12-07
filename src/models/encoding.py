"""Temporal sampling and signed ECG event encoding."""

import torch
from torch import nn

from data import WINDOW
from snn import delta_encode

from .options import DEFAULT, input_encoder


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


def encode(x, variant, options=DEFAULT):
    if variant.startswith("ann"):
        return x
    x = time_grid(x, options)
    encoder = input_encoder(variant, options)
    if encoder == "current":
        signed = x.transpose(1, 2)
        return torch.cat([signed.relu(), (-signed).relu()], dim=2)
    return threshold_encode(x, options.delta_threshold, residual=encoder == "residual")
