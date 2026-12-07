"""Run focused regression checks for optimization inputs and model controls."""

import numpy as np
import torch

from baseline import BaselineMLP, seed_everything

from .data import rr_intervals
from .models import (
    ModelOptions, RectangularSpike, build_model, encode, forward_logits, readout_rates, residual_encode,
)
from .preprocessing import causal_bandpass, transform_windows


def main():
    torch.set_num_threads(1)
    generator = np.random.default_rng(42)
    windows = generator.normal(size=(6, 256)).astype(np.float32)
    mask = np.array([True, True, True, False, False, False])
    altered = windows.copy()
    altered[~mask] += 500
    for method in ("global", "bandpass", "baseline", "robust"):
        x, norm = transform_windows(windows, mask, method)
        y, altered_norm = transform_windows(altered, mask, method)
        assert norm == altered_norm
        np.testing.assert_array_equal(x[mask], y[mask])
    changed = windows.copy()
    changed[:, 120:] = 60
    np.testing.assert_array_equal(causal_bandpass(changed)[:, :120], causal_bandpass(windows)[:, :120])
    samples = np.array([0, 281, 600, 911, 1244, 1541])
    np.testing.assert_allclose(rr_intervals(samples[:4]), rr_intervals(samples)[:4], equal_nan=True)
    event_example = torch.zeros((1, 1, 256))
    event_example[:, :, 16:] = .34
    delta = encode(event_example, "snn")
    residual = residual_encode(event_example)
    assert delta.sum().item() == 1 and residual.sum().item() == 3
    assert residual[0, 16:19, 0].tolist() == [1., 1., 1.]
    assert encode(event_example, "snn", ModelOptions(delta_threshold=.4)).sum().item() == 0
    tensor = torch.tensor([-.2, -.1, 0., .1, .2], requires_grad=True)
    spikes = RectangularSpike.apply(tensor)
    spikes.sum().backward()
    torch.testing.assert_close(spikes, torch.tensor([0., 0., 0., 1., 1.]))
    torch.testing.assert_close(tensor.grad, torch.tensor([0., .2, .2, .2, 0.]))
    rasters = torch.rand(2, 256, 64)
    permuted = rasters.reshape(2, 4, 64, 64)[:, [2, 0, 3, 1]].reshape_as(rasters)
    unordered = "snn_bins_unordered"
    torch.testing.assert_close(readout_rates(rasters, 4, unordered), readout_rates(permuted, 4, unordered))
    assert not torch.allclose(readout_rates(rasters, 4, "snn_bins"), readout_rates(permuted, 4, "snn_bins"))
    repeated = readout_rates(rasters, 4, "snn_bins_repeated").reshape(2, 4, 64)
    torch.testing.assert_close(repeated, rasters.mean(1, keepdim=True).expand_as(repeated))
    seed_everything(42)
    official = BaselineMLP()
    seed_everything(42)
    rhythm = build_model("ann", ModelOptions(rhythm=True))
    x = torch.from_numpy(windows[:2, None])
    torch.testing.assert_close(official(x)["logits"], rhythm(x, torch.ones((2, 5))))
    for name in ("mlp", "gelu", "deep", "temporal"):
        model = build_model("ann", ModelOptions(ann_architecture=name, rhythm=True))
        logits = forward_logits(model, x, torch.zeros((2, 5)))
        logits.sum().backward()
        assert logits.isfinite().all() and logits.shape == (2, 2)
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    model = build_model("snn_bins", ModelOptions(width=(16, 8), rhythm=True, reset="zero",
                                                surrogate_kind="rect", learn_beta=True))
    logits = forward_logits(model, encode(x, "snn"), torch.zeros((2, 5)))
    logits.sum().backward()
    assert logits.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print("Training-only scaling, causal prefixes, readout controls, surrogates and model gradients passed.")


if __name__ == "__main__":
    main()

