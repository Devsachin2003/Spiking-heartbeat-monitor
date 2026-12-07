"""Regression checks for Phase 8 time reduction and operation accounting."""

import numpy as np
import pytest
import torch

from src.data.preprocessing import causal_bandpass
from src.efficiency import compute_cost
from src.models import ModelOptions, build_model
from src.models.encoding import encode, temporal_average
from src.models.snn_common import spike_rate_penalty
from src.settings import read_settings
from snn import delta_encode


@pytest.mark.parametrize("stride", [2, 4])
def test_block_average_and_encoding_prefix(stride):
    raw = torch.arange(256, dtype=torch.float32).reshape(1, 1, 256) / 256
    expected = raw.reshape(1, 1, -1, stride).sum(-1) / stride
    torch.testing.assert_close(temporal_average(raw, stride), expected)
    altered = raw.clone()
    altered[..., 104:] = -2
    torch.testing.assert_close(temporal_average(raw, stride)[..., :104 // stride],
                               temporal_average(altered, stride)[..., :104 // stride])
    events = encode(raw, "snn_bins", ModelOptions(time_stride=stride))
    assert events.shape == (1, 256 // stride, 2)
    assert not events[:, 0].any()
    assert events.sum(-1).max().item() <= 1


def test_unmodified_default_events():
    x = torch.linspace(-.5, .5, 256).reshape(1, 1, -1)
    torch.testing.assert_close(encode(x, "snn_bins"), delta_encode(x))


def test_short_model_keeps_decay_and_backpropagates_activity():
    model = build_model("snn_bins", ModelOptions(time_stride=2, width=(12, 8)))
    value = torch.randn(2, 1, 256)
    events = encode(value, "snn_bins", ModelOptions(time_stride=2))
    assert model.lif1.beta.item() == pytest.approx(.81)
    assert model.lif2.beta.item() == pytest.approx(.81)
    logits, first, second = model(events, traces=True)
    assert first.shape == (2, 128, 12)
    assert second.shape == (2, 128, 8)
    (logits.square().mean() + .2 * spike_rate_penalty(first, second)).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with pytest.raises(ValueError, match="Expected encoded"):
        model(torch.zeros(1, 256, 2))


def test_short_cost_counts_aggregated_readout_once():
    options = ModelOptions(time_stride=2, width=(96, 48))
    cost = compute_cost("snn_bins", 10., 20., 30., options)
    assert cost["dense_macs"] == 128 * (2 * 96 + 96 * 48) + 4 * 48 * 2
    assert cost["neuron_updates"] == 128 * (96 + 48)
    assert cost["encoder_steps"] == 127
    assert cost["rate_adds"] == 124 * 48
    assert cost["temporal_reduction_adds"] == 128
    assert cost["temporal_reduction_divisions"] == 128
    assert cost["binary_input_synaptic_acs"] == 96 * 10
    assert cost["binary_hidden1_synaptic_acs"] == 48 * 20


def test_bandpass30_is_causal():
    source = np.random.default_rng(42).normal(size=(2, 256)).astype(np.float32)
    changed = source.copy()
    changed[:, 104:] = 9
    np.testing.assert_array_equal(causal_bandpass(source, 30.)[:, :104],
                                  causal_bandpass(changed, 30.)[:, :104])


@pytest.mark.parametrize(("model", "settings"), [
    ("ann", '{"activity_weight": 0.2}'),
    ("ann", '{"model": {"time_stride": 2}}'),
    ("snn_bins", '{"model": {"time_stride": 3}}'),
])
def test_invalid_efficiency_options(tmp_path, model, settings):
    path = tmp_path / "settings.json"
    path.write_text('{"' + model + '":' + settings + '}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_settings(path, [model])


def test_intermediate_grid_samples_original_window():
    from experimental.models import time_grid

    options = ModelOptions(time_steps=192, width=(112, 56))
    x = torch.arange(256, dtype=torch.float32).reshape(1, 1, 256)
    reduced = time_grid(x, options)
    expected = ((torch.arange(192) + .5) * (256 / 192) - .5).reshape_as(reduced)
    torch.testing.assert_close(reduced, expected)
    events = encode(x, "snn_bins", options)
    model = build_model("snn_bins", options)
    assert model.lif1.beta.item() == pytest.approx(.9 ** (4 / 3))
    assert events.shape == (1, 192, 2)
    assert model(events).shape == (1, 2)

