"""Fixed-v1 contract, event semantics, state isolation and learning checks."""

import io

import pytest
import torch

from src.models.encoding import delta_encode
from src.models.snn_common import SpikingHeartbeatClassifier


def test_delta_reference_threshold_and_large_jumps():
    x = torch.zeros(2, 1, 256)
    # Cumulative movement must cross the last event reference, not x[t-1].
    x[0, 0, :8] = torch.tensor([0., .0625, .125, .1875, .25, .125, -.5, -.5])
    x[0, 0, 8:] = -.5
    x[1, 0] = 17  # Each window has an independent initial reference.
    events = delta_encode(x)
    assert events.shape == (2, 256, 2)
    assert events[0, :, 0].nonzero().flatten().tolist() == [2, 4]
    assert events[0, :, 1].nonzero().flatten().tolist() == [5, 6]
    assert events[1].sum() == 0
    # Threshold equality must emit in both directions.
    x.zero_()
    x[0, 0, 1:] = .1
    x[1, 0, 1:] = -.1
    events = delta_encode(x)
    assert events[0, 1].tolist() == [1, 0]
    assert events[1, 1].tolist() == [0, 1]
    assert events.sum() == 2


@pytest.mark.parametrize("x", [torch.zeros(1, 256), torch.zeros(0, 1, 256),
                                torch.zeros(1, 1, 256, dtype=torch.float64),
                                torch.full((1, 1, 256), float("nan"))])
def test_reject_invalid_input(x):
    with pytest.raises(ValueError):
        delta_encode(x)


def test_model_contract_and_cost_counts():
    torch.manual_seed(42)
    model = SpikingHeartbeatClassifier()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 8770
    assert not model.lif1.beta.requires_grad
    assert not model.lif1.threshold.requires_grad
    x = torch.randn(3, 1, 256)
    with torch.no_grad():
        plain = model(x)
        measured = model(x, collect_stats=True)
    assert plain["stats"] == {}
    assert plain["logits"].shape == (3, 2)
    assert plain["logits"].dtype == torch.float32
    torch.testing.assert_close(plain["logits"], measured["logits"], rtol=0, atol=0)
    stats = measured["stats"]
    assert set(stats) == {"input_spikes", "hidden1_spikes", "hidden2_spikes",
                          "event_synaptic_acs", "dense_macs", "bias_adds",
                          "neuron_updates", "encoder_steps"}
    for value in stats.values():
        assert value.shape == (3,) and not value.requires_grad
        assert (value >= 0).all()
    assert (stats["dense_macs"] == 2195456).all()
    assert (stats["bias_adds"] == 49664).all()
    assert (stats["neuron_updates"] == 49152).all()
    assert (stats["encoder_steps"] == 255).all()
    assert (stats["input_spikes"] <= 255).all()
    assert (stats["hidden1_spikes"] <= 256 * 128).all()
    assert (stats["hidden2_spikes"] <= 256 * 64).all()
    expected = 128 * stats["input_spikes"] + 64 * stats["hidden1_spikes"] + 2 * stats["hidden2_spikes"]
    torch.testing.assert_close(stats["event_synaptic_acs"], expected)


def test_batch_independence_and_checkpoint_reload():
    torch.manual_seed(42)
    model = SpikingHeartbeatClassifier().eval()
    x = torch.randn(3, 1, 256)
    with torch.no_grad():
        original = model(x)["logits"]
        model(torch.randn(7, 1, 256))
        separate = torch.cat([model(row.unsqueeze(0))["logits"] for row in x])
    torch.testing.assert_close(original, separate, rtol=1e-5, atol=1e-6)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = SpikingHeartbeatClassifier()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(original, restored(x)["logits"], rtol=0, atol=0)


def test_diagnostic_traces_match_aggregate_stats():
    torch.manual_seed(42)
    model = SpikingHeartbeatClassifier()
    x = torch.randn(2, 1, 256)
    output = model.spike_traces(x)
    for key, width in (("input", 2), ("hidden1", 128), ("hidden2", 64)):
        trace = output["traces"][key]
        assert trace.shape == (2, 256, width)
        assert not trace.requires_grad
        assert ((trace == 0) | (trace == 1)).all()
        torch.testing.assert_close(trace.sum((1, 2)).to(torch.int64), output["stats"][f"{key}_spikes"])
    with torch.no_grad():
        torch.testing.assert_close(output["logits"], model(x)["logits"], rtol=0, atol=0)


def test_real_sample_gradients_and_repeated_optimizer_steps():
    from src.data.mitbih import get_loaders

    torch.manual_seed(42)
    model = SpikingHeartbeatClassifier()
    loader, _, _ = get_loaders({"mode": "sample", "batch_size": 8})
    batch = next(iter(loader))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(2):
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(batch["x"])["logits"], batch["y"])
        assert torch.isfinite(loss)
        loss.backward()
        for parameter in model.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
        optimizer.step()
        for name, parameter in model.named_parameters():
            assert not torch.equal(before[name], parameter)
