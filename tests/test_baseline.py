"""Unit tests for the baseline MLP interface, cost contract and training path.

All inputs are synthetic tensors used solely to validate the implementation;
they carry no ECG content and produce no classification results.
"""

from pathlib import Path

import pytest
import torch
from torch import nn

from src.models import count_trainable_parameters
from src.models.ann import BaselineMLP, cost_per_heartbeat
from src.training import seed_everything

# Expected values are written out independently of the module constants.
EXPECTED_STATS = {
    "input_spikes": 0,
    "hidden1_spikes": 0,
    "hidden2_spikes": 0,
    "event_synaptic_acs": 0,
    "dense_macs": 8772,
    "bias_adds": 36,
    "neuron_updates": 0,
    "encoder_steps": 0,
}

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA is not available"
        ),
    ),
]

INVALID_SHAPES = [
    (256,),
    (4, 256),
    (4, 256, 1),
    (4, 2, 256),
    (4, 1, 255),
    (4, 1, 257),
    (4, 1, 256, 1),
]


@pytest.fixture
def model() -> BaselineMLP:
    """Build a seeded model without altering the global CPU RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return BaselineMLP()


def synthetic_batch(batch_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Return deterministic random inputs and binary targets."""
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(batch_size, 1, 256, generator=generator)
    y = torch.randint(
        0, 2, (batch_size,), generator=generator, dtype=torch.int64
    )
    return x, y


def assert_stats_contract(
    stats: dict[str, torch.Tensor], batch_size: int, device: torch.device
) -> None:
    """Check every counter against the independent statistics contract."""
    assert set(stats) == set(EXPECTED_STATS)
    for name, expected_value in EXPECTED_STATS.items():
        value = stats[name]
        assert isinstance(value, torch.Tensor), name
        assert value.shape == (batch_size,), name
        assert value.dtype == torch.int64, name
        assert value.device == device, name
        assert not value.requires_grad, name
        assert value.grad_fn is None, name
        assert torch.equal(value, torch.full_like(value, expected_value)), name


# Architecture and parameters


def test_exact_architecture(model: BaselineMLP) -> None:
    assert [type(layer) for layer in model.children()] == [
        nn.Flatten,
        nn.Linear,
        nn.ReLU,
        nn.Linear,
    ]
    assert model.flatten.start_dim == 1
    assert model.flatten.end_dim == -1
    assert (model.fc1.in_features, model.fc1.out_features) == (256, 34)
    assert (model.fc2.in_features, model.fc2.out_features) == (34, 2)
    assert model.fc1.bias is not None
    assert model.fc2.bias is not None


def test_state_dict_keys_are_stable(model: BaselineMLP) -> None:
    assert list(model.state_dict()) == [
        "fc1.weight",
        "fc1.bias",
        "fc2.weight",
        "fc2.bias",
    ]


def test_exact_trainable_parameter_count(model: BaselineMLP) -> None:
    assert count_trainable_parameters(model) == 8808
    assert sum(p.numel() for p in model.fc1.parameters()) == 8738
    assert sum(p.numel() for p in model.fc2.parameters()) == 70


def test_all_parameters_are_trainable(model: BaselineMLP) -> None:
    parameters = list(model.parameters())
    assert parameters
    assert all(p.requires_grad for p in parameters)


def test_parameter_helper_excludes_frozen_parameters(
    model: BaselineMLP
) -> None:
    model.fc1.requires_grad_(False)
    assert count_trainable_parameters(model) == 70


# Forward interface


@pytest.mark.parametrize("batch_size", [1, 64])
def test_output_keys_shapes_and_default_stats(
    model: BaselineMLP, batch_size: int
) -> None:
    x, _ = synthetic_batch(batch_size)
    output = model(x)
    assert isinstance(output, dict)
    assert set(output) == {"logits", "stats"}
    assert output["logits"].shape == (batch_size, 2)
    assert output["stats"] == {}


def test_explicit_false_returns_empty_stats(model: BaselineMLP) -> None:
    x, _ = synthetic_batch()
    assert model(x, collect_stats=False)["stats"] == {}


def test_outputs_are_unmodified_raw_logits(model: BaselineMLP) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.fc1.weight[0, 0] = 1.0
        model.fc1.weight[1, 1] = 1.0
        model.fc1.bias[0] = 0.5
        model.fc2.weight[0, 0] = 2.0
        model.fc2.weight[0, 1] = 3.0
        model.fc2.weight[1, 0] = -1.0
        model.fc2.bias.copy_(torch.tensor([-2.0, 3.0]))

    x = torch.zeros(1, 1, 256)
    x[0, 0, 0] = 1.5
    x[0, 0, 1] = -2.0
    # hidden = ReLU([1.5 + 0.5, -2.0]) = [2, 0]; logits = [2*2 - 2, -1*2 + 3].
    # Values outside [0, 1] confirm that no softmax or sigmoid is applied.
    assert torch.equal(model(x)["logits"], torch.tensor([[2.0, 1.0]]))
    x.zero_()
    assert torch.equal(model(x)["logits"], torch.tensor([[-1.0, 2.5]]))


@pytest.mark.parametrize("shape", INVALID_SHAPES)
def test_invalid_shapes_have_clear_errors(
    model: BaselineMLP, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError) as error:
        model(torch.zeros(shape))
    message = str(error.value)
    assert "expected" in message.lower()
    assert "received" in message.lower()
    assert "256" in message
    assert str(shape) in message


@pytest.mark.parametrize("value", [None, 3, [0.0], {"x": [0.0]}])
def test_non_tensor_input_rejected(model: BaselineMLP, value: object) -> None:
    with pytest.raises(TypeError, match="[Tt]ensor"):
        model(value)


@pytest.mark.parametrize(
    "dtype", [torch.int64, torch.int32, torch.bool, torch.complex64]
)
def test_non_floating_input_rejected(
    model: BaselineMLP, dtype: torch.dtype
) -> None:
    with pytest.raises(TypeError, match="float"):
        model(torch.zeros(2, 1, 256, dtype=dtype))


def test_float64_input_supported_with_matching_model(
    model: BaselineMLP
) -> None:
    x, _ = synthetic_batch(2)
    output = model.double()(x.double(), collect_stats=True)
    assert output["logits"].dtype == torch.float64
    assert_stats_contract(output["stats"], 2, output["logits"].device)


# Computational statistics


@pytest.mark.parametrize("batch_size", [1, 64])
def test_all_statistics_follow_shared_contract(
    model: BaselineMLP, batch_size: int
) -> None:
    x, _ = synthetic_batch(batch_size)
    x.requires_grad_(True)
    output = model(x, collect_stats=True)
    assert set(output) == {"logits", "stats"}
    assert output["logits"].requires_grad
    assert_stats_contract(output["stats"], batch_size, output["logits"].device)


def test_collecting_statistics_does_not_change_logits(
    model: BaselineMLP
) -> None:
    x, _ = synthetic_batch()
    without_stats = model(x, collect_stats=False)["logits"]
    with_stats = model(x, collect_stats=True)["logits"]
    assert torch.equal(without_stats, with_stats)


def test_cost_per_heartbeat_summary() -> None:
    assert cost_per_heartbeat() == {
        "dense_macs": 8772,
        "bias_adds": 36,
        "relu_activations": 34,
    }


# Optimization, checkpointing and reproducibility


def test_cross_entropy_backward_and_adam_update(model: BaselineMLP) -> None:
    x, y = synthetic_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    loss = nn.CrossEntropyLoss()(model(x)["logits"], y)
    assert torch.isfinite(loss)
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    optimizer.step()
    for name, parameter in model.named_parameters():
        assert not torch.equal(before[name], parameter.detach()), name


def test_checkpoint_round_trip_has_identical_evaluation_predictions(
    model: BaselineMLP, tmp_path: Path
) -> None:
    x, y = synthetic_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0)
    optimizer.zero_grad(set_to_none=True)
    nn.CrossEntropyLoss()(model(x)["logits"], y).backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected_logits = model(x)["logits"]

    checkpoint = tmp_path / "baseline_state_dict.pt"
    torch.save(model.state_dict(), checkpoint)
    reloaded = BaselineMLP()
    reloaded.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    reloaded.eval()
    with torch.no_grad():
        actual_logits = reloaded(x)["logits"]
    assert torch.equal(actual_logits, expected_logits)
    assert torch.equal(
        actual_logits.argmax(dim=1), expected_logits.argmax(dim=1)
    )


def test_seed_everything_reproduces_initialization() -> None:
    with torch.random.fork_rng(devices=[]):
        seed_everything(42)
        first = BaselineMLP().state_dict()
        seed_everything(42)
        second = BaselineMLP().state_dict()
    for name in first:
        assert torch.equal(first[name], second[name]), name


# Device and precision


@pytest.mark.parametrize("device", DEVICES)
def test_device_placement_and_backward(
    model: BaselineMLP, device: str
) -> None:
    model.to(device)
    x, y = synthetic_batch()
    x, y = x.to(device), y.to(device)
    output = model(x, collect_stats=True)
    assert output["logits"].device == x.device
    assert_stats_contract(output["stats"], len(x), x.device)
    nn.CrossEntropyLoss()(output["logits"], y).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert parameter.grad.device == x.device
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("device", DEVICES)
def test_half_precision_preserves_exact_cost_counts(
    model: BaselineMLP, device: str
) -> None:
    model.to(device=device, dtype=torch.float16)
    x, _ = synthetic_batch(2)
    output = model(
        x.to(device=device, dtype=torch.float16), collect_stats=True
    )
    assert output["logits"].dtype == torch.float16
    assert_stats_contract(output["stats"], 2, output["logits"].device)
    # 8772 is not exactly representable in float16, so counters must never
    # inherit the activation dtype.
    assert output["stats"]["dense_macs"].tolist() == [8772, 8772]
