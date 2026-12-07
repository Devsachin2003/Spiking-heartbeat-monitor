"""Architecture options shared by development models."""

from dataclasses import dataclass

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
