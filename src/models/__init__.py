"""Build the principal models or a reproducible ablation."""

from dataclasses import asdict

from torch import nn

from ..data.mitbih import FS, WINDOW

from .ann import BaselineMLP, OptimizedANN, StudyANN
from .encoding import encoding_name
from .options import DEFAULT, ModelOptions, VARIANTS, uses_rhythm
from .snn_accuracy import AccuracySNN
from .snn_common import DevelopmentSNN
from .snn_efficiency import EfficiencySNN

__all__ = ["AccuracySNN", "EfficiencySNN", "OptimizedANN", "ModelOptions", "VARIANTS",
           "build_model", "count_trainable_parameters", "describe_model", "forward_logits"]


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of scalar parameters with ``requires_grad=True``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(variant, options=DEFAULT):
    if variant == "ann" and options == OptimizedANN.OPTIONS:
        return OptimizedANN()
    if variant == "snn_bins":
        if options == AccuracySNN.OPTIONS:
            return AccuracySNN()
        if options == EfficiencySNN.OPTIONS:
            return EfficiencySNN()
    if variant.startswith("ann"):
        rhythm = uses_rhythm(variant, options)
        if not rhythm and options.ann_architecture == "mlp" and options.dropout == 0:
            return BaselineMLP()
        return StudyANN(rhythm, options)
    return DevelopmentSNN(variant, options)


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
