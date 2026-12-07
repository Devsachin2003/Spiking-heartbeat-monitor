"""Validate architecture, preprocessing and optimizer settings."""

from dataclasses import dataclass, field, replace
import json
import math

from .models import ModelOptions


@dataclass(frozen=True)
class StudySettings:
    model: ModelOptions = field(default_factory=ModelOptions)
    preprocessing: str = "global"
    weight_decay: float = 0.
    optimizer: str = "Adam"
    weighting: str = "inverse"
    schedule: str = "constant"
    profile: bool = False
    activity_weight: float = 0.


def read_settings(path, models):
    if path is None:
        return {name: StudySettings() for name in models}
    choices = json.loads(path.read_text(encoding="utf-8"))
    if set(choices) != set(models):
        raise ValueError("Study settings must name exactly the requested models.")
    return settings_from_mapping(choices)


def settings_from_mapping(choices):
    out = {}
    for name, entry in choices.items():
        values = dict(entry)
        model = ModelOptions(**values.pop("model", {}))
        model = replace(model, width=tuple(model.width))
        result = StudySettings(model=model, **values)
        if (result.preprocessing not in {"global", "bandpass", "bandpass30", "baseline", "robust"}
                or result.optimizer not in {"Adam", "AdamW"}
                or result.weighting not in {"inverse", "sqrt", "none"}
                or result.schedule not in {"constant", "cosine"}
                or not math.isfinite(result.weight_decay) or result.weight_decay < 0
                or not math.isfinite(result.activity_weight) or result.activity_weight < 0):
            raise ValueError(f"Invalid training or preprocessing settings for {name}.")
        if (model.encoder not in {"delta", "residual", "current"}
                or model.ann_architecture not in {"mlp", "gelu", "deep", "temporal"}
                or model.snn_bias not in {"default", "zero", "capped"}
                or model.reset not in {"subtract", "zero"} or model.surrogate_kind not in {"fast", "rect"}
                or type(model.time_stride) is not int or model.time_stride not in {1, 2, 4}
                or (model.time_steps is not None and (type(model.time_steps) is not int
                    or model.time_steps != 192 or model.time_stride != 1))
                or model.bins not in {1, 2, 4, 8, None} or len(model.width) != 2
                or any(not isinstance(width, int) or width < 1 for width in model.width)
                or not 0 < model.beta < 1 or not 0 <= model.dropout < 1
                or any(not math.isfinite(n) or n <= 0 for n in
                       (model.delta_threshold, model.neuron_threshold, model.slope))):
            raise ValueError(f"Invalid model options for {name}.")
        if name.startswith("ann") and (model.time_stride != 1 or model.time_steps is not None or result.activity_weight):
            raise ValueError("Time reduction and spike regularization apply to SNNs.")
        if name == "snn_no_bias" and model.snn_bias != "default":
            raise ValueError("A model without hidden biases cannot initialize or constrain them.")
        out[name] = result
    return out

