"""Regression checks for original and selected checkpoint formats."""

import pytest
import torch

from src.checkpoints import CONTROLS, load_fold, load_principal
from src.models import AccuracySNN, EfficiencySNN, OptimizedANN, forward_logits
from src.models.encoding import encode


@pytest.mark.parametrize("name,architecture,shape", (
    ("optimized_ann", OptimizedANN, (1, 256)),
    ("accuracy_snn", AccuracySNN, (256, 2)),
    ("efficiency_snn", EfficiencySNN, (192, 2)),
))
def test_frozen_full_fit(name, architecture, shape):
    model, config, study = load_principal(name)
    assert isinstance(model, architecture)
    assert config["epochs"] == 5
    assert len(config["fit_records"]) == 34
    data = encode(torch.zeros(2, 1, 256), config["variant"], study.model)
    assert data.shape[1:] == shape
    with torch.no_grad():
        assert torch.isfinite(forward_logits(model, data)).all()


@pytest.mark.parametrize("name", CONTROLS)
def test_frozen_original_control(name):
    _, config, study = load_fold(name, fold=0, seed=42)
    assert study.preprocessing == "global"
    assert config["selection"] == "fixed final epoch"
