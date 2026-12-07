"""Reduced-width, reduced-resolution four-bin SNN."""

from .options import ModelOptions
from .snn_common import DevelopmentSNN


class EfficiencySNN(DevelopmentSNN):
    """Four ordered rate bins over 192 steps with hidden widths of 112 and 56."""

    OPTIONS = ModelOptions(width=(112, 56), time_steps=192)

    def __init__(self):
        super().__init__("snn_bins", self.OPTIONS)
