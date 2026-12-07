"""Accuracy-focused four-bin SNN."""

from .options import DEFAULT
from .snn_common import DevelopmentSNN


class AccuracySNN(DevelopmentSNN):
    """Four ordered rate bins over 256 steps with hidden widths of 128 and 64."""

    OPTIONS = DEFAULT

    def __init__(self):
        super().__init__("snn_bins", self.OPTIONS)
