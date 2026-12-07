"""Morphology MLP for the original and optimized ANN recipes."""

from torch import nn

from baseline import BaselineMLP

from .options import ModelOptions


def rhythm_head():
    layer = nn.Linear(5, 2, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class StudyANN(BaselineMLP):
    """ANN morphology logits with optional dropout or additive rhythm logits."""

    def __init__(self, rhythm, options):
        super().__init__()
        self.architecture = options.ann_architecture
        self.dropout = nn.Dropout(options.dropout)
        if self.architecture == "deep":
            self.fc1 = nn.Linear(256, 32)
            self.fc2 = nn.Sequential(nn.Linear(32, 14), nn.ReLU(), nn.Dropout(options.dropout),
                                     nn.Linear(14, 2))
        if self.architecture == "temporal":
            del self.fc1, self.fc2
            self.morphology = nn.Sequential(
                nn.Conv1d(1, 24, 7, padding=3), nn.ReLU(), nn.AvgPool1d(4),
                nn.Conv1d(24, 36, 9, padding=4), nn.ReLU(), nn.AvgPool1d(8),
                nn.Flatten(1), self.dropout, nn.Linear(288, 2),
            )
        if self.architecture == "gelu":
            self.relu = nn.GELU()
        self.rhythm = rhythm_head() if rhythm else None

    def forward(self, x, rr=None):
        if self.architecture == "temporal":
            logits = self.morphology(x)
        else:
            logits = self.fc2(self.dropout(self.relu(self.fc1(self.flatten(x)))))
        return logits if rr is None else logits + self.rhythm(rr)


class OptimizedANN(StudyANN):
    """Original morphology MLP with 0.15 hidden activation dropout."""

    OPTIONS = ModelOptions(dropout=.15)

    def __init__(self):
        super().__init__(False, self.OPTIONS)
