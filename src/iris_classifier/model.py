"""Neural network definition for the Iris dataset."""

from torch import Tensor, nn


class FlowerClassifier(nn.Module):
    """Classify four standardized measurements into three iris species."""

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(8, 3),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Return unnormalized scores for the three species."""
        return self.layers(features)
