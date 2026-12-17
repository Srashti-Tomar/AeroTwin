"""A small MLP for normalized temperature prediction."""

import torch
from torch import nn


class TemperatureMLP(nn.Module):
    """Predict temperature from 2D batches of features ordered as x, y, z, t."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return one predicted temperature for each input row."""
        if inputs.ndim != 2 or inputs.shape[1] != 4:
            raise ValueError(
                "TemperatureMLP expects a 2D tensor with exactly 4 columns "
                "ordered as x, y, z, t; "
                f"received shape {tuple(inputs.shape)}."
            )
        return self.network(inputs)
