"""PyTorch MLP for same-hour gas concentration estimation."""

import torch
from torch import nn


class GasMLP(nn.Module):
    """Map each flattened sensor window to one scalar concentration estimate."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (64, 32)) -> None:
        super().__init__()
        if input_dim < 1 or not hidden_dims or any(width < 1 for width in hidden_dims):
            raise ValueError("Input and hidden dimensions must be positive, with at least one hidden layer.")

        self.input_dim = input_dim
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for width in hidden_dims:
            layers.extend((nn.Linear(previous_dim, width), nn.ReLU()))
            previous_dim = width
        layers.append(nn.Linear(previous_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.input_dim:
            raise ValueError(f"Expected inputs with shape (batch_size, {self.input_dim}), got {tuple(inputs.shape)}.")

        # Keep the batch axis, even for a single sample, and match shared targets.
        return self.network(inputs).squeeze(-1)
