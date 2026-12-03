"""One-dimensional convolutional model for hourly gas concentration regression."""

import torch
from torch import nn


class GasCNN(nn.Module):
    """Map a multivariate time window to one scalar gas concentration.

    Inputs use PyTorch's Conv1d layout: ``(batch_size, n_features, window_size)``.
    The defaults implement the shared benchmark's initial CNN architecture.
    """

    def __init__(
        self,
        n_features: int,
        window_size: int,
        conv_channels: tuple[int, int] = (32, 64),
    ) -> None:
        super().__init__()
        if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features < 1:
            raise ValueError("n_features must be a positive integer.")
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 2:
            raise ValueError("window_size must be an integer of at least 2 for MaxPool1d.")
        if (not isinstance(conv_channels, tuple) or len(conv_channels) != 2
                or any(not isinstance(width, int) or isinstance(width, bool) or width < 1
                       for width in conv_channels)):
            raise ValueError("conv_channels must be a pair of positive integers.")

        first_channels, second_channels = conv_channels
        self.n_features = n_features
        self.window_size = window_size
        self.conv_channels = conv_channels
        self.features = nn.Sequential(
            nn.Conv1d(n_features, first_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(first_channels, second_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.output = nn.Linear(second_channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor.")
        if inputs.ndim != 3:
            raise ValueError(
                "Expected inputs with shape (batch_size, n_features, window_size); "
                f"got a {inputs.ndim}-dimensional tensor."
            )
        if inputs.shape[0] < 1:
            raise ValueError("inputs must contain at least one sample.")
        if inputs.shape[1] != self.n_features or inputs.shape[2] != self.window_size:
            raise ValueError(
                "Expected inputs with shape (batch_size, "
                f"{self.n_features}, {self.window_size}), got {tuple(inputs.shape)}."
            )
        if not inputs.is_floating_point():
            raise TypeError("inputs must use a floating-point dtype.")

        encoded = self.features(inputs).squeeze(-1)
        # Keep the batch axis for a single sample: model output is always (batch_size,).
        return self.output(encoded).squeeze(-1)
