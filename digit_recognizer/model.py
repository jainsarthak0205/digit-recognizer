"""Small CNN for 28x28 grayscale digits."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitCNN(nn.Module):
    """A compact, CPU-friendly CNN for MNIST-style digit classification.

    Architecture::

        conv(1, 32) -> ReLU -> conv(32, 64) -> ReLU -> maxpool(2)
        -> conv(64, 64) -> ReLU -> maxpool(2)
        -> flatten -> linear(7*7*64, 128) -> ReLU -> dropout(0.5)
        -> linear(128, 10)
    """

    def __init__(self, n_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(7 * 7 * 64, 128)
        self.fc2 = nn.Linear(128, n_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def count_parameters(model: nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
