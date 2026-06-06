"""digit_recognizer — a small PyTorch CNN trained on MNIST."""

from .model import DigitCNN, count_parameters
from .train import train, TrainConfig, evaluate
from .data import get_dataloaders

__all__ = [
    "DigitCNN",
    "count_parameters",
    "train",
    "TrainConfig",
    "evaluate",
    "get_dataloaders",
]
__version__ = "0.1.0"
