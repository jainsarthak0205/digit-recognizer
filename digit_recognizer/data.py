"""MNIST dataloaders with the canonical normalization."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def _transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )


def get_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    num_workers: int = 0,
    train_subset: int | None = None,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Build MNIST train/test dataloaders.

    Parameters
    ----------
    data_dir : path
        Where to store / look for the MNIST files.
    batch_size : int
        Batch size for both loaders.
    num_workers : int
        DataLoader workers. Keep at 0 on Windows unless you wrap the call
        in ``if __name__ == "__main__"``.
    train_subset : int | None
        If set, train on the first ``train_subset`` examples — useful for
        quick smoke tests on CPU.
    download : bool
        Download MNIST if it isn't already on disk.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_ds = datasets.MNIST(
        str(data_dir), train=True, download=download, transform=_transform()
    )
    test_ds = datasets.MNIST(
        str(data_dir), train=False, download=download, transform=_transform()
    )

    if train_subset is not None:
        train_ds = Subset(train_ds, range(min(train_subset, len(train_ds))))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader
