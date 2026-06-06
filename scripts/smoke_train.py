"""Tiny end-to-end smoke training run on a small MNIST subset.

Downloads MNIST to ``data/`` (~10 MB), trains for a few hundred steps, and
saves a checkpoint to ``checkpoints/smoke.pt``. Useful for verifying the
pipeline before kicking off a full training run.
"""

from __future__ import annotations

from digit_recognizer.data import get_dataloaders
from digit_recognizer.train import TrainConfig, train


def main() -> None:
    train_loader, test_loader = get_dataloaders(
        data_dir="data", batch_size=128, train_subset=2_000
    )
    config = TrainConfig(
        epochs=1,
        batch_size=128,
        lr=1e-3,
        checkpoint="checkpoints/smoke.pt",
        log_every=10,
        device="cpu",
    )
    _, result = train(train_loader, test_loader, config)
    print(f"\nsmoke run best test accuracy: {result.best_test_acc:.4f}")


if __name__ == "__main__":
    main()
