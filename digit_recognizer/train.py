"""Training and evaluation loops for the digit CNN."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import DigitCNN, count_parameters


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0
    data_dir: str = "data"
    checkpoint: str = "checkpoints/digit_cnn.pt"
    log_every: int = 100
    train_subset: int | None = None
    device: str = "auto"

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    train_acc: float
    test_loss: float
    test_acc: float
    seconds: float


@dataclass
class TrainResult:
    epochs: list[EpochStats] = field(default_factory=list)
    best_test_acc: float = 0.0
    checkpoint_path: str | None = None


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[float, float]:
    """Return (mean loss, accuracy) over ``loader``."""
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss) * x.size(0)
            total_correct += int((logits.argmax(dim=1) == y).sum())
            total_n += x.size(0)
    if total_n == 0:
        return 0.0, 0.0
    return total_loss / total_n, total_correct / total_n


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    log_every: int = 100,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    for step, (x, y) in enumerate(loader):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach()) * x.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum())
        total_n += x.size(0)
        if log_every and step and step % log_every == 0:
            print(
                f"  step {step:4d}  loss={total_loss / total_n:.4f}  acc={total_correct / total_n:.4f}"
            )
    return total_loss / total_n, total_correct / total_n


def train(
    train_loader: DataLoader,
    test_loader: DataLoader,
    config: TrainConfig,
    model: nn.Module | None = None,
) -> tuple[nn.Module, TrainResult]:
    """Train ``model`` (or a fresh DigitCNN) using ``config``.

    Saves the best-test-accuracy checkpoint to ``config.checkpoint``.
    """
    torch.manual_seed(config.seed)
    device = config.resolve_device()
    if model is None:
        model = DigitCNN()
    model = model.to(device)

    print(f"device: {device}")
    print(f"model:  {model.__class__.__name__}  ({count_parameters(model):,} params)")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    result = TrainResult()
    ckpt_path = Path(config.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = _train_one_epoch(
            model, train_loader, optimizer, criterion, device, config.log_every
        )
        test_loss, test_acc = evaluate(model, test_loader, device, criterion)
        stats = EpochStats(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            test_loss=test_loss,
            test_acc=test_acc,
            seconds=time.time() - t0,
        )
        result.epochs.append(stats)
        print(
            f"epoch {epoch}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}  ({stats.seconds:.1f}s)"
        )

        if test_acc > result.best_test_acc:
            result.best_test_acc = test_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config.__dict__,
                    "epoch": epoch,
                    "test_acc": test_acc,
                },
                ckpt_path,
            )
            result.checkpoint_path = str(ckpt_path)
            print(f"  -> new best, saved {ckpt_path}")

    return model, result
