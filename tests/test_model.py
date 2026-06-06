"""Unit tests that exercise the model and training loop without downloading MNIST."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from digit_recognizer.model import DigitCNN, count_parameters
from digit_recognizer.train import TrainConfig, evaluate, train


def _fake_loaders(n_train: int = 64, n_test: int = 32, batch_size: int = 16):
    rng = torch.Generator().manual_seed(0)
    x_train = torch.randn(n_train, 1, 28, 28, generator=rng)
    y_train = torch.randint(0, 10, (n_train,), generator=rng)
    x_test = torch.randn(n_test, 1, 28, 28, generator=rng)
    y_test = torch.randint(0, 10, (n_test,), generator=rng)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size)
    return train_loader, test_loader


def test_model_forward_shape():
    model = DigitCNN()
    x = torch.zeros(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 10)


def test_model_parameter_count_is_reasonable():
    model = DigitCNN()
    n = count_parameters(model)
    # ~470k params for this architecture; just make sure it's nontrivial and small
    assert 100_000 < n < 1_000_000


def test_train_loop_runs_and_saves_checkpoint(tmp_path):
    train_loader, test_loader = _fake_loaders()
    config = TrainConfig(
        epochs=1,
        batch_size=16,
        lr=1e-3,
        checkpoint=str(tmp_path / "ckpt.pt"),
        log_every=0,
        device="cpu",
    )
    model, result = train(train_loader, test_loader, config)
    assert (tmp_path / "ckpt.pt").exists()
    assert len(result.epochs) == 1
    assert 0.0 <= result.best_test_acc <= 1.0


def test_evaluate_on_random_data_is_near_chance():
    model = DigitCNN()
    _, test_loader = _fake_loaders()
    loss, acc = evaluate(model, test_loader, device=torch.device("cpu"))
    # untrained model on random labels should be ~10%, allow a wide band
    assert 0.0 <= acc <= 0.4
    assert loss > 0
