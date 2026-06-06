"""Command-line interface for training and predicting digits."""

from __future__ import annotations

import argparse
import sys

from .data import get_dataloaders
from .predict import load_model, predict_image
from .train import TrainConfig, train


def _cmd_train(args: argparse.Namespace) -> int:
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        data_dir=args.data_dir,
        checkpoint=args.checkpoint,
        log_every=args.log_every,
        train_subset=args.train_subset,
        device=args.device,
    )
    train_loader, test_loader = get_dataloaders(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        train_subset=config.train_subset,
    )
    _, result = train(train_loader, test_loader, config)
    print(f"\nbest test accuracy: {result.best_test_acc:.4f}")
    print(f"checkpoint:         {result.checkpoint_path}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    model = load_model(args.checkpoint, device=args.device)
    if not args.images:
        print("no image paths given", file=sys.stderr)
        return 2
    for path in args.images:
        digit, conf = predict_image(model, path, invert=args.invert, device=args.device)
        print(f"{path}: digit={digit}  confidence={conf:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="digit-recognizer",
        description="Train a small CNN on MNIST and run inference on image files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train the model on MNIST")
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--data-dir", default="data")
    p_train.add_argument("--checkpoint", default="checkpoints/digit_cnn.pt")
    p_train.add_argument("--log-every", type=int, default=100)
    p_train.add_argument(
        "--train-subset",
        type=int,
        default=None,
        help="train on the first N examples (smoke testing)",
    )
    p_train.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p_train.set_defaults(func=_cmd_train)

    p_pred = sub.add_parser("predict", help="predict digit class for one or more images")
    p_pred.add_argument("--checkpoint", default="checkpoints/digit_cnn.pt")
    p_pred.add_argument("--device", default="cpu", help="cpu | cuda")
    p_pred.add_argument(
        "--invert",
        action="store_true",
        help="invert pixel values (for black-on-white images)",
    )
    p_pred.add_argument("images", nargs="*", help="image paths to classify")
    p_pred.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
