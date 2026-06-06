# digit-recognizer

A small PyTorch CNN trained on MNIST, packaged as a clean, readable
project: model definition, training loop, evaluation, checkpointing, and
a CLI for running inference on arbitrary image files.

The whole model is ~470k parameters and trains to >99% test accuracy on
a laptop CPU in a few minutes.

## Install

```bash
pip install -r requirements.txt        # or: pip install -e .
pip install -r requirements-dev.txt    # for tests
```

## Train

A full training run (downloads MNIST automatically on first use):

```bash
python -m digit_recognizer train --epochs 3
```

Quick smoke run on a 2 000-example subset, useful for checking the
pipeline before committing to a longer run:

```bash
python scripts/smoke_train.py
```

The best-test-accuracy checkpoint is written to
`checkpoints/digit_cnn.pt`.

### Useful flags

| Flag              | Default                       | Notes                                  |
| ----------------- | ----------------------------- | -------------------------------------- |
| `--epochs`        | `3`                           | Full passes over the training set      |
| `--batch-size`    | `128`                         |                                        |
| `--lr`            | `1e-3`                        | AdamW learning rate                    |
| `--weight-decay`  | `1e-4`                        | AdamW L2                               |
| `--train-subset`  | `None`                        | Train on the first N examples          |
| `--device`        | `auto`                        | `auto` picks CUDA if available         |
| `--checkpoint`    | `checkpoints/digit_cnn.pt`    | Best-checkpoint path                   |

## Predict

```bash
python -m digit_recognizer predict path/to/digit.png
# -> path/to/digit.png: digit=7  confidence=0.9982
```

For black-on-white images (e.g., a photo of a handwritten digit on
paper), pass `--invert`:

```bash
python -m digit_recognizer predict --invert my_digit.jpg
```

Images are resized to 28×28 and normalized with the MNIST statistics
(mean=0.1307, std=0.3081).

## Python API

```python
from digit_recognizer import get_dataloaders, train, TrainConfig
from digit_recognizer.predict import load_model, predict_image

train_loader, test_loader = get_dataloaders(batch_size=128)
config = TrainConfig(epochs=3, checkpoint="checkpoints/digit_cnn.pt")
model, result = train(train_loader, test_loader, config)
print(f"best test acc: {result.best_test_acc:.4f}")

model = load_model("checkpoints/digit_cnn.pt", device="cpu")
digit, confidence = predict_image(model, "seven.png")
```

## Model

```
conv(1,32) -> ReLU -> conv(32,64) -> ReLU -> maxpool(2)
-> conv(64,64) -> ReLU -> maxpool(2)
-> flatten -> linear(3136,128) -> ReLU -> dropout(0.5)
-> linear(128,10)
```

- Optimizer: AdamW (`lr=1e-3`, `weight_decay=1e-4`)
- Loss: cross-entropy
- Trained for 3 epochs on the MNIST training set, evaluated on the
  10 000-example test set

## Tests

```bash
pytest
```

Tests use random tensors instead of MNIST, so they run in seconds and
don't require any download.

## License

MIT — see [LICENSE](LICENSE).
