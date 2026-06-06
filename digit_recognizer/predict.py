"""Load a trained checkpoint and run inference on image files."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from .data import MNIST_MEAN, MNIST_STD
from .model import DigitCNN


def load_model(checkpoint: str | Path, device: str | torch.device = "cpu") -> DigitCNN:
    """Load a :class:`DigitCNN` from a checkpoint produced by :func:`train`."""
    device = torch.device(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = DigitCNN()
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model.to(device)


def _preprocess(path: str | Path, invert: bool = False) -> torch.Tensor:
    """Convert an arbitrary image to a 1x1x28x28 MNIST-normalized tensor."""
    image = Image.open(path).convert("L")
    image = ImageOps.fit(image, (28, 28))
    if invert:
        image = ImageOps.invert(image)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    return transform(image).unsqueeze(0)


def predict_image(
    model: DigitCNN,
    image_path: str | Path,
    *,
    invert: bool = False,
    device: str | torch.device = "cpu",
) -> tuple[int, float]:
    """Predict the digit class and confidence for an image file.

    Set ``invert=True`` if your image is black-on-white (MNIST is
    white-on-black).
    """
    x = _preprocess(image_path, invert=invert).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
    return int(pred.item()), float(conf.item())
