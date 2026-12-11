"""Predict a single image and save a Grad-CAM overlay.
Usage:  python -m src.predict path/to/xray.jpeg
"""
import argparse
from pathlib import Path

from PIL import Image

from . import config as C
from .dataset import get_transforms
from .gradcam import GradCAM, overlay
from .model import load_model


def predict(image: Image.Image, model, cam: GradCAM):
    x = get_transforms(train=False)(image.convert("RGB")).unsqueeze(0)
    heatmap, probs = cam(x)
    return {c: float(p) for c, p in zip(C.CLASSES, probs)}, overlay(image, heatmap)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--model", default=str(C.MODEL_DIR / "best_model.pt"))
    args = p.parse_args()

    model = load_model(args.model)
    probs, vis = predict(Image.open(args.image), model, GradCAM(model))
    label = max(probs, key=probs.get)
    print(f"Prediction: {label}  ({probs[label]:.1%})  {probs}")

    C.OUTPUT_DIR.mkdir(exist_ok=True)
    out = C.OUTPUT_DIR / f"gradcam_{Path(args.image).stem}.png"
    vis.save(out)
    print(f"Grad-CAM saved to {out}")


if __name__ == "__main__":
    main()
