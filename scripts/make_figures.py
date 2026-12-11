"""Make the README figures from a trained model.

Usage:  python scripts/make_figures.py
Writes outputs/training_curves.png (from outputs/history.json) and
outputs/grad_cam_examples.png (Grad-CAM on one NORMAL and one PNEUMONIA test image).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src.gradcam import GradCAM
from src.model import load_model
from src.predict import predict

TRAIN, VAL = "#257de0", "#f47230"
INK, INK2 = "#191919", "#666666"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def training_curves():
    hist = json.loads((C.OUTPUT_DIR / "history.json").read_text())
    ep = [h["epoch"] for h in hist]
    best = min(hist, key=lambda h: h["val_loss"])["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")]:
        for split, color, name in [("train", TRAIN, "Train"), ("val", VAL, "Validation")]:
            ys = [h[f"{split}_{key}"] for h in hist]
            ax.plot(ep, ys, color=color, linewidth=2, marker="o", markersize=5, label=name)
        ax.axvline(best, color="#999999", linestyle=":", linewidth=1)
        ax.text(best, ax.get_ylim()[1], f" best (epoch {best})", color=INK2, fontsize=8, va="top")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
        ax.set_xticks(ep)
        style(ax)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(C.OUTPUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def grad_cam_examples(test_dir):
    model = load_model(C.MODEL_DIR / "best_model.pt")
    cam = GradCAM(model)
    picks = []
    for cls in C.CLASSES:  # first correctly classified, confident test image of each class
        for path in sorted((test_dir / cls).iterdir()):
            img = Image.open(path)
            probs, vis = predict(img, model, cam)
            if max(probs, key=probs.get) == cls and probs[cls] > 0.9:
                picks.append((cls, img, vis, probs[cls]))
                break
    fig, axes = plt.subplots(len(picks), 2, figsize=(8, 4 * len(picks)))
    for row, (cls, img, vis, p) in zip(axes, picks):
        row[0].imshow(img.convert("L").resize(vis.size), cmap="gray")
        row[0].set_title(f"Test image (true: {cls})", fontsize=10, color=INK)
        row[1].imshow(vis)
        row[1].set_title(f"Grad-CAM: predicted {cls} ({p:.1%})", fontsize=10, color=INK)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(C.OUTPUT_DIR / "grad_cam_examples.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    C.OUTPUT_DIR.mkdir(exist_ok=True)
    training_curves()
    grad_cam_examples(Path(sys.argv[1]) if len(sys.argv) > 1 else C.DATA_DIR / "test")
    print("Saved training_curves.png and grad_cam_examples.png in", C.OUTPUT_DIR)
