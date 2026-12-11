"""Evaluate on the held-out test set. Usage:  python -m src.evaluate"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)

from . import config as C
from .dataset import get_loaders
from .model import get_device, load_model


@torch.no_grad()
def predict_all(model, loader, device):
    ys, ps = [], []
    for x, y in loader:
        probs = torch.softmax(model(x.to(device)), dim=1)[:, 1]
        ys.append(y.numpy())
        ps.append(probs.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(C.DATA_DIR))
    p.add_argument("--model", default=str(C.MODEL_DIR / "best_model.pt"))
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    device = get_device()
    model = load_model(args.model, device)
    _, _, test_dl, _ = get_loaders(Path(args.data), num_workers=args.workers)

    y_true, y_prob = predict_all(model, test_dl, device)
    y_pred = (y_prob >= args.threshold).astype(int)

    report = classification_report(y_true, y_pred, target_names=C.CLASSES, output_dict=True, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    print(classification_report(y_true, y_pred, target_names=C.CLASSES, zero_division=0))
    print(f"ROC-AUC: {auc:.4f}")

    out = C.OUTPUT_DIR
    out.mkdir(exist_ok=True)
    with open(out / "metrics.json", "w") as f:
        json.dump({"roc_auc": auc, "threshold": args.threshold, "report": report}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=C.CLASSES).plot(
        ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Confusion matrix (test)")
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    axes[1].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=150)
    print(f"Saved {out / 'metrics.json'} and {out / 'evaluation.png'}")


if __name__ == "__main__":
    main()
