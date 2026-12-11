"""Train the classifier. Usage:  python -m src.train --epochs 10"""
import argparse
import json

import torch
import torch.nn as nn

from . import config as C
from .dataset import get_loaders
from .model import build_model, get_device


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(C.DATA_DIR))
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=C.LR)
    p.add_argument("--no-pretrained", action="store_true", help="train from scratch (for quick tests)")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    torch.manual_seed(C.SEED)
    device = get_device()
    print(f"Device: {device}")

    from pathlib import Path
    train_dl, val_dl, _, class_weights = get_loaders(Path(args.data), args.batch_size, args.workers)
    print(f"Train batches: {len(train_dl)}  Val batches: {len(val_dl)}  Class weights: {class_weights.tolist()}")

    model = build_model(pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    C.MODEL_DIR.mkdir(exist_ok=True)
    best_val_loss, history = float("inf"), []
    patience, bad_epochs = 4, 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, criterion, device)
        scheduler.step(va_loss)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}")

        if va_loss < best_val_loss:
            best_val_loss, bad_epochs = va_loss, 0
            torch.save(model.state_dict(), C.MODEL_DIR / "best_model.pt")
            print("  -> saved best model")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping.")
                break

    C.OUTPUT_DIR.mkdir(exist_ok=True)
    with open(C.OUTPUT_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
