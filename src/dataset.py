"""Data loading: transforms, train/val split, and class weights for the imbalance."""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from . import config as C


def get_transforms(train: bool):
    if train:
        # Mild augmentation only: X-rays are not mirrored or rotated much in real life
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((C.IMG_SIZE + 16, C.IMG_SIZE + 16)),
            transforms.RandomCrop(C.IMG_SIZE),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(C.MEAN, C.STD),
        ])
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((C.IMG_SIZE, C.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(C.MEAN, C.STD),
    ])


def get_loaders(data_dir=C.DATA_DIR, batch_size=C.BATCH_SIZE, num_workers=2):
    """Returns train/val/test DataLoaders and class weights for the loss."""
    train_full = datasets.ImageFolder(data_dir / "train", transform=get_transforms(True))
    train_eval = datasets.ImageFolder(data_dir / "train", transform=get_transforms(False))
    test_ds = datasets.ImageFolder(data_dir / "test", transform=get_transforms(False))
    assert train_full.classes == C.CLASSES, f"Unexpected folders: {train_full.classes}"

    # Carve a proper validation set out of train (same images, no augmentation)
    g = torch.Generator().manual_seed(C.SEED)
    idx = torch.randperm(len(train_full), generator=g).tolist()
    n_val = int(len(idx) * C.VAL_SPLIT)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    train_ds = Subset(train_full, train_idx)
    val_ds = Subset(train_eval, val_idx)

    # Inverse-frequency class weights (the dataset is ~3:1 pneumonia:normal)
    targets = torch.tensor([train_full.targets[i] for i in train_idx])
    counts = torch.bincount(targets, minlength=len(C.CLASSES)).float()
    class_weights = counts.sum() / (len(C.CLASSES) * counts)

    kw = dict(batch_size=batch_size, num_workers=num_workers)
    return (
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
        class_weights,
    )
