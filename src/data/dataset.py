"""
dataset.py
----------
Loads the GTSRB (German Traffic Sign Recognition Benchmark) dataset.

Responsibilities:
  - Download GTSRB automatically via torchvision (first run only).
  - Define preprocessing transforms for train vs. eval.
  - Build a proper train / validation / test split.
  - Report dataset size and per-class distribution (for the README/EDA).

Why GTSRB:
  - Non-trivial: 43 real-world classes, natural class imbalance, real photos
    under varying lighting/blur — a genuine computer-vision problem.
  - Small images (variable, resized to 48x48) make it CPU-friendly, which fits
    the "no high-end GPU" constraint of this assessment.
"""

import logging
from collections import Counter

import torch
import yaml
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import GTSRB

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    """Read all tunable settings from the YAML config so nothing is hardcoded."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_transforms(image_size: int):
    """
    Two transform pipelines:
      - train: light augmentation (rotation, affine jitter, color) to improve
        generalisation on a limited dataset without distorting sign shapes.
      - eval : deterministic resize + normalise only (no augmentation), so
        validation/test numbers are stable and comparable.
    Normalisation uses ImageNet stats so the same transforms work for the
    pretrained transfer-learning model later.
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_tf, eval_tf


def get_datasets(cfg: dict):
    """
    Returns (train_ds, val_ds, test_ds).

    GTSRB ships with an official train split and a separate test split.
    We carve a validation set out of the training split so the test set stays
    untouched until final evaluation (clean train/val/test methodology).
    """
    image_size = cfg["image_size"]
    train_tf, eval_tf = build_transforms(image_size)

    # Official training split (downloads on first run).
    full_train = GTSRB(root=cfg["data_dir"], split="train", download=True, transform=train_tf)
    # Official test split.
    test_ds = GTSRB(root=cfg["data_dir"], split="test", download=True, transform=eval_tf)

    # Hold out a validation slice from the training data.
    val_size = int(len(full_train) * cfg["val_split"])
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_ds, val_ds = random_split(full_train, [train_size, val_size], generator=generator)

    logger.info("Train samples: %d | Val samples: %d | Test samples: %d",
                len(train_ds), len(val_ds), len(test_ds))
    return train_ds, val_ds, test_ds


def get_dataloaders(cfg: dict):
    """Wrap the datasets in DataLoaders using batch size / workers from config."""
    train_ds, val_ds, test_ds = get_datasets(cfg)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False,
                             num_workers=cfg["num_workers"])
    return train_loader, val_loader, test_loader


def describe_dataset(cfg: dict):
    """
    Print dataset size and class distribution — this is the 'Data Understanding'
    deliverable. Run this file directly to see the numbers.
    """
    # Load labels without augmentation for an honest class count.
    _, eval_tf = build_transforms(cfg["image_size"])
    full_train = GTSRB(root=cfg["data_dir"], split="train", download=True, transform=eval_tf)

    labels = [label for _, label in full_train._samples]
    counts = Counter(labels)

    logger.info("Total training images: %d", len(full_train))
    logger.info("Number of classes: %d", len(counts))

    ordered = sorted(counts.items())
    most = max(counts.values())
    least = min(counts.values())
    logger.info("Most common class has %d images; least common has %d images.", most, least)
    logger.info("Imbalance ratio (max/min): %.1fx", most / least)

    logger.info("Per-class counts (class_id: count):")
    for class_id, count in ordered:
        logger.info("  class %2d: %d", class_id, count)


if __name__ == "__main__":
    # Running this file directly triggers the download and prints dataset stats.
    config = load_config()
    describe_dataset(config)