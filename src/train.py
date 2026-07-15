"""
train.py
--------
Trains one model (baseline or transfer) on GTSRB.

Covers the assessment's "Model Selection & Training" requirements:
  - Trains a chosen model selected via a command-line argument.
  - Handles class imbalance using class-weighted cross-entropy loss.
  - Uses a validation set + early stopping so we don't overtrain or waste
    CPU cycles (compute-aware).
  - Saves the best model weights and the class label map for inference.

Usage:
    python src/train.py --model baseline
    python src/train.py --model transfer
"""

import argparse
import logging
from collections import Counter

import torch
import torch.nn as nn
import yaml
from torchvision.datasets import GTSRB

from src.data.dataset import load_config, get_dataloaders, build_transforms
from src.labels import GTSRB_CLASSES
from src.models.models import build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def compute_class_weights(cfg: dict, num_classes: int) -> torch.Tensor:
    """
    Handle class imbalance.

    GTSRB is ~10x imbalanced (smallest class 150 imgs, largest 1500). We weight
    each class inversely to its frequency, so the loss penalises mistakes on
    rare classes more. This is cheaper than resampling and works well here.
    """
    _, eval_tf = build_transforms(cfg["image_size"])
    full_train = GTSRB(root=cfg["data_dir"], split="train", download=False, transform=eval_tf)
    labels = [label for _, label in full_train._samples]
    counts = Counter(labels)

    total = sum(counts.values())
    weights = torch.zeros(num_classes)
    for class_id in range(num_classes):
        # Inverse-frequency weighting; guard against any empty class.
        weights[class_id] = total / (num_classes * counts.get(class_id, 1))
    return weights


def run_one_epoch(model, loader, criterion, optimizer, device, train: bool):
    """Run a single pass over `loader`. If train=True, also backprop + step."""
    model.train() if train else model.eval()
    total_loss, correct, seen = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            seen += images.size(0)

    avg_loss = total_loss / seen
    accuracy = correct / seen
    return avg_loss, accuracy


def train(model_name: str, cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    num_classes = cfg["num_classes"]
    image_size = cfg["image_size"]

    train_loader, val_loader, _ = get_dataloaders(cfg)

    model = build_model(model_name, num_classes, image_size).to(device)

    # Class-weighted loss to address imbalance.
    class_weights = compute_class_weights(cfg, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Only optimise parameters that require gradients. For the transfer model
    # the frozen backbone is skipped automatically, so training stays cheap.
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=cfg["training"]["learning_rate"])

    epochs = cfg["training"]["epochs"]
    patience = cfg["training"]["patience"]

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    # Choose save path based on model name.
    save_path = (cfg["paths"]["baseline_model"] if model_name == "baseline"
                 else cfg["paths"]["transfer_model"])

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_one_epoch(model, train_loader, criterion,
                                               optimizer, device, train=True)
        val_loss, val_acc = run_one_epoch(model, val_loader, criterion,
                                           optimizer, device, train=False)

        logger.info(
            "Epoch %d/%d | train_loss %.4f acc %.3f | val_loss %.4f acc %.3f",
            epoch, epochs, train_loss, train_acc, val_loss, val_acc
        )

        # Early stopping: keep the best model by validation loss.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), save_path)
            logger.info("  -> val_loss improved; saved model to %s", save_path)
        else:
            epochs_without_improvement += 1
            logger.info("  -> no improvement (%d/%d)", epochs_without_improvement, patience)
            if epochs_without_improvement >= patience:
                logger.info("Early stopping triggered.")
                break

    # Save the human-readable class label map once, for inference to use.
    with open(cfg["paths"]["label_map"], "w") as f:
        yaml.safe_dump(GTSRB_CLASSES, f, sort_keys=True)

    logger.info("Training complete. Best val_loss: %.4f", best_val_loss)


def main():
    parser = argparse.ArgumentParser(description="Train a GTSRB classifier.")
    parser.add_argument("--model", choices=["baseline", "transfer"], required=True,
                        help="Which model to train.")
    parser.add_argument("--config", default="config/config.yaml",
                        help="Path to the config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(args.model, cfg)


if __name__ == "__main__":
    main()