"""
evaluate.py
-----------
Evaluates a trained model on the held-out GTSRB test set.

Covers the assessment's "Evaluation & Error Analysis" requirements:
  - Runs the model on the untouched test split (proper methodology).
  - Reports accuracy, macro F1, and a full per-class precision/recall/F1 report.
  - Saves a confusion-matrix image (quantitative failure view).
  - Saves a grid of the most-confident *wrong* predictions (qualitative error
    analysis) so failure modes can be inspected visually.

Usage:
    python src/evaluate.py --model baseline
    python src/evaluate.py --model transfer
"""

import argparse
import logging
import os

import matplotlib
matplotlib.use("Agg")  # no display needed; save figures to file
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)

from src.data.dataset import load_config, get_dataloaders
from src.models.models import build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def gather_predictions(model, loader, device):
    """Run the model over the loader and collect predictions, labels, and the
    per-sample confidence of the predicted class (for finding worst errors)."""
    model.eval()
    all_preds, all_labels, all_conf = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            conf, preds = probs.max(dim=1)

            all_preds.append(preds.cpu())
            all_labels.append(labels)
            all_conf.append(conf.cpu())

    return (torch.cat(all_preds).numpy(),
            torch.cat(all_labels).numpy(),
            torch.cat(all_conf).numpy())


def save_confusion_matrix(labels, preds, num_classes, out_path):
    """Save a confusion matrix heatmap so we can see which classes get confused."""
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix (test set)")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved confusion matrix to %s", out_path)


def save_error_grid(loader, preds, labels, conf, out_path, max_images=16):
    """
    Save a grid of the most confident *wrong* predictions.

    High-confidence mistakes are the most informative failure mode: the model
    was sure and still wrong. We reload images in order (loader is not shuffled
    for test) and pick the worst offenders.
    """
    # Indices where prediction was wrong, sorted by confidence (highest first).
    wrong = np.where(preds != labels)[0]
    if len(wrong) == 0:
        logger.info("No misclassifications found — skipping error grid.")
        return
    wrong_sorted = wrong[np.argsort(-conf[wrong])][:max_images]
    wrong_set = set(wrong_sorted.tolist())

    # Walk the (unshuffled) test set to grab those specific images.
    collected = {}
    idx = 0
    for images, _ in loader:
        for img in images:
            if idx in wrong_set:
                collected[idx] = img
            idx += 1
        if len(collected) == len(wrong_set):
            break

    # Undo normalisation for display.
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    cols = 4
    rows = (len(wrong_sorted) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = np.array(axes).reshape(-1)

    for plot_i, sample_idx in enumerate(wrong_sorted):
        img = collected[sample_idx] * std + mean
        img = img.clamp(0, 1).permute(1, 2, 0).numpy()
        ax = axes[plot_i]
        ax.imshow(img)
        ax.set_title(f"true {labels[sample_idx]} / pred {preds[sample_idx]}\nconf {conf[sample_idx]:.2f}",
                     fontsize=9)
        ax.axis("off")

    for ax in axes[len(wrong_sorted):]:
        ax.axis("off")

    fig.suptitle("Most confident misclassifications", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved error analysis grid to %s", out_path)


def evaluate(model_name: str, cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Evaluating '%s' model on device: %s", model_name, device)

    num_classes = cfg["num_classes"]
    image_size = cfg["image_size"]

    # We only need the test loader here.
    _, _, test_loader = get_dataloaders(cfg)

    # Load the trained weights.
    weights_path = (cfg["paths"]["baseline_model"] if model_name == "baseline"
                    else cfg["paths"]["transfer_model"])
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"No trained weights at {weights_path}. Train the model first.")

    model = build_model(model_name, num_classes, image_size).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))

    preds, labels, conf = gather_predictions(model, test_loader, device)

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    logger.info("Test accuracy: %.4f", acc)
    logger.info("Macro F1 (treats all classes equally, good for imbalance): %.4f", macro_f1)

    logger.info("Per-class report:\n%s",
                classification_report(labels, preds, zero_division=0))

    os.makedirs("outputs", exist_ok=True)
    save_confusion_matrix(labels, preds, num_classes,
                          f"outputs/confusion_{model_name}.png")
    save_error_grid(test_loader, preds, labels, conf,
                    f"outputs/errors_{model_name}.png")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained GTSRB classifier.")
    parser.add_argument("--model", choices=["baseline", "transfer"], required=True)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    evaluate(args.model, cfg)


if __name__ == "__main__":
    main()