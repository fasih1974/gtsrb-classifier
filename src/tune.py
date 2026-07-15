"""
tune.py
-------
Basic hyperparameter tuning (the assessment's "Perform basic hyperparameter
tuning" requirement), done in a compute-aware way:

  - Candidate learning rates come from config (tuning.learning_rates).
  - Each candidate trains for a small number of epochs (tuning.epochs) and is
    scored on the *validation* set - the test set is never touched here.
  - Every candidate starts from the same seed, so the comparison is fair.
  - Results are logged as a table and saved to outputs/tuning_<model>.yaml.

This is deliberately a small, honest search rather than a large grid sweep:
on a CPU-only budget, a short comparison of a few sensible values gives most
of the benefit at a fraction of the cost.

Usage:
    python -m src.tune --model baseline
"""

import argparse
import logging

import torch
import torch.nn as nn
import yaml

from src.data.dataset import load_config, get_dataloaders
from src.models.models import build_model
from src.train import compute_class_weights, run_one_epoch

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def tune(model_name: str, cfg: dict) -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Tuning '%s' on device: %s", model_name, device)

    num_classes = cfg["num_classes"]
    image_size = cfg["image_size"]
    learning_rates = cfg["tuning"]["learning_rates"]
    epochs = cfg["tuning"]["epochs"]

    train_loader, val_loader, _ = get_dataloaders(cfg)

    class_weights = compute_class_weights(cfg, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    results = []
    for lr in learning_rates:
        # Same seed for every candidate so each starts from identical weights
        # and sees the same augmentation stream - a fair comparison.
        torch.manual_seed(cfg["seed"])

        model = build_model(model_name, num_classes, image_size).to(device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=lr)

        logger.info("--- learning_rate = %g ---", lr)
        best_val_loss, best_val_acc = float("inf"), 0.0
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = run_one_epoch(model, train_loader, criterion,
                                                  optimizer, device, train=True)
            val_loss, val_acc = run_one_epoch(model, val_loader, criterion,
                                              optimizer, device, train=False)
            logger.info("Epoch %d/%d | train_loss %.4f acc %.3f | val_loss %.4f acc %.3f",
                        epoch, epochs, train_loss, train_acc, val_loss, val_acc)
            if val_loss < best_val_loss:
                best_val_loss, best_val_acc = val_loss, val_acc

        results.append({
            "learning_rate": lr,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(best_val_acc, 4),
        })

    # Report the comparison and the winner.
    results_sorted = sorted(results, key=lambda r: r["best_val_loss"])
    logger.info("Tuning results (best first):")
    logger.info("  %-15s %-14s %s", "learning_rate", "best_val_loss", "best_val_acc")
    for r in results_sorted:
        logger.info("  %-15g %-14.4f %.4f", r["learning_rate"], r["best_val_loss"], r["best_val_acc"])
    winner = results_sorted[0]["learning_rate"]
    logger.info("Best learning rate: %g -> set training.learning_rate in config/config.yaml "
                "and run the full training.", winner)

    out_path = f"outputs/tuning_{model_name}.yaml"
    with open(out_path, "w") as f:
        yaml.safe_dump({"model": model_name, "epochs_per_candidate": epochs,
                        "results": results_sorted, "best_learning_rate": winner}, f,
                       sort_keys=False)
    logger.info("Saved tuning results to %s", out_path)
    return results_sorted


def main():
    parser = argparse.ArgumentParser(description="Basic LR tuning for a GTSRB classifier.")
    parser.add_argument("--model", choices=["baseline", "transfer"], default="baseline")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tune(args.model, cfg)


if __name__ == "__main__":
    main()
