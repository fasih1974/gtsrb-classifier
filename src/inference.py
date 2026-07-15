"""
inference.py
------------
Clean, reusable inference pipeline: input -> preprocess -> model -> output.

Kept deliberately separate from training code so the deployment path has no
dependency on training utilities, data loaders, or augmentation. The FastAPI
service and the CLI both call into this module.

Usage (CLI):
    python src/inference.py --model baseline --image path/to/sign.png
"""

import argparse
import logging

import torch
import yaml
from PIL import Image
from torchvision import transforms

from src.models.models import build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


class TrafficSignClassifier:
    """
    Loads a trained model once and exposes predict(). Designed to be created
    a single time at service startup and reused across requests.
    """

    def __init__(self, model_name: str, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        num_classes = self.cfg["num_classes"]
        image_size = self.cfg["image_size"]

        # Same eval-time preprocessing used during training/evaluation, so the
        # inputs the model sees at inference match what it was trained on.
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # Explicit weight path + explicit loading (production-aware).
        weights_path = (self.cfg["paths"]["baseline_model"] if model_name == "baseline"
                        else self.cfg["paths"]["transfer_model"])
        self.model = build_model(model_name, num_classes, image_size).to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

        # Load the human-readable class label map saved during training.
        with open(self.cfg["paths"]["label_map"], "r") as f:
            self.label_map = yaml.safe_load(f)

        logger.info("Loaded '%s' model on %s.", model_name, self.device)

    def predict(self, image: Image.Image, top_k: int = 3) -> dict:
        """
        Run the full pipeline on one PIL image and return the top-k predictions
        with probabilities. Errors (e.g. a bad image) surface as exceptions to
        the caller, which the API layer turns into clean HTTP responses.
        """
        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]

        top_prob, top_idx = probs.topk(top_k)
        predictions = [
            {"class_id": int(i), "label": self.label_map[int(i)], "probability": float(p)}
            for p, i in zip(top_prob, top_idx)
        ]
        return {
            "model": self.model_name,
            "top_prediction": predictions[0],
            "top_k": predictions,
        }


def main():
    parser = argparse.ArgumentParser(description="Classify a single traffic-sign image.")
    parser.add_argument("--model", choices=["baseline", "transfer"], default="baseline")
    parser.add_argument("--image", required=True, help="Path to an image file.")
    args = parser.parse_args()

    classifier = TrafficSignClassifier(args.model)
    image = Image.open(args.image)
    result = classifier.predict(image)

    logger.info("Prediction: %s", result["top_prediction"])
    logger.info("Top-k: %s", result["top_k"])


if __name__ == "__main__":
    main()