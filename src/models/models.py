"""
models.py
---------
Defines the two models required by the assessment:

  1. BaselineCNN     - a small convolutional network trained from scratch.
                       Serves as an honest, low-capacity reference point.

  2. build_transfer  - MobileNetV2 pretrained on ImageNet, with the backbone
                       frozen and only a new classifier head trained.

Why these two:
  - The baseline shows what a simple, from-scratch model achieves and gives us
    a reference to judge whether transfer learning is actually worth it.
  - MobileNetV2 is deliberately chosen over heavier nets (ResNet50, etc.)
    because it is lightweight and fast on CPU, matching the "no high-end GPU"
    constraint. Freezing the backbone means we train very few parameters, so
    it trains quickly even without a GPU.
"""

import torch.nn as nn
from torchvision import models


class BaselineCNN(nn.Module):
    """
    A compact 3-block CNN:
        Conv -> ReLU -> Conv -> ReLU -> MaxPool  (x3), then a small classifier.
    Small on purpose: it should train fast on CPU and act as a baseline, not a
    state-of-the-art model.
    """

    def __init__(self, num_classes: int, image_size: int = 48):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # After 3 poolings, a 48x48 image becomes 6x6 spatially.
        reduced = image_size // 8  # 48 -> 6
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * reduced * reduced, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_transfer(num_classes: int):
    """
    MobileNetV2 pretrained on ImageNet.

    Strategy:
      - Load pretrained weights.
      - Freeze the entire feature extractor (backbone) so those parameters are
        not updated — this keeps training cheap and fast on CPU.
      - Replace the final classifier layer with a fresh Linear layer sized to
        our 43 traffic-sign classes. Only this new head is trained.

    This is transfer learning used *because it is justified*: the dataset is
    modest and we have no GPU, so reusing strong ImageNet features beats
    training a large network from scratch.
    """
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze all backbone parameters.
    for param in model.parameters():
        param.requires_grad = False

    # Replace the classifier head (this part stays trainable).
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model


def build_model(name: str, num_classes: int, image_size: int = 48):
    """
    Factory so training code can select a model by name from config/CLI.
        name = "baseline" -> BaselineCNN
        name = "transfer" -> MobileNetV2 transfer model
    """
    name = name.lower()
    if name == "baseline":
        return BaselineCNN(num_classes=num_classes, image_size=image_size)
    if name == "transfer":
        return build_transfer(num_classes=num_classes)
    raise ValueError(f"Unknown model name: {name!r}. Use 'baseline' or 'transfer'.")