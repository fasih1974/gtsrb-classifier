import os
from torchvision.datasets import GTSRB

os.makedirs("samples", exist_ok=True)
test_ds = GTSRB(root="data", split="test", download=False, transform=None)

for i in range(5):
    image, label = test_ds[i]
    path = f"samples/sample_{i}_trueclass_{label}.png"
    image.save(path)
    print("Saved", path)

print("Done.")