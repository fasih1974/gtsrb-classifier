"""
make_labels.py
--------------
Utility: (re)writes the GTSRB class-id -> human-readable name map to the label
map file. Training does this automatically now (src/train.py); this script is
only needed if you want to regenerate the file without retraining.
"""
import yaml

from src.labels import GTSRB_CLASSES

with open("outputs/label_map.yaml", "w") as f:
    yaml.safe_dump(GTSRB_CLASSES, f, sort_keys=True)

print("Wrote human-readable label map to outputs/label_map.yaml")
