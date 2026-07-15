
# GTSRB Traffic Sign Classification

An end-to-end computer vision project that classifies German traffic signs
(43 classes) into their correct categories. The focus of this project is
**ML engineering discipline under realistic compute constraints** - clean
structure, honest evaluation, and a deployment-ready inference path - rather
than chasing state-of-the-art accuracy.

All models here were trained on **CPU only**, with no high-end GPU.

---

## 1. Problem & Dataset

**Task:** Image classification.

**Dataset:** GTSRB - German Traffic Sign Recognition Benchmark, loaded via
`torchvision.datasets.GTSRB`.

**Why this dataset:**
- **Non-trivial** (the assessment explicitly rules out MNIST/CIFAR-10): 43
  classes of real-world traffic signs photographed under varying lighting,
  angle, and motion blur.
- **Natural class imbalance** - a realistic engineering challenge to handle.
- **Small images**, which keeps training feasible on CPU and fits the
  "no high-end GPU" constraint.

**Dataset statistics (training split):**
- Total training images: **26,640**
- Classes: **43**
- Class imbalance: **~10x** (largest class 1,500 images, smallest 150)

The imbalance is significant and is handled explicitly during training (see below).

---

## 2. Data Understanding & Preparation

- **Preprocessing:** all images resized to 48x48 and normalised using ImageNet
  mean/std (so the same transforms work for the pretrained transfer model).
- **Augmentation (training only):** small random rotation, translation, and
  colour jitter to improve generalisation on a limited dataset - kept mild so
  sign shapes are not distorted.
- **Evaluation transforms:** deterministic resize + normalise only (no
  augmentation), so validation/test numbers are stable and comparable.
- **Class imbalance handling:** class-weighted cross-entropy loss, where each
  class is weighted inversely to its frequency. This penalises mistakes on rare
  classes more heavily, without the cost of resampling the dataset.

---

## 3. Data Splitting

GTSRB ships with an official train split and a separate official test split.
- The **test split is never touched during training or tuning** - it is used
  only for final evaluation.
- A **15% validation set** is carved out of the training split (seeded) for
  early stopping and model selection.

| Split | Images |
|-------|--------|
| Train | 22,644 |
| Validation | 3,996 |
| Test | 12,630 |

---

## 4. Models

Two models were trained, as required.

### Model 1 - Baseline CNN (from scratch)
A compact 3-block convolutional network (Conv-ReLU-Conv-ReLU-MaxPool, x3) with
a small dropout classifier head. Deliberately small so it trains quickly on CPU
and serves as an honest reference point.

### Model 2 - Transfer Learning (MobileNetV2)
MobileNetV2 pretrained on ImageNet, with the **backbone frozen** and only a new
classifier head trained.

**Why MobileNetV2 specifically:** it is lightweight and CPU-friendly compared to
heavier networks (e.g. ResNet50). Freezing the backbone means very few
parameters are trained, keeping training cheap - a deliberate compute-aware
choice.

### Hyperparameter tuning

Basic, compute-aware tuning is implemented in `src/tune.py`:

```
python -m src.tune --model baseline
```

Each candidate learning rate (from `tuning.learning_rates` in
`config/config.yaml`) is trained for a few short epochs from the **same seed**
and compared on the **validation set only** - the test set is never used for
tuning. Results are logged as a table and saved to
`outputs/tuning_baseline.yaml`; the winning learning rate is then set as
`training.learning_rate` for the full training run.

**Results (baseline, 3 epochs per candidate, validation set):**

| Learning rate | Best val loss | Best val accuracy |
|---------------|--------------|-------------------|
| **0.001**     | **0.4850**   | **78.2%**         |
| 0.0005        | 0.9078       | 65.4%             |
| 0.003         | 0.9561       | 63.9%             |

`0.001` wins clearly: `0.0005` converges too slowly within the budget, while
`0.003` is unstable early on. The final models are trained with the winning
value (`training.learning_rate: 0.001`).

This is deliberately a small, honest search (a handful of sensible values,
short runs) rather than a grid sweep - on a CPU-only budget that gives most of
the benefit at a fraction of the cost.

---

## 5. Results

Evaluated on the **held-out test set** (12,630 images):

| Model | Test Accuracy | Macro F1 |
|-------|--------------|----------|
| **Baseline CNN** | **92.7%** | **0.91** |
| Transfer (MobileNetV2, frozen) | 35.2% | 0.28 |

Validation accuracy for the baseline was 95.5%; the ~3-point drop on the test
set is expected and indicates a clean, leak-free split.

### Key finding: the simple model won - and this is the interesting result

The from-scratch baseline outperformed the frozen ImageNet transfer model by a
large margin, at **lower** compute cost. This is a deliberate talking point, not
an accident:

1. **Domain mismatch.** MobileNetV2's ImageNet features were learned from large
   natural photographs (animals, objects, textures). Traffic signs at 48x48 are
   flat, geometric, and low-resolution - very different from ImageNet - so those
   frozen features transfer poorly.
2. **Frozen backbone.** To respect the CPU constraint, the backbone was frozen,
   so MobileNetV2 could not adapt its features to signs; only the small head
   learned.
3. **Resolution starvation.** MobileNetV2 expects 224x224 input; feeding it
   48x48 removes much of the detail its filters rely on.
4. **The baseline was purpose-built** for small images and learned
   sign-specific features directly from the target data.

**Engineering conclusion:** transfer learning is not automatically superior - it
depends on the similarity between the source and target domains. For GTSRB, a
small task-specific CNN is both more accurate *and* cheaper to train.

---

## 6. Error Analysis

Quantitative and qualitative error analysis for both models is saved in
`outputs/`:

- `confusion_baseline.png`, `confusion_transfer.png` - confusion matrices.
- `errors_baseline.png`, `errors_transfer.png` - grids of the most
  **confident wrong** predictions (the most informative failures).

**Common failure modes (baseline):** the weakest classes are the rarer ones and
visually similar signs - e.g. class 21 (Double curve, recall ~0.60) and several
speed-limit / warning-triangle classes that look alike at low resolution. These
are exactly the classes where more data or higher input resolution would help
most.

---

## 7. Inference & Deployment

Training and inference code are cleanly separated. The inference pipeline
(`src/inference.py`) is a self-contained input -> preprocess -> model -> output
path with no dependency on training utilities.

Inference is exposed two ways:

**CLI:**
```
python -m src.inference --model baseline --image samples/sample_0_trueclass_16.png
```

**REST API (FastAPI):**
```
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000/docs` and use `POST /predict` to upload an
image. Example response:
```
{
  "model": "baseline",
  "top_prediction": {"class_id": 16, "label": "Vehicles over 3.5t prohibited", "probability": 1.0},
  "top_k": [ ... ]
}
```
The model is loaded once at startup; which model to serve is set via the
`MODEL_NAME` environment variable (defaults to `baseline`).

**Docker:**
```
docker build -t gtsrb-classifier .
docker run -p 8000:8000 gtsrb-classifier
```
The image installs CPU-only PyTorch wheels (no CUDA bloat) and copies only
what inference needs: the code, config, trained weights, and label map.
Serve the transfer model with `-e MODEL_NAME=transfer`.

---

## 8. Project Structure

```
gtsrb-classifier/
  config/
    config.yaml          # all tunable settings (no hardcoding)
  src/
    data/
      dataset.py         # download, transforms, augmentation, splits, stats
    models/
      models.py          # BaselineCNN + MobileNetV2 transfer + factory
    labels.py            # official class-id -> sign-name map
    train.py             # training loop, weighted loss, early stopping
    tune.py              # basic hyperparameter (learning-rate) tuning
    evaluate.py          # metrics, confusion matrix, error grids
    inference.py         # clean inference pipeline (load once, predict)
    api.py               # FastAPI REST service
  outputs/               # trained weights + evaluation images + tuning results
  make_sample.py         # saves sample test images for demo
  make_labels.py         # regenerates the label map without retraining
  Dockerfile             # CPU-only inference service image
  requirements.txt
  .gitignore
  README.md
```

---

## 9. How to Run

```
# 1. Create environment and install dependencies
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt

# 2. (Optional) inspect the dataset - downloads GTSRB on first run
python -m src.data.dataset

# 3. (Optional) tune the learning rate on the validation set
python -m src.tune --model baseline

# 4. Train both models (also writes the human-readable label map)
python -m src.train --model baseline
python -m src.train --model transfer

# 5. Evaluate (writes metrics + images to outputs/)
python -m src.evaluate --model baseline
python -m src.evaluate --model transfer

# 6. Serve the API
uvicorn src.api:app --host 127.0.0.1 --port 8000

# ... or serve it with Docker
docker build -t gtsrb-classifier .
docker run -p 8000:8000 gtsrb-classifier
```

---

## 10. Compute Awareness & Future Work

Every choice here reflects a CPU-only budget: small input size, a compact
baseline, a frozen lightweight backbone, mild augmentation, and early stopping.

**With more compute, I would explore:**
- **Fine-tuning** (unfreezing) MobileNetV2's later blocks, and using a higher
  input resolution (e.g. 224x224), to give transfer learning a fair chance.
- A backbone **pretrained on data closer to signs**, or self-supervised
  pretraining on the traffic-sign domain.
- Targeted **augmentation or oversampling** for the weakest, rarest classes
  identified in the error analysis.
- A **broader hyperparameter search** (augmentation strength, batch size,
  schedulers) beyond the basic learning-rate comparison in `src/tune.py`.

The priority throughout was correct methodology, clear reasoning, and clean,
reproducible engineering over marginal accuracy gains.
```

