"""
api.py
------
FastAPI service exposing the trained traffic-sign classifier over REST.

Endpoints:
  GET  /health   - simple readiness check.
  POST /predict  - accepts an uploaded image, returns top-k class predictions.

Design notes:
  - The model is loaded ONCE at startup (not per request) via the inference
    module, so requests are fast and memory use is predictable.
  - Which model to serve is controlled by the MODEL_NAME env var (defaults to
    'baseline', our best model), keeping configuration explicit.
  - Errors (bad/corrupt uploads) are caught and returned as clean HTTP 400s.

Run:
    uvicorn src.api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

import io
import logging
import os

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image

from src.inference import TrafficSignClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Choose which trained model to serve. Defaults to the stronger baseline model.
MODEL_NAME = os.getenv("MODEL_NAME", "baseline")

app = FastAPI(
    title="GTSRB Traffic Sign Classifier",
    description="REST API for classifying German traffic-sign images.",
    version="1.0.0",
)

# Load the model a single time when the service starts.
classifier: TrafficSignClassifier | None = None


@app.on_event("startup")
def load_model_on_startup():
    global classifier
    logger.info("Loading model '%s' at startup...", MODEL_NAME)
    classifier = TrafficSignClassifier(MODEL_NAME)
    logger.info("Model ready.")


@app.get("/health")
def health():
    """Readiness probe — confirms the service is up and a model is loaded."""
    return {"status": "ok", "model": MODEL_NAME, "model_loaded": classifier is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accept an uploaded image file and return the top-k predicted classes.

    Pipeline: read bytes -> decode to image -> inference module -> JSON.
    """
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    # Basic input validation.
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    try:
        result = classifier.predict(image)
    except Exception as exc:
        logger.exception("Inference failed.")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    return result