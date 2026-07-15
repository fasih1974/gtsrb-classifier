# Dockerized inference service for the GTSRB classifier.
#
# Build:  docker build -t gtsrb-classifier .
# Run:    docker run -p 8000:8000 gtsrb-classifier
# Then:   open http://127.0.0.1:8000/docs and POST an image to /predict.
#
# Serve the transfer model instead:
#         docker run -p 8000:8000 -e MODEL_NAME=transfer gtsrb-classifier

FROM python:3.12-slim

WORKDIR /app

# Install CPU-only torch/torchvision first (much smaller than the default
# CUDA wheels), then the rest of the dependencies.
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 \
        --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Only what inference needs: code, config, trained weights + label map.
COPY src/ src/
COPY config/ config/
COPY outputs/baseline.pth outputs/transfer.pth outputs/label_map.yaml outputs/

# Which trained model to serve (see src/api.py).
ENV MODEL_NAME=baseline

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
