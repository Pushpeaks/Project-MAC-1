FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    QDRANT_MODE=local \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    TORCH_HOME=/home/user/.cache/torch \
    EASYOCR_MODULE_PATH=/home/user/.EasyOCR

# System libs required by OpenCV, PyMuPDF, and Pillow rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only PyTorch first to keep the Docker image lean and build fast
RUN pip install --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

RUN mkdir -p watched_docs .cache/snapshots .cache/rendered_pages .cache/debug_diffs .cache/qdrant_local \
             /home/user/.cache/huggingface /home/user/.cache/torch /home/user/.EasyOCR && \
    chown -R user:user /app /home/user

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
