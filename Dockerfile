# Deliberately NOT a pytorch/pytorch CUDA base image: torch's own pip wheel
# (see requirements.txt's torch>=2.12.0) bundles the CUDA runtime libraries it
# needs (nvidia-cublas-cuXX, nvidia-cudnn-cuXX, nvidia-nccl-cuXX, etc.), so a
# CUDA-preinstalled base just duplicates several GB of that on top of what pip
# installs — and the base image's CUDA version (12.1) had already drifted
# from what torch>=2.12.0 actually requires (CUDA 13.x), silently wasting a
# multi-GB layer that was never used. GPU access at `docker run --gpus all`
# comes from the host's NVIDIA driver + Container Toolkit; the driver itself
# never needs to live in the image.
FROM python:3.12-slim

# Set working directory
WORKDIR /workspace

# git: some HF Hub model repos are still fetched via git rather than the HTTP API.
# build-essential: safety net in case any dependency lacks a prebuilt wheel
#   for this platform (all of requirements.txt currently ships one, so this
#   rarely does anything, but it's cheap insurance against a future pip resolve).
# libgomp1: OpenMP runtime required by torch/numpy at import time — present by
#   default in the old pytorch/pytorch base image, absent on python:3.12-slim.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source tree
COPY . .

# Set offline mode environment variables
ENV HF_HUB_OFFLINE=1
ENV TOKENIZERS_PARALLELISM=false
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Default command: run pytest then start pipeline
CMD ["bash", "-c", "pytest tests/ && python3 scripts/full_pipeline.py"]
