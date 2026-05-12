# Local lint/dev image — CPU only, runs on Mac via Docker Desktop.
# Forces linux/amd64 so sionna-rt / mitsuba / drjit wheels resolve cleanly
# on Apple Silicon (Rosetta). Fine for IDE intellisense and CPU-side phy work;
# GPU / RT work belongs in the remote (ou) container.
FROM --platform=linux/amd64 python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates \
        libgl1 libglib2.0-0 libxrender1 libxext6 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip wheel

# CPU-only PyTorch keeps the image small (no CUDA libs).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

RUN pip install \
        sionna \
        sionna-rt \
        streamlit \
        plotly \
        matplotlib \
        numpy \
        scipy \
        h5py \
        ipython \
        pytest \
        pytest-cov

WORKDIR /workspace
