# Sionna 2.x + PyTorch + Streamlit on RTX 3090 (sm_86, CUDA 12.x)
FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

# System deps
#   libgl1, libglib2.0-0, libxrender1, libxext6  -> Mitsuba / Dr.Jit / matplotlib runtime
#   libegl1, libgles2                            -> Sionna RT scene preview
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip \
        git curl ca-certificates \
        libgl1 libglib2.0-0 libxrender1 libxext6 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*

# Isolated venv (avoid mixing with system python on Ubuntu 24.04)
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --upgrade pip wheel

# PyTorch with CUDA 12.6 wheels (heaviest layer — keep it on its own line for caching)
RUN pip install torch --index-url https://download.pytorch.org/whl/cu126

# Sionna stack + Streamlit + viz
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
EXPOSE 8501

CMD ["streamlit", "run", "app/Home.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--browser.gatherUsageStats=false"]
