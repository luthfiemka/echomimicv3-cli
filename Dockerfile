FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Increase pip timeout and retry settings
ENV PIP_DEFAULT_TIMEOUT=300
ENV PIP_RETRY_COUNT=5

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    python3 \
    python3-pip \
    python3-venv \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth=1 https://github.com/antgroup/echomimic_v3.git  /opt/echomimic_v3

WORKDIR /opt/echomimic_v3

# Sanitize requirements:
# 1. Remove torch lines (we install these manually).
# 2. Strip ' @ https://...' URLs to prevent hash mismatch errors.
# 3. Strip '--hash=sha256=...' arguments.
RUN sed -i \
    -e '/^torch/d' \
    -e '/^torchvision/d' \
    -e '/^torchaudio/d' \
    -e 's/ @ https:\/\/.*//' \
    -e 's/ --hash=sha256:[0-9a-fA-F]*//' \
    requirements.txt

# Install PyTorch 2.6+ with CUDA 12.4 (or 12.1 if 12.4 not available)
# Note: Using cu124 for torch 2.6, fallback to cu121 if needed
RUN pip3 install --no-cache-dir --timeout 300 --retries 5 torch>=2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 || \
    pip3 install --no-cache-dir --timeout 600 --retries 10 torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

RUN pip3 install --no-cache-dir -r requirements.txt \
    && pip3 install --no-cache-dir huggingface_hub pyloudnorm

WORKDIR /workspace

# Copy the script
COPY cli/echomimicv3.py /usr/local/bin/echomimicv3

# Fix line endings (remove Windows \r) and set permissions
RUN sed -i 's/\r$//' /usr/local/bin/echomimicv3 && chmod +x /usr/local/bin/echomimicv3

ENV ECHOMIMIC_MODELS_DIR="/workspace/models"
ENV ECHOMIMIC_OUTPUT_DIR="/workspace/output"

# Call python3 explicitly to bypass any shebang/format issues
ENTRYPOINT ["python3", "/usr/local/bin/echomimicv3"]