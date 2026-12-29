FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ARG BREEZE_MODEL_REPO=BreezeBlue/breeze-tts-2
ARG BREEZE_MODEL_REVISION=3e28c5151381a722f1d8661b4118c298caa77aa4

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/hf_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    BREEZE_MODEL_REPO=${BREEZE_MODEL_REPO} \
    BREEZE_MODEL_REVISION=${BREEZE_MODEL_REVISION}

RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends \
      git g++ sox ffmpeg libsndfile1 ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone --depth 1 https://github.com/breezeblue-ai/breeze-tts.git /app/breeze-tts

# torch==2.9.1 is already installed in the base image; install remaining deps cleanly
RUN pip install --no-cache-dir \
      torchaudio==2.9.1 \
      qwen-tts==0.1.1 \
      transformers==4.57.3 \
      "huggingface-hub>=0.34" \
      "numpy>=2.0" \
      "soundfile>=0.13" \
      "runpod>=1.7.0"

# One layer per large weight shard so registries and RunPod hosts pull them in parallel
RUN python -c "import os; from huggingface_hub import snapshot_download as d; d(os.environ['BREEZE_MODEL_REPO'], revision=os.environ['BREEZE_MODEL_REVISION'], ignore_patterns=['assets/*', 'model-0000*-of-*.safetensors'])"
RUN python -c "import os; from huggingface_hub import snapshot_download as d; d(os.environ['BREEZE_MODEL_REPO'], revision=os.environ['BREEZE_MODEL_REVISION'], allow_patterns=['model-00001-of-*.safetensors'])"
RUN python -c "import os; from huggingface_hub import snapshot_download as d; d(os.environ['BREEZE_MODEL_REPO'], revision=os.environ['BREEZE_MODEL_REVISION'], allow_patterns=['model-00002-of-*.safetensors'])" && \
    du -sh /app/hf_cache

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
