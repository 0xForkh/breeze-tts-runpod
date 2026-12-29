FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf_cache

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

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
