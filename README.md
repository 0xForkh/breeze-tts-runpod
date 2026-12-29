# Breeze TTS 2 on RunPod Serverless

Custom Docker image (`ghcr.io/0xforkh/breeze-tts-runpod:latest`, plus an immutable `:sha-<commit>` tag per build) for running [Breeze TTS 2](https://github.com/breezeblue-ai/breeze-tts) on RunPod Serverless with `--fast-all` CUDA Graph acceleration.

The model (`BREEZE_MODEL_REPO` at the pinned `BREEZE_MODEL_REVISION`, ~7.7 GB) is baked into `/app/hf_cache` at build time, and the worker loads it with `HF_HUB_OFFLINE=1`, so cold starts don't download anything. An attached RunPod Network Volume cache at `/runpod-volume/hf_cache` takes precedence (online mode). The template needs `containerDiskInGb` of at least 30.
