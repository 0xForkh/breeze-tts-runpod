#!/usr/bin/env python3
"""RunPod Serverless handler for Breeze TTS 2 (Voice Clone, Voice Direction, Voice Design)."""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import runpod
import soundfile as sf
import torch

# Must run before huggingface_hub is imported: it reads HF_HUB_OFFLINE at import time.
if Path("/runpod-volume/hf_cache").exists():
    os.environ["HF_HOME"] = "/runpod-volume/hf_cache"
elif Path("/app/hf_cache").exists():
    os.environ["HF_HOME"] = "/app/hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
else:
    os.environ.setdefault("HF_HOME", "/tmp/hf_cache")

sys.path.insert(0, "/app/breeze-tts")

from huggingface_hub import snapshot_download
from breeze_infer.runtime import (
    load_runtime,
    resolve_device,
    set_all_seeds,
    update_generation_config_for_breeze,
)
from breeze_infer.templates import get_template, prepare_inputs, select_template_name
from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
from models.warmup_profile import load_warmup_profile

MODEL_REPO = os.environ.get("BREEZE_MODEL_REPO", "BreezeBlue/breeze-tts-2")
MODEL_REVISION = os.environ.get("BREEZE_MODEL_REVISION") or None
USE_FAST_ALL = os.environ.get("BREEZE_FAST_ALL", "1") == "1"

# Global singleton initialized once per worker boot
_INIT_METRICS: dict[str, Any] = {}
_TOKENIZER = None
_MODEL = None
_AUDIO_TOKENIZER = None
_RUNTIME = None


def init_model() -> None:
    global _TOKENIZER, _MODEL, _AUDIO_TOKENIZER, _RUNTIME, _INIT_METRICS
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    model_path = Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION))
    t_dl = time.time() - t0

    t_l0 = time.time()
    _TOKENIZER, _MODEL, _AUDIO_TOKENIZER = load_runtime(
        model_path,
        device=resolve_device(),
        attn_implementation="eager",
    )
    update_generation_config_for_breeze(_MODEL)
    t_load = time.time() - t_l0

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    fast_enabled = USE_FAST_ALL and vram_gb >= 20.0

    config = FastStreamingConfig(
        max_new_tokens=1500,
        max_seq_len=2048,
        fast_all=fast_enabled,
        repetition_penalty=1.1,
    )
    _RUNTIME = FastBreezeStreamingRuntime(
        _MODEL, _AUDIO_TOKENIZER, config, tokenizer=_TOKENIZER
    )

    t_warm = 0.0
    if fast_enabled:
        t_w0 = time.time()
        profile = load_warmup_profile(Path("/app/breeze-tts/configs/fast.json"))
        profile = replace(profile, codec_chunk_frames=_RUNTIME.codec_chunk_frames)
        _RUNTIME.warmup_from_profile(profile)
        t_warm = time.time() - t_w0

    _INIT_METRICS = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_gb": round(vram_gb, 1),
        "fast_all": fast_enabled,
        "hf_home": os.environ["HF_HOME"],
        "hf_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
        "hf_download_s": round(t_dl, 2),
        "model_load_s": round(t_load, 2),
        "warmup_s": round(t_warm, 2),
        "total_init_s": round(time.time() - t0, 2),
    }
    print(f"[breeze-worker] ready: {_INIT_METRICS}", flush=True)


def trim_silence(
    audio: np.ndarray, sr: int, threshold: float = 0.008, pad_s: float = 0.08
) -> np.ndarray:
    mask = np.abs(audio) > threshold
    if not np.any(mask):
        return audio
    idx = np.where(mask)[0]
    pad = int(pad_s * sr)
    return audio[max(0, idx[0] - pad) : min(len(audio), idx[-1] + pad)]


def encode_audio(
    audio: np.ndarray, sr: int, fmt: str = "mp3", loudnorm: bool = True
) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        raw_wav = Path(td) / "raw.wav"
        out_path = Path(td) / f"out.{fmt}"
        sf.write(raw_wav, audio, sr, subtype="PCM_16")

        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(raw_wav)]
        if loudnorm:
            cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
        cmd += ["-ar", str(sr), "-ac", "1"]
        if fmt == "mp3":
            cmd += ["-c:a", "libmp3lame", "-b:a", "192k"]
        else:
            cmd += ["-c:a", "pcm_s16le"]
        cmd.append(str(out_path))
        subprocess.run(cmd, check=True)
        return out_path.read_bytes()


def handler(job: dict[str, Any]) -> dict[str, Any]:
    inp = job.get("input") or {}
    segments = inp.get("segments")
    if not segments:
        text = inp.get("text", "").strip()
        if not text:
            return {"error": "Provide 'text' or non-empty 'segments' list"}
        segments = [text]

    ref_text = (inp.get("ref_text") or "").strip() or None
    instruction = (inp.get("instruction") or "").strip() or None
    cfg_scale = float(inp.get("cfg_scale", 1.0 if not instruction else 3.5))
    seed = int(inp.get("seed", 42))
    pause_sec = float(inp.get("pause_sec", 0.65))
    loudnorm = bool(inp.get("loudnorm", True))
    fmt = str(inp.get("format", "mp3")).lower()
    if fmt not in ("mp3", "wav"):
        fmt = "mp3"

    tmp_ref_file = None
    ref_audio_path = inp.get("ref_audio_path")
    ref_audio_b64 = inp.get("ref_audio_b64")

    try:
        if ref_audio_b64:
            raw_bytes = base64.b64decode(ref_audio_b64)
            tmp_ref_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_ref_file.write(raw_bytes)
            tmp_ref_file.close()
            ref_audio_path = tmp_ref_file.name

        t_gen0 = time.time()
        parts: list[np.ndarray] = []
        pause = np.zeros(int(pause_sec * _RUNTIME.sample_rate), dtype=np.float32)

        for idx, seg_text in enumerate(segments):
            seg_seed = seed + idx
            req: dict[str, Any] = {
                "id": f"seg_{idx}",
                "text": seg_text.strip(),
                "speaker": "S0",
            }
            if instruction:
                req["instruction"] = instruction
            if ref_audio_path and ref_text:
                req["ref_audio_path"] = ref_audio_path
                req["ref_text"] = ref_text

            template_name = select_template_name(req)
            set_all_seeds(seg_seed)
            inputs = prepare_inputs(
                _TOKENIZER,
                _AUDIO_TOKENIZER,
                _MODEL,
                [req],
                get_template(template_name),
                guidance_scale=cfg_scale,
                guidance_scale_ref=None,
                guidance_scale_ins=None,
            )
            chunks = [
                c.audio
                for c in _RUNTIME.iter_audio_chunks(
                    inputs, request_id=f"seg_{idx}", seed=seg_seed
                )
            ]
            seg_audio = (
                np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            )
            seg_audio = trim_silence(seg_audio, _RUNTIME.sample_rate)
            parts.append(seg_audio)
            if idx < len(segments) - 1 and pause_sec > 0:
                parts.append(pause)

        full_audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        gen_s = time.time() - t_gen0
        duration_s = len(full_audio) / _RUNTIME.sample_rate
        out_bytes = encode_audio(
            full_audio, _RUNTIME.sample_rate, fmt=fmt, loudnorm=loudnorm
        )

        return {
            "audio_b64": base64.b64encode(out_bytes).decode("ascii"),
            "format": fmt,
            "sample_rate": _RUNTIME.sample_rate,
            "duration_s": round(duration_s, 2),
            "gen_s": round(gen_s, 2),
            "rtf": round(gen_s / duration_s, 3) if duration_s > 0 else 0,
            "init_metrics": _INIT_METRICS,
        }
    finally:
        if tmp_ref_file and Path(tmp_ref_file.name).exists():
            Path(tmp_ref_file.name).unlink(missing_ok=True)


if __name__ == "__main__":
    init_model()
    runpod.serverless.start({"handler": handler})
