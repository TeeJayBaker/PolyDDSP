"""Monophonic SwiftF0 contours sampled directly on the synthesis frame grid.

The native model has a 256-sample hop at 16 kHz. At hop 64, four offset
evaluations give predictions every 4 ms without MIDI quantization or contour
interpolation. The model's analysis context is unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from polyddsp.preprocess.audio import load_resample
from polyddsp.preprocess.cache import cache_path_for, save_pitch_cache

if TYPE_CHECKING:
    from swift_f0 import SwiftF0

NATIVE_SAMPLE_RATE = 16_000
NATIVE_HOP = 256
VOICING_THRESHOLD = 0.5


def validate_grid(n_voices: int, sample_rate: int, target_hop: int) -> None:
    if n_voices != 1:
        raise ValueError("swift-f0 is monophonic; use n_voices=1 and a single-voice training model")
    if sample_rate != NATIVE_SAMPLE_RATE:
        raise ValueError("swift-f0 caches currently require sample_rate=16000")
    if target_hop < 1 or NATIVE_HOP % target_hop:
        raise ValueError("swift-f0 hop must divide 256 samples (for example 64, 128 or 256)")


def cache_suffix(n_voices: int, sample_rate: int, target_hop: int) -> str:
    validate_grid(n_voices, sample_rate, target_hop)
    return f"swift_f0_v{n_voices}_sr{sample_rate}_hop{target_hop}"


def load_model(*, num_threads: int = 1) -> SwiftF0:
    try:
        from swift_f0 import SwiftF0
    except ImportError as exc:
        raise ImportError("SwiftF0 preprocessing needs the optional dependency: uv sync --extra swift") from exc
    return SwiftF0(threads=num_threads, spin=False)


def to_voices(
    audio: torch.Tensor,
    *,
    target_hop: int = 64,
    model: SwiftF0 | None = None,
    min_freq: float | None = None,
    max_freq: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CPU float32 Hz and binary velocity, each shaped (1, frames).

    Audio must already be mono at 16 kHz. Each offset run retains the entire
    recording, with at most 255 zeros prepended and appended to complete its
    native frame grid. Predictions outside the real audio's complete target
    frames are discarded. All target frames, including the tail, receive a
    model prediction; the contour is never stretched to match the duration.
    """
    validate_grid(1, NATIVE_SAMPLE_RATE, target_hop)
    if audio.ndim != 1:
        raise ValueError("swift-f0 expects mono audio shaped (samples,)")
    signal = audio.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(signal).all():
        raise ValueError("swift-f0 audio must contain only finite samples")
    n_frames = len(signal) // target_hop
    pitch = np.zeros(n_frames, dtype=np.float32)
    velocity = np.zeros(n_frames, dtype=np.float32)
    if not n_frames:
        return torch.from_numpy(pitch[None, :]), torch.from_numpy(velocity[None, :])

    model = model if model is not None else load_model()
    stride = NATIVE_HOP // target_hop
    for phase in range(min(stride, n_frames)):
        offset = phase * target_hop
        left_pad = (-offset) % NATIVE_HOP
        right_pad = (-(left_pad + len(signal))) % NATIVE_HOP
        padded = np.pad(signal, (left_pad, right_pad))
        result = model.detect(padded, NATIVE_SAMPLE_RATE, fmin=min_freq, fmax=max_freq)
        # A padded run starts before the recording. Its first retained native
        # frame sits exactly at `offset` in the original audio timeline.
        first = (left_pad + offset) // NATIVE_HOP
        indices = np.arange(phase, n_frames, stride)
        frequency = np.asarray(result.pitch_hz[first:first + len(indices)])
        confidence = np.asarray(result.confidence[first:first + len(indices)])
        if len(frequency) != len(indices) or len(confidence) != len(indices):
            raise ValueError("SwiftF0 returned an unexpected frame count; no cache was written")
        voiced = (
            np.isfinite(frequency) & (frequency > 0)
            & np.isfinite(confidence) & (confidence >= VOICING_THRESHOLD)
        )
        pitch[indices] = np.where(voiced, frequency, 0)
        velocity[indices] = voiced
    return torch.from_numpy(pitch[None, :]), torch.from_numpy(velocity[None, :])


def precompute_one(
    audio_path: Path,
    sample_rate: int,
    target_hop: int,
    n_voices: int,
    *,
    model: SwiftF0 | None = None,
    min_freq: float | None = None,
    max_freq: float | None = None,
    root: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, bool]:
    """Write only the shared pitch/velocity cache for one audio recording."""
    suffix = cache_suffix(n_voices, sample_rate, target_hop)
    cache = cache_path_for(audio_path, suffix, root=root, output_dir=output_dir)
    if cache.exists() and cache.stat().st_mtime >= audio_path.stat().st_mtime:
        return cache, False
    audio = load_resample(audio_path, sample_rate)
    pitch, velocity = to_voices(
        audio, target_hop=target_hop, model=model,
        min_freq=min_freq, max_freq=max_freq,
    )
    save_pitch_cache(cache, pitch, velocity, "swift-f0")
    return cache, True
