"""Single RawAudioDataset — handles every experiment via constructor flags.

Each epoch yields one randomly-cropped 4 s clip per non-overlapping 4 s window
contained in the active split's source audio. Train crops are stochastic;
val crops are deterministic per `idx`.
"""
from __future__ import annotations

import functools
import random
from pathlib import Path
from typing import Literal

import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

from polyddsp.preprocess import cache_path_for


def _file_duration(path: Path) -> float:
    """Audio duration in seconds without loading samples."""
    info = sf.info(str(path))
    return info.frames / float(info.samplerate)


def _load_resample(path: Path, target_sr: int) -> torch.Tensor:
    """Load mono float32 at target_sr."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    audio = torch.from_numpy(wav)
    if sr != target_sr:
        audio = AF.resample(audio, orig_freq=sr, new_freq=target_sr)
    return audio


@functools.lru_cache(maxsize=64)
def _load_cached(path_str: str, target_sr: int) -> torch.Tensor:
    """Per-process cache of resampled full-file audio. ~15 MB per 4-min file."""
    return _load_resample(Path(path_str), target_sr)


@functools.lru_cache(maxsize=64)
def _load_bp_cache_cached(path_str: str) -> dict[str, object]:
    """Per-process cache of pitch allocation tensors and optional source metadata."""
    return torch.load(path_str, map_location="cpu", weights_only=True)


def select_strongest_voices(
    pitch: torch.Tensor, velocity: torch.Tensor, n_voices: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the strongest active notes per frame, preserving retained slot IDs.

    Ties favor the lower source slot. Selection can interrupt a note and restore
    it later. Process the full recording before cropping so crop boundaries do
    not change the allocation. Source cache tensors are never modified.
    """
    if pitch.ndim != 2 or velocity.shape != pitch.shape:
        raise ValueError("pitch and velocity must have matching (voices, frames) shapes")
    if (
        not isinstance(n_voices, int) or isinstance(n_voices, bool)
        or not 1 <= n_voices <= pitch.shape[0]
    ):
        raise ValueError("n_voices must be an integer between 1 and the cached voice count")
    if n_voices == pitch.shape[0]:
        return pitch, velocity

    count = pitch.shape[1]
    selected_pitch = pitch.new_zeros(n_voices, count)
    selected_velocity = velocity.new_zeros(n_voices, count)
    if count == 0:
        return selected_pitch, selected_velocity

    active = pitch > 0
    scores = velocity.masked_fill(~active, -torch.inf)
    strongest = torch.argsort(scores, dim=0, descending=True, stable=True)[:n_voices]
    selected = torch.zeros_like(active).scatter_(0, strongest, True) & active
    changes = (selected[:, 1:] != selected[:, :-1]).any(dim=0)
    boundaries = [0, *((changes.nonzero().flatten() + 1).tolist()), count]
    assignments: dict[int, int] = {}
    for start, end in zip(boundaries, boundaries[1:]):
        sources = selected[:, start].nonzero().flatten().tolist()
        assignments = {source: slot for source, slot in assignments.items() if source in sources}
        free = iter(sorted(set(range(n_voices)) - set(assignments.values())))
        for source in sources:
            if source not in assignments:
                assignments[source] = next(free)
        if assignments:
            source_indices = list(assignments)
            slots = list(assignments.values())
            selected_pitch[slots, start:end] = pitch[source_indices, start:end]
            selected_velocity[slots, start:end] = velocity[source_indices, start:end]
    return selected_pitch, selected_velocity


@functools.lru_cache(maxsize=64)
def _load_selected_pitch_cache(path_str: str, n_voices: int) -> dict[str, object]:
    blob = _load_bp_cache_cached(path_str)
    pitch, velocity = select_strongest_voices(blob["pitch"], blob["velocity"], n_voices)
    return {**blob, "pitch": pitch, "velocity": velocity}


def _random_window_with_start(
    audio: torch.Tensor, n_samples: int, rng: random.Random
) -> tuple[torch.Tensor, int]:
    """Random n_samples crop. Zero-pads files shorter than the window. Returns (clip, start)."""
    if audio.shape[-1] >= n_samples:
        start = rng.randint(0, audio.shape[-1] - n_samples)
        return audio[start:start + n_samples].clone(), start
    pad = n_samples - audio.shape[-1]
    return torch.cat([audio, audio.new_zeros(pad)], dim=0), 0


class RawAudioDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: Literal["train", "val"],
        sample_rate: int = 16_000,
        clip_seconds: float = 4.0,
        seed: int = 0,
        file_glob: str = "**/*.wav",
        pitch_cache_kind: Literal["basic-pitch", "neutone", "ground_truth"] | None = None,
        pitch_cache_source: str | None = None,
        pitch_cache_suffix: str | None = None,
        pitch_cache_root: str | None = None,
        f0_hop: int = 64,
        n_voices: int | None = None,
        max_voices: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.clip_seconds = clip_seconds
        self.clip_samples = int(clip_seconds * sample_rate)
        self.seed = seed
        self.split = split
        self.f0_hop = f0_hop
        self.n_voices = n_voices
        self.max_voices = max_voices
        if max_voices is not None:
            if (
                not isinstance(max_voices, int) or isinstance(max_voices, bool)
                or n_voices is None or not 1 <= max_voices <= n_voices
            ):
                raise ValueError("max_voices must be an integer between 1 and the cached voice count")
            if pitch_cache_kind is None:
                raise ValueError("max_voices requires a pitch cache")

        self.pitch_cache_kind = pitch_cache_kind
        self.pitch_cache_source = pitch_cache_source
        self.pitch_cache_suffix = pitch_cache_suffix
        self.pitch_cache_root = Path(pitch_cache_root) if pitch_cache_root is not None else None

        files = sorted(self.root.glob(file_glob))
        if not files:
            raise FileNotFoundError(f"No audio files in {self.root} matching {file_glob}")
        rng = random.Random(seed)
        shuffled = files.copy()
        rng.shuffle(shuffled)
        cut = int(0.8 * len(shuffled))
        self.active = shuffled[:cut] if split == "train" else shuffled[cut:]

        self.file_durations = [_file_duration(p) for p in self.active]
        self.total_duration = float(sum(self.file_durations))
        self._virtual_len = max(int(self.total_duration / clip_seconds), 1)

        if pitch_cache_kind is not None:
            if n_voices is None:
                raise ValueError(f"pitch_cache_kind={pitch_cache_kind!r} requires n_voices")
            expected_caches = [
                (
                    p,
                    cache_path_for(
                        p,
                        pitch_cache_suffix,
                        root=self.root,
                        output_dir=self.pitch_cache_root,
                    ),
                )
                for p in self.active
            ]
            missing = [(audio, cache) for audio, cache in expected_caches if not cache.exists()]
            if missing:
                first_audio, first_cache = missing[0]
                preprocess_cmd = (
                    f"polyddsp-preprocess data_root={self.root} "
                    f"file_glob='{file_glob}' "
                    f"model={pitch_cache_source or 'basic-pitch'} "
                    f"n_voices={n_voices} "
                    f"sample_rate={sample_rate} hop={f0_hop}"
                )
                if pitch_cache_kind in (
                    "neutone-amt-streaming",
                    "neutone-amt-nonstreaming",
                ):
                    preprocess_cmd += " model_path=/path/to/amt.onnx"
                if self.pitch_cache_root is not None:
                    preprocess_cmd += (
                        f" output_dir={self.pitch_cache_root}"
                    )
                raise FileNotFoundError(
                    f"pitch cache missing for {len(missing)}/{len(self.active)} files "
                    f"(suffix={pitch_cache_suffix}); run `{preprocess_cmd}`. "
                    f"First missing cache: {first_cache} (for audio: {first_audio})"
                )

    def __len__(self) -> int:
        return self._virtual_len

    def _pick_file_idx(self, rng: random.Random) -> int:
        return rng.choices(range(len(self.active)), weights=self.file_durations, k=1)[0]

    def _rng_for(self, idx: int, salt: str = "") -> random.Random:
        if self.split == "train":
            return random.Random()
        return random.Random(f"{self.seed}-{idx}-{self.split}-{salt}")

    def __getitem__(self, idx: int):
        rng = self._rng_for(idx)
        file_idx = self._pick_file_idx(rng)
        audio_path = self.active[file_idx]
        wav = _load_cached(str(audio_path), self.sample_rate)
        clip, start = _random_window_with_start(wav, self.clip_samples, rng)
        if self.pitch_cache_kind is None:
            return clip
        target_frames = self.clip_samples // self.f0_hop
        f0_start = start // self.f0_hop
        cache = cache_path_for(
            audio_path,
            self.pitch_cache_suffix,
            root=self.root,
            output_dir=self.pitch_cache_root,
        )
        blob = (
            _load_selected_pitch_cache(str(cache), self.max_voices)
            if self.max_voices is not None and self.max_voices != self.n_voices
            else _load_bp_cache_cached(str(cache))
        )
        cached_source = blob.get("pitch_cache_source")
        if (
            cached_source is not None
            and self.pitch_cache_source is not None
            and cached_source != self.pitch_cache_source
        ):
            raise ValueError(
                f"pitch cache source mismatch for {cache}: expected "
                f"{self.pitch_cache_source!r}, found {cached_source!r}"
            )
        pitch = blob["pitch"][:, f0_start : f0_start + target_frames]
        velocity = blob["velocity"][:, f0_start : f0_start + target_frames]
        if pitch.shape[-1] < target_frames:
            pad = target_frames - pitch.shape[-1]
            pitch = torch.cat([pitch, pitch.new_zeros(pitch.shape[0], pad)], dim=-1)
            velocity = torch.cat([velocity, velocity.new_zeros(velocity.shape[0], pad)], dim=-1)
        return {"audio": clip, "pitch": pitch, "velocity": velocity}
