"""Dataset returns {audio, pitch, velocity} when bp cache present."""
from __future__ import annotations

from pathlib import Path

import pytest
import soundfile as sf
import torch

from polyddsp.data import RawAudioDataset, select_strongest_voices
from polyddsp.preprocess import bp_cache_suffix, cache_path_for


def _write_silence(path: Path, sr: int = 16000, duration_s: int = 6) -> None:
    sf.write(str(path), torch.zeros(sr * duration_s).numpy(), sr)


def test_dataset_returns_pitch_velocity_when_bp_cache_present(tmp_path: Path) -> None:
    sr, hop, n_voices = 16000, 64, 6
    audio = tmp_path / "fake.wav"
    _write_silence(audio, sr=sr, duration_s=6)

    suffix = bp_cache_suffix(n_voices, sr, hop)
    n_target_frames_full = (sr * 6) // hop
    cache = cache_path_for(audio, suffix)
    torch.save({
        "pitch": torch.full((n_voices, n_target_frames_full), 220.0),
        "velocity": torch.full((n_voices, n_target_frames_full), 0.7),
    }, cache)

    ds = RawAudioDataset(
        root=str(tmp_path), split="val", sample_rate=sr, clip_seconds=4.0,
        seed=0, file_glob="*.wav",
        pitch_cache_kind="basic-pitch", pitch_cache_suffix=suffix,
        f0_hop=hop, n_voices=n_voices,
    )
    item = ds[0]
    assert set(item) == {"audio", "pitch", "velocity"}
    assert item["audio"].shape == (4 * sr,)
    assert item["pitch"].shape == (n_voices, 4 * sr // hop)
    assert item["velocity"].shape == (n_voices, 4 * sr // hop)


def test_dataset_pads_when_file_shorter_than_window(tmp_path: Path) -> None:
    sr, hop, n_voices = 16000, 64, 6
    audio = tmp_path / "short.wav"
    _write_silence(audio, sr=sr, duration_s=2)  # shorter than 4 s clip

    suffix = bp_cache_suffix(n_voices, sr, hop)
    n_target_frames_full = (sr * 2) // hop
    torch.save({
        "pitch": torch.full((n_voices, n_target_frames_full), 220.0),
        "velocity": torch.full((n_voices, n_target_frames_full), 0.7),
    }, cache_path_for(audio, suffix))

    ds = RawAudioDataset(
        root=str(tmp_path), split="val", sample_rate=sr, clip_seconds=4.0,
        seed=0, file_glob="*.wav",
        pitch_cache_kind="basic-pitch", pitch_cache_suffix=suffix,
        f0_hop=hop, n_voices=n_voices,
    )
    item = ds[0]
    assert item["pitch"].shape == (n_voices, 4 * sr // hop)


def test_dataset_raises_clearly_when_bp_cache_missing(tmp_path: Path) -> None:
    sr, hop, n_voices = 16000, 64, 6
    _write_silence(tmp_path / "fake.wav", sr=sr)
    with pytest.raises(FileNotFoundError, match="pitch cache missing"):
        RawAudioDataset(
            root=str(tmp_path), split="val", sample_rate=sr, clip_seconds=4.0,
            seed=0, file_glob="*.wav",
            pitch_cache_kind="basic-pitch",
            pitch_cache_suffix=bp_cache_suffix(n_voices, sr, hop),
            f0_hop=hop, n_voices=n_voices,
        )


def test_dataset_reads_pitch_cache_from_separate_root(tmp_path: Path) -> None:
    sr, hop, n_voices = 16000, 64, 6
    root = tmp_path / "audio"
    audio = root / "player_00" / "fake.wav"
    audio.parent.mkdir(parents=True)
    _write_silence(audio, sr=sr, duration_s=6)

    suffix = bp_cache_suffix(n_voices, sr, hop)
    cache_root = tmp_path / "pitch-cache"
    cache = cache_path_for(audio, suffix, root=root, output_dir=cache_root)
    cache.parent.mkdir(parents=True)
    n_frames = (sr * 6) // hop
    torch.save({
        "pitch": torch.full((n_voices, n_frames), 220.0),
        "velocity": torch.full((n_voices, n_frames), 0.7),
    }, cache)

    ds = RawAudioDataset(
        root=str(root), split="val", sample_rate=sr, clip_seconds=4.0,
        seed=0, file_glob="**/*.wav",
        pitch_cache_kind="basic-pitch", pitch_cache_suffix=suffix,
        pitch_cache_root=str(cache_root), f0_hop=hop, n_voices=n_voices,
    )

    item = ds[0]
    assert item["pitch"].shape == (n_voices, 4 * sr // hop)


def test_strongest_selection_preserves_retained_slots_and_ignores_inactive_voices() -> None:
    pitch = torch.tensor([
        [220., 220., 220., 220., 0., 220., 0.],
        [330., 330., 330., 330., 330., 330., 0.],
        [440., 440., 440., 440., 0., 0., 0.],
        [0., 0., 0., 550., 550., 550., 0.],
    ])
    velocity = torch.tensor([
        [.9, .1, .9, .9, 1., .9, 1.],
        [.8, .8, .8, .8, .8, .8, 1.],
        [.2, .95, .1, .1, .99, .99, 1.],
        [1., 1., 1., .95, .95, .95, 1.],
    ])
    original_pitch, original_velocity = pitch.clone(), velocity.clone()
    selected_pitch, selected_velocity = select_strongest_voices(pitch, velocity, 2)
    torch.testing.assert_close(selected_pitch, torch.tensor([
        [220., 440., 220., 220., 330., 220., 0.],
        [330., 330., 330., 550., 550., 550., 0.],
    ]))
    torch.testing.assert_close(selected_velocity, torch.tensor([
        [.9, .95, .9, .9, .8, .9, 0.],
        [.8, .8, .8, .95, .95, .95, 0.],
    ]))
    torch.testing.assert_close(pitch, original_pitch)
    torch.testing.assert_close(velocity, original_velocity)


def test_strongest_selection_breaks_ties_by_source_slot_and_handles_empty_audio() -> None:
    pitch = torch.tensor([[220., 220.], [330., 330.], [440., 440.]])
    velocity = torch.full_like(pitch, .5)
    selected, _ = select_strongest_voices(pitch, velocity, 2)
    torch.testing.assert_close(selected, pitch[:2])
    empty_pitch, empty_velocity = select_strongest_voices(pitch[:, :0], velocity[:, :0], 2)
    assert empty_pitch.shape == empty_velocity.shape == (2, 0)


@pytest.mark.parametrize("selected", [0, -1, 5, 1.5, True])
def test_dataset_rejects_invalid_voice_selection_before_loading_audio(tmp_path, selected):
    with pytest.raises(ValueError, match="cached voice count"):
        RawAudioDataset(str(tmp_path), "val", n_voices=4, max_voices=selected)


def test_dataset_selects_from_existing_cache_before_cropping_and_pads(tmp_path, monkeypatch):
    from polyddsp import data

    sr, hop = 16000, 64
    audio = tmp_path / "short.wav"
    _write_silence(audio, sr=sr, duration_s=1)
    frames = sr // hop
    pitch = torch.tensor([220., 330., 440., 550.])[:, None].expand(4, frames).clone()
    velocity = torch.tensor([.2, .9, .8, .1])[:, None].expand_as(pitch).clone()
    # The strongest note ends halfway through; the surviving note must stay in
    # its existing selected slot even when a crop starts after that transition.
    pitch[1, frames // 2:] = 0
    velocity[1, frames // 2:] = 0
    suffix = bp_cache_suffix(4, sr, hop)
    cache = cache_path_for(audio, suffix)
    torch.save({"pitch": pitch, "velocity": velocity}, cache)

    ds = RawAudioDataset(
        str(tmp_path), "val", sample_rate=sr, clip_seconds=2, file_glob="*.wav",
        pitch_cache_kind="basic-pitch", pitch_cache_suffix=suffix,
        f0_hop=hop, n_voices=4, max_voices=2,
    )
    item = ds[0]
    assert item["pitch"].shape == (2, 2 * frames)
    torch.testing.assert_close(item["pitch"][:, :frames // 2],
                               torch.tensor([330., 440.])[:, None].expand(2, frames // 2))
    torch.testing.assert_close(item["pitch"][:, frames // 2:frames],
                               torch.tensor([220., 440.])[:, None].expand(2, frames - frames // 2))
    assert item["pitch"][:, frames:].count_nonzero() == 0
    assert item["velocity"][:, frames:].count_nonzero() == 0
    torch.testing.assert_close(torch.load(cache, weights_only=True)["pitch"], pitch)

    ds.clip_samples = sr // 4
    monkeypatch.setattr(data, "_random_window_with_start", lambda wav, n, rng: (wav[sr // 2:sr // 2 + n], sr // 2))
    cropped = ds[0]
    torch.testing.assert_close(cropped["pitch"], item["pitch"][:, frames // 2:frames // 2 + frames // 4])
