"""SwiftF0 frame timing, voicing and compatibility with training caches."""
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import numpy as np
import pytest
import soundfile as sf
import torch

from polyddsp.data import RawAudioDataset
from polyddsp.model.pitch import PitchEncoder
from polyddsp.preprocess import preprocess_options_from_cfg, resolve_pitch_cache, run_preprocess
from polyddsp.preprocess import swift_f0


class WaveformProbe:
    """A native-grid detector whose output identifies its input sample exactly."""
    def __init__(self):
        self.calls = 0

    def detect(self, audio, sample_rate, *, fmin, fmax):
        assert sample_rate == 16000
        self.calls += 1
        count = len(audio) // 256
        values = 400 + audio[np.arange(count) * 256]
        return SimpleNamespace(pitch_hz=values, confidence=np.ones(count))


@pytest.mark.parametrize("samples", [0, 1, 63, 64, 65, 255, 256, 257, 1001])
@pytest.mark.parametrize("hop", [64, 128, 256])
def test_offset_runs_preserve_sample_alignment_through_final_partial_hop(samples, hop):
    signal = torch.arange(samples, dtype=torch.float32) / 10000
    model = WaveformProbe()
    pitch, velocity = swift_f0.to_voices(signal, target_hop=hop, model=model)
    count = samples // hop
    expected = 400 + signal[torch.arange(count) * hop]
    torch.testing.assert_close(pitch, expected[None, :], rtol=0, atol=0)
    torch.testing.assert_close(velocity, torch.ones(1, count), rtol=0, atol=0)
    assert pitch.dtype == velocity.dtype == torch.float32
    assert model.calls == min(256 // hop, count)


def test_unvoiced_and_invalid_estimates_are_zero_without_rounding_voiced_hz():
    model = SimpleNamespace(detect=lambda *args, **kwargs: SimpleNamespace(
        pitch_hz=np.array([443.125, 220.375, 330.25, np.nan, np.inf, -10, 0, 440]),
        confidence=np.array([0.9, 0.5, 0.49, 1, 1, 1, 1, np.nan]),
    ))
    pitch, velocity = swift_f0.to_voices(torch.zeros(8 * 256), target_hop=256, model=model)
    torch.testing.assert_close(pitch, torch.tensor([[443.125, 220.375, 0, 0, 0, 0, 0, 0]]))
    torch.testing.assert_close(velocity, torch.tensor([[1., 1., 0, 0, 0, 0, 0, 0]]))


@pytest.mark.parametrize("voices,sr,hop", [(6, 16000, 64), (1, 22050, 64), (1, 16000, 65), (1, 16000, 0)])
def test_incompatible_training_grids_are_rejected(voices, sr, hop):
    with pytest.raises(ValueError):
        swift_f0.cache_suffix(voices, sr, hop)


@pytest.mark.parametrize("variant", ["streaming", "nonstreaming"])
def test_configuration_selects_swift_cpu_cache_for_preprocessing_and_training(monkeypatch, variant):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(configs)):
        cfg = compose(config_name="config", overrides=[
            "experiment=mir-st500", "run.pitch_cache_source=swift-f0", f"variant={variant}",
        ])
        pre = compose(config_name="preprocess", overrides=["experiment=mir-st500", "run.pitch_cache_source=swift-f0"])
    assert resolve_pitch_cache(cfg, "swift-f0") == ("swift-f0", "swift_f0_v1_sr16000_hop64", 1)
    assert cfg.model.variant == variant
    options = preprocess_options_from_cfg(pre)
    assert options.backend == options.pitch_cache_source == "swift-f0"
    assert options.device == "cpu"
    assert options.output_dir == Path(cfg.experiment.dataset.pitch_cache_root)
    pre.device = "cuda"
    with pytest.raises(ValueError, match="CPU"):
        preprocess_options_from_cfg(pre)


def test_runner_writes_only_cache_and_dataset_reads_hz_without_quantization(tmp_path, monkeypatch):
    root = tmp_path / "audio"
    audio = root / "nested" / "take.wav"
    audio.parent.mkdir(parents=True)
    sf.write(audio, np.linspace(0.01, 0.2, 16037, dtype=np.float32), 16000, subtype="FLOAT")
    cache_root = tmp_path / "cache"
    model = WaveformProbe()
    monkeypatch.setattr(swift_f0, "load_model", lambda **kwargs: model)
    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(configs)):
        cfg = compose(config_name="preprocess", overrides=[
            "experiment=mir-st500", "model=swift-f0", f"data_root={root}",
            "file_glob=**/*.wav", f"output_dir={cache_root}",
        ])
    options = preprocess_options_from_cfg(cfg)
    assert run_preprocess(options) == 1
    assert model.calls == 4
    cache = cache_root / "nested" / "take.wav.swift_f0_v1_sr16000_hop64.f0.pt"
    assert [p for p in cache_root.rglob("*") if p.is_file()] == [cache]
    blob = torch.load(cache, weights_only=True)
    assert set(blob) == {"pitch", "velocity", "pitch_cache_source"}
    assert blob["pitch_cache_source"] == "swift-f0"
    assert blob["pitch"].shape == blob["velocity"].shape == (1, 16037 // 64)
    previous = cache.stat().st_mtime_ns
    assert run_preprocess(options) == 0
    assert model.calls == 4
    assert cache.stat().st_mtime_ns == previous
    ds = RawAudioDataset(
        str(root), "val", sample_rate=16000, clip_seconds=4,
        pitch_cache_kind="swift-f0", pitch_cache_source="swift-f0",
        pitch_cache_suffix="swift_f0_v1_sr16000_hop64", pitch_cache_root=str(cache_root),
        n_voices=1, f0_hop=64,
    )
    item = ds[0]
    assert item["pitch"].shape == (1, 1000)
    torch.testing.assert_close(item["pitch"][:, :blob["pitch"].shape[1]], blob["pitch"], rtol=0, atol=0)
    encoder = PitchEncoder(n_voices=1, source="cached_basic_pitch")
    result = encoder(
        item["audio"][None, :], pitch_hint=item["pitch"][None, :, :],
        velocity_hint=item["velocity"][None, :, :],
    )
    torch.testing.assert_close(result["pitch"][0], item["pitch"], rtol=0, atol=0)


def test_real_swift_model_detects_fractional_pitch_and_silence(tmp_path):
    pytest.importorskip("swift_f0")
    model = swift_f0.load_model()
    t = np.arange(44100 * 2 + 37) / 44100
    tone = (0.25 * np.sin(2 * np.pi * 443.25 * t)).astype(np.float32)
    audio = tmp_path / "stereo.wav"
    sf.write(audio, np.column_stack([tone, tone]), 44100)
    cache, written = swift_f0.precompute_one(audio, 16000, 64, 1, model=model)
    assert written
    blob = torch.load(cache, weights_only=True)
    middle = blob["pitch"][0, 125:375]
    assert torch.all(middle > 0)
    assert abs(float(middle.median()) - 443.25) < 3
    assert blob["pitch"].shape[1] == swift_f0.load_resample(audio, 16000).numel() // 64
    pitch, velocity = swift_f0.to_voices(torch.zeros(16037), model=model)
    assert pitch.shape == (1, 250)
    assert not pitch.any() and not velocity.any()
