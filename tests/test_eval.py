"""eval: aggregate metrics + per-example parquet writer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf

from polyddsp.eval import save_per_example_parquet


def test_save_per_example_parquet_roundtrip(tmp_path: Path) -> None:
    per_ex = {
        "loudness_l1": np.array([0.1, 0.2, 0.3]),
        "mss": np.array([1.0, 1.5, 2.0]),
    }
    out = tmp_path / "per_example.parquet"
    save_per_example_parquet(per_ex, out)
    table = pq.read_table(out)
    assert table.column_names == ["loudness_l1", "mss"]
    np.testing.assert_array_equal(table.column("loudness_l1").to_numpy(), per_ex["loudness_l1"])
    np.testing.assert_array_equal(table.column("mss").to_numpy(), per_ex["mss"])


def test_eval_restores_selected_and_cached_voice_counts(tmp_path, monkeypatch) -> None:
    from polyddsp import eval as evaluation

    cfg = OmegaConf.create({
        "ckpt": str(tmp_path / "last.pt"),
        "run": {"seed": 0},
        "model": {"sr": 16000, "frame_hop": 64, "clip_seconds": 4},
        "train": {"batch_size": 1},
        "experiment": {
            "model": {"pitch_source": "cached_basic_pitch", "n_voices": 16},
            "dataset": {"root": str(tmp_path), "file_glob": "*.wav",
                        "pitch_cache_source": "ground-truth", "pitch_cache_voices": 16},
            "metrics": {"primary": []},
        },
    })
    saved = OmegaConf.create(OmegaConf.to_yaml(cfg))
    saved.experiment.model.n_voices = 10
    saved.experiment.dataset.pitch_cache_voices = 64
    (tmp_path / "config.yaml").touch()
    model = type("Model", (), {"n_voices": 10})()
    monkeypatch.setattr("polyddsp.infer.load_run", lambda *args: (model, saved))
    captured = {}

    def dataset(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(evaluation, "RawAudioDataset", dataset)
    monkeypatch.setattr(evaluation, "DataLoader", lambda *args, **kwargs: [])
    monkeypatch.setattr(evaluation, "_generate", lambda *args: (torch.zeros(1, 256), torch.zeros(1, 256)))
    monkeypatch.setattr(evaluation, "save_per_example_parquet", lambda *args: None)
    evaluation.main.__wrapped__(cfg)
    assert captured["n_voices"] == 64
    assert captured["pitch_cache_suffix"] == "ground_truth_v64_sr16000_hop64"
    assert captured["max_voices"] == 10
