"""Single train step — loss decreases on toy data."""
from __future__ import annotations

from pathlib import Path

import torch
import pytest
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir

from polyddsp.losses import MultiScaleSpectral
from polyddsp.model.polyddsp import PolyDDSP
from polyddsp.train import TrainState, ZScaleScheduler, train_step


def _tiny_model(pitch_source: str = "basic_pitch") -> PolyDDSP:
    return PolyDDSP(
        sr=16_000, frame_hop=64, n_harmonics=8, z_dim=16, noise_bands=65,
        noise_window=257, reverb_len=64_000, gru_hidden=32, mlp_hidden=32,
        mlp_layers=1, n_voices=1, use_z=False, use_reverb=False,
        pitch_source=pitch_source,
    )


def test_train_step_runs_and_returns_finite_loss(four_s_sine: torch.Tensor) -> None:
    model = _tiny_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = MultiScaleSpectral()
    loss = train_step(model, four_s_sine, loss_fn, opt, grad_clip=1.0)
    assert torch.isfinite(loss)


def test_train_step_handles_dict_batch(four_s_sine: torch.Tensor) -> None:
    """A cached-pitch batch is a dict; train_step unwraps audio + pitch conditioning."""
    model = _tiny_model(pitch_source="cached_basic_pitch")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = MultiScaleSpectral()
    B, T_frames = four_s_sine.shape[0], four_s_sine.shape[-1] // 64
    batch = {
        "audio": four_s_sine,
        "pitch": torch.full((B, 1, T_frames), 440.0),
        "velocity": torch.full((B, 1, T_frames), 0.7),
    }
    loss = train_step(model, batch, loss_fn, opt, grad_clip=1.0)
    assert torch.isfinite(loss)


def test_z_scale_scheduler() -> None:
    scheduler = ZScaleScheduler(total_steps=10_000, block_pct=40, ramp_pct=10)
    assert scheduler(0) == 0.0
    assert scheduler(4_000) == 0.0
    assert scheduler(4_500) == 0.5
    assert scheduler(5_000) == 1.0


def test_checkpoint_stores_render_scales(tmp_path: Path) -> None:
    model = _tiny_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99)
    state = TrainState(step=8_500)
    path = tmp_path / "checkpoint.pt"

    state.save(path, model, opt, sched, z_scale=0.5, noise_scale=0.5)

    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["step"] == 8_500
    assert saved["streaming_version"] == PolyDDSP.STREAMING_VERSION
    assert saved["architecture"] == model.architecture
    assert saved["render_scales"] == {"z_scale": 0.5, "noise_scale": 0.5}


def test_noise_warmup_matches_z_defaults_but_overrides_are_independent() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        defaults = compose(config_name="config", overrides=["~local"])
        cfg = compose(config_name="config", overrides=[
            "~local",
            "train.z_warmup.enabled=false",
            "train.z_warmup.block_pct=25",
            "train.z_warmup.ramp_pct=15",
        ])
        separate = compose(config_name="config", overrides=[
            "~local",
            "train.z_warmup.enabled=true",
            "train.noise_warmup.enabled=false",
            "train.noise_warmup.block_pct=5",
            "train.noise_warmup.ramp_pct=20",
        ])
    assert defaults.train.z_warmup == defaults.train.noise_warmup
    assert not cfg.train.z_warmup.enabled
    assert cfg.train.noise_warmup.enabled
    assert cfg.train.noise_warmup.block_pct == 40
    assert cfg.train.noise_warmup.ramp_pct == 10
    assert separate.train.z_warmup.enabled
    assert not separate.train.noise_warmup.enabled
    assert separate.train.noise_warmup.block_pct == 5
    assert separate.train.noise_warmup.ramp_pct == 20


def test_zero_noise_scale_blocks_noise_output_and_head_gradient() -> None:
    model = PolyDDSP(
        sr=16_000, frame_hop=64, n_harmonics=8, z_dim=4, noise_bands=9,
        noise_window=0, reverb_len=32, gru_hidden=16, mlp_hidden=16,
        mlp_layers=1, n_voices=2, use_z=False, use_reverb=False,
        use_noise=True, pitch_source="cached_basic_pitch",
    )
    frames = 8
    pitch = torch.full((1, 2, frames), 220.0)
    velocity = torch.full_like(pitch, 0.5)
    loudness = torch.zeros(1, frames)

    mix, parts = model._synthesise(
        pitch, velocity, loudness, None,
        z_scale=1.0, noise_scale=0.0,
    )
    assert torch.equal(parts["audio_noise"], torch.zeros_like(parts["audio_noise"]))
    assert torch.equal(mix, parts["audio_harm"])

    mix.square().mean().backward()
    head_grad = model.decoder.head.weight.grad
    assert head_grad is not None
    noise_start = 1 + model.decoder.n_harmonics
    assert torch.count_nonzero(head_grad[:noise_start]).item() > 0
    assert torch.count_nonzero(head_grad[noise_start:]).item() == 0


@pytest.mark.parametrize("global_noise", [False, True])
def test_run_name_and_resume_match_noise_architecture(tmp_path, global_noise):
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        overrides = ["~local", "experiment=jmemes", "run.fresh=false"]
        if global_noise:
            overrides.append("model.global_noise.enabled=true")
        cfg = compose(config_name="config", overrides=overrides)
    assert cfg.model.global_noise.enabled == global_noise
    expected_suffix = "_ground-truth" + ("_global_noise" if global_noise else "")
    assert cfg.run.name.startswith("jmemes_")
    assert cfg.run.name.endswith(expected_suffix)
    assert Path(cfg.run.out_dir).name == cfg.run.name
    cfg.run.out_dir = str(tmp_path / cfg.run.name)
    assert TrainState.out_dir_for(cfg) == Path(cfg.run.out_dir)
    for name in (
        "jmemes_261120T1200_ground-truth",
        "jmemes_261120T1200_ground-truth_global_noise",
        "jmemes_261122T1200_ground-truth",
        "jmemes_261122T1200_ground-truth_global_noise",
        "jmemes_261123T1200_basic-pitch_global_noise",
        "mir-st500_261123T1200_ground-truth_global_noise",
    ):
        folder = tmp_path / name
        folder.mkdir()
        OmegaConf.save(
            OmegaConf.create({"model": {
                "global_noise": {"enabled": global_noise, "harmonic_conditioning": True},
                "refiner": {"enabled": False, "predict_residual": True},
            }}),
            folder / "config.yaml",
        )
    assert TrainState.out_dir_for(cfg) == tmp_path / ("jmemes_261122T1200" + expected_suffix)
    if global_noise:
        # More recent independent-noise runs must not be resumed into the new GRU.
        legacy = tmp_path / "jmemes_261123T1200_ground-truth_global_noise"
        legacy.mkdir()
        OmegaConf.save(OmegaConf.create({"model": {
            "global_noise": True,
            "refiner": {"enabled": False, "predict_residual": True},
        }}), legacy / "config.yaml")
        assert TrainState.out_dir_for(cfg) == tmp_path / ("jmemes_261122T1200" + expected_suffix)
        cfg.model.global_noise.harmonic_conditioning = False
        assert TrainState.out_dir_for(cfg) == legacy
    cfg.run.fresh = True
    assert TrainState.out_dir_for(cfg) == Path(cfg.run.out_dir)


@pytest.mark.parametrize("mode", ["disabled", "residual", "direct"])
def test_automatic_resume_matches_correction_mode(tmp_path, mode):
    cfg = OmegaConf.create({
        "run": {"fresh": False, "out_dir": str(tmp_path / "test_new_basic-pitch")},
        "experiment": {"name": "test", "dataset": {"pitch_cache_source": "basic-pitch"}},
        "model": {"refiner": {"enabled": mode != "disabled", "predict_residual": mode == "residual"}},
    })
    for index, candidate_mode in enumerate(("disabled", "residual", "direct")):
        folder = tmp_path / f"test_{index}_basic-pitch"
        folder.mkdir()
        saved = OmegaConf.create({"model": {}})
        if candidate_mode != "disabled":
            saved.model.refiner = {"enabled": True, "predict_residual": candidate_mode == "residual"}
        OmegaConf.save(saved, folder / "config.yaml")
    expected = ("disabled", "residual", "direct").index(mode)
    assert TrainState.out_dir_for(cfg) == tmp_path / f"test_{expected}_basic-pitch"


def test_resume_rejects_same_shape_but_different_correction_mode(tmp_path):
    cfg = OmegaConf.create({
        "run": {"fresh": True, "out_dir": str(tmp_path)},
        "model": {"refiner": {"enabled": True, "predict_residual": False}},
    })
    saved = OmegaConf.create({"model": {"refiner": {"enabled": True, "predict_residual": True}}})
    OmegaConf.save(saved, tmp_path / "config.yaml")
    torch.save({}, tmp_path / "last.pt")
    with pytest.raises(ValueError, match="refiner settings differ"):
        TrainState.resume_or_init(cfg, None, None, None)


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("context", ["causal", "symmetric"])
def test_train_step_updates_correction_and_ddsp(residual, context):
    model = PolyDDSP(
        n_harmonics=4, gru_hidden=16, mlp_hidden=16, mlp_layers=1,
        use_noise=False, use_reverb=False, pitch_source="cached_basic_pitch",
        correction_enabled=True, correction_predict_residual=residual,
        variant="nonstreaming", correction_context=context,
    )
    batch = {"audio": torch.randn(1, 2048) * 0.1,
             "pitch": torch.full((1, 1, 32), 220.0), "velocity": torch.ones(1, 1, 32)}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2):
        loss = train_step(model, batch, MultiScaleSpectral(), optimizer)
        assert torch.isfinite(loss)
    assert model.refiner.stem.conv.weight.grad.abs().sum() > 0
    assert model.decoder.head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("variant,context", [
    ("streaming", "causal"), ("nonstreaming", "causal"), ("nonstreaming", "symmetric"),
])
def test_automatic_resume_matches_variant_and_refiner_context(tmp_path, variant, context):
    cfg = OmegaConf.create({
        "run": {"fresh": False, "out_dir": str(tmp_path / "test_new_basic-pitch")},
        "experiment": {"name": "test", "dataset": {"pitch_cache_source": "basic-pitch"}},
        "model": {"variant": variant, "refiner": {"enabled": True, "context": context}},
    })
    for index, (name, candidate_context) in enumerate([
        ("streaming", "causal"), ("nonstreaming", "causal"), ("nonstreaming", "symmetric"),
    ]):
        folder = tmp_path / f"test_{index}_basic-pitch"
        folder.mkdir()
        saved = OmegaConf.create({"model": {
            "variant": name, "refiner": {"enabled": True, "context": candidate_context},
        }})
        OmegaConf.save(saved, folder / "config.yaml")
        if (name, candidate_context) == (variant, context):
            expected = folder
    assert TrainState.out_dir_for(cfg) == expected


def test_resume_rejects_context_change_and_checkpoint_config_disagreement(tmp_path):
    from polyddsp.config import model_architecture

    cfg = OmegaConf.create({
        "run": {"fresh": True, "out_dir": str(tmp_path)},
        "model": {"variant": "nonstreaming", "refiner": {"enabled": True, "context": "causal"}},
    })
    checkpoint_architecture = model_architecture(cfg.model)
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    torch.save({"architecture": checkpoint_architecture}, tmp_path / "last.pt")
    cfg.model.refiner.context = "symmetric"
    with pytest.raises(ValueError, match="refiner settings differ"):
        TrainState.resume_or_init(cfg, None, None, None)
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    with pytest.raises(ValueError, match="architecture differs"):
        TrainState.resume_or_init(cfg, None, None, None)


def test_non_streaming_checkpoints_do_not_claim_streaming_support(tmp_path):
    model = PolyDDSP(
        n_harmonics=4, gru_hidden=8, mlp_hidden=8, mlp_layers=1,
        use_noise=False, use_reverb=False, pitch_source="cached_basic_pitch",
        variant="nonstreaming", correction_enabled=True,
    )
    optimizer = torch.optim.Adam(model.parameters())
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
    path = tmp_path / "checkpoint.pt"
    TrainState().save(path, model, optimizer, scheduler, z_scale=1.0, noise_scale=1.0)
    saved = torch.load(path, weights_only=True)
    assert saved["streaming_version"] is None
    assert saved["architecture"]["variant"] == "nonstreaming"
    assert saved["architecture"]["refiner"]["context"] == "symmetric"
