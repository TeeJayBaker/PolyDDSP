"""Nested model settings retain compatibility with saved flat configs."""
import pytest
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from polyddsp.config import model_architecture, refiner_context, refiner_options, global_noise_options


@pytest.mark.parametrize("settings,expected", [
    ({}, (False, False)),
    ({"global_noise": False}, (False, False)),
    ({"global_noise": True}, (True, False)),
    ({"global_noise": True, "global_noise_harmonic_conditioning": True}, (True, True)),
    ({"global_noise": {"enabled": False, "harmonic_conditioning": True}}, (False, False)),
    ({"global_noise": {"enabled": True, "harmonic_conditioning": False}}, (True, False)),
    ({"global_noise": {"enabled": True, "harmonic_conditioning": True}}, (True, True)),
])
def test_global_noise_configuration_compatibility(settings, expected):
    assert global_noise_options(OmegaConf.create(settings)) == expected


@pytest.mark.parametrize("settings,expected", [
    ({}, (False, False)),
    ({"refiner": {"enabled": False, "predict_residual": True}}, (False, False)),
    ({"refiner": {"enabled": True, "predict_residual": True}}, (True, True)),
    ({"refiner": {"enabled": True, "predict_residual": False}}, (True, False)),
])
def test_correction_configuration_compatibility(settings, expected):
    assert refiner_options(OmegaConf.create(settings)) == expected


@pytest.mark.parametrize("variant,context", [("streaming", "causal"), ("nonstreaming", "symmetric")])
def test_variant_presets_and_context_overrides(variant, context):
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="config", overrides=["~local", f"variant={variant}"])
        override = compose(config_name="config", overrides=[
            "~local", f"variant={variant}", "model.refiner.context=causal",
        ])
    assert cfg.model.variant == variant
    assert refiner_context(cfg.model) == context
    assert f"_{variant}_{context}_" in cfg.run.name
    assert "non_streaming" not in cfg.run.name
    assert refiner_context(override.model) == "causal"
    # Saved run config can be loaded without re-composing any CLI presets.
    restored = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    assert model_architecture(restored) == model_architecture(cfg.model)


@pytest.mark.parametrize("settings", [
    {"variant": "unknown"},
    {"refiner": {"context": "unknown"}},
    {"refiner": {"type": "diffusion"}},
    {"variant": "streaming", "refiner": {"enabled": True, "context": "symmetric"}},
    {"variant": "streaming", "refiner": {"enabled": False, "context": "symmetric"}},
])
def test_invalid_variant_or_refiner_configuration_is_rejected(settings):
    with pytest.raises(ValueError):
        model_architecture(OmegaConf.create(settings))


def test_legacy_model_configuration_keeps_streaming_semantics():
    old = {"refiner": {"enabled": True, "predict_residual": True}}
    explicit = {**old, "variant": "streaming"}
    explicit["refiner"] = {**old["refiner"], "type": "unet", "context": "causal"}
    assert model_architecture(old) == model_architecture(explicit)


def test_previous_non_streaming_preset_uses_canonical_experiment_title():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="config", overrides=["~local", "variant=non_streaming"])
    assert cfg.model.variant == "nonstreaming"
    assert "_nonstreaming_symmetric_" in cfg.run.name
    assert "non_streaming" not in cfg.run.name
