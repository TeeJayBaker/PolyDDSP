"""Nested model settings retain compatibility with saved flat configs."""
import pytest
from omegaconf import OmegaConf

from polyddsp.config import refiner_options, global_noise_options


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
