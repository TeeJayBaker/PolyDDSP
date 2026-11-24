"""Configuration compatibility shared by model loading and run metadata."""
from __future__ import annotations

from omegaconf import DictConfig


def global_noise_options(model_cfg: DictConfig) -> tuple[bool, bool]:
    """Read the nested settings or the older flat checkpoint configuration.

    Older global-noise checkpoints without a conditioning field used the
    independent decoder. Return effective conditioning (false when disabled).
    """
    noise = model_cfg.get("global_noise", False)
    if isinstance(noise, (DictConfig, dict)):
        enabled = bool(noise.get("enabled", False))
        conditioning = bool(noise.get("harmonic_conditioning", True))
    else:
        enabled = bool(noise)
        conditioning = bool(model_cfg.get("global_noise_harmonic_conditioning", False))
    return enabled, enabled and conditioning
