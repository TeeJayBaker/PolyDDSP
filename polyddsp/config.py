"""Configuration compatibility shared by model loading and run metadata."""
from __future__ import annotations

from omegaconf import DictConfig

from polyddsp.model.variants import get_variant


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


def refiner_options(model_cfg: DictConfig) -> tuple[bool, bool]:
    """Missing in older checkpoints; the prediction mode matters only if on."""
    correction = model_cfg.get("refiner", {})
    enabled = bool(correction.get("enabled", False))
    return enabled, enabled and bool(correction.get("predict_residual", True))


def refiner_context(model_cfg: DictConfig | dict) -> str:
    """Resolve omitted legacy fields to streaming/causal, and validate policy."""
    variant = get_variant(model_cfg.get("variant", "streaming"))
    refiner = model_cfg.get("refiner", {})
    if refiner.get("type", "unet") != "unet":
        raise ValueError("unknown refiner type; only unet is currently supported")
    context = refiner.get("context", variant.default_refiner_context)
    variant.validate_context(context)
    return context


def model_architecture(model_cfg: DictConfig | dict) -> dict:
    """Canonical model semantics for checkpoint identity and resume matching.

    Context changes preserve weight shapes. Store semantics explicitly instead
    of inferring them from tensors or the selected CLI preset at load time.
    Version 1 retains the current trailing analysis and per-frame z LayerNorm
    for both variants; it does not restore legacy temporal normalization.
    """
    context = refiner_context(model_cfg)
    enabled, residual = refiner_options(model_cfg)
    noise, harmonic_conditioning = global_noise_options(model_cfg)
    return {
        "version": 1,
        "variant": get_variant(model_cfg.get("variant", "streaming")).name,
        "global_noise": {"enabled": noise, "harmonic_conditioning": harmonic_conditioning},
        "refiner": {
            "type": "unet", "enabled": enabled, "context": context,
            "predict_residual": residual,
        },
    }


def same_architecture(saved: dict, requested: dict) -> bool:
    """Compare semantics while accepting the previous non_streaming spelling."""
    return (
        {**saved, "variant": get_variant(saved["variant"]).name}
        == {**requested, "variant": get_variant(requested["variant"]).name}
    )
