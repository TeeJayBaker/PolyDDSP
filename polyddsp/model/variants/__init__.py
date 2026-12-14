"""Explicit model variants selected once, during shared model construction."""
from ._base import ModelVariant
from .non_streaming import VARIANT as NON_STREAMING
from .streaming import VARIANT as STREAMING


def get_variant(name: str = "streaming") -> ModelVariant:
    # Accept configs/checkpoints written before the public spelling was settled.
    if name == "non_streaming":
        name = "nonstreaming"
    variants = {variant.name: variant for variant in (STREAMING, NON_STREAMING)}
    try:
        return variants[name]
    except KeyError:
        raise ValueError(f"unknown model variant {name!r}; expected streaming or nonstreaming") from None
