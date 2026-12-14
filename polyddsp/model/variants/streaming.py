"""Streaming policy: incremental synthesis and causal waveform refinement."""
from ._base import ModelVariant

VARIANT = ModelVariant("streaming", default_refiner_context="causal", supports_streaming=True)
