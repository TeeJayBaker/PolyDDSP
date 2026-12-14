"""Non-streaming policy: file rendering permits past and future context.

Audio analysis, parameter decoding, and DSP remain shared with streaming.
Causal refinement can be selected explicitly for controlled comparisons.
"""
from ._base import ModelVariant

VARIANT = ModelVariant("nonstreaming", default_refiner_context="symmetric", supports_streaming=False)
