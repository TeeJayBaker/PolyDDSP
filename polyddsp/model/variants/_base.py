"""Variant policy; the execution pipeline remains in PolyDDSP."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelVariant:
    name: str
    default_refiner_context: str
    supports_streaming: bool

    def validate_context(self, context: str) -> None:
        if context not in ("causal", "symmetric"):
            raise ValueError(f"unknown refiner context {context!r}; expected causal or symmetric")
        if self.supports_streaming and context != "causal":
            raise ValueError("streaming variant requires causal refiner context; lookahead buffering is not supported")
