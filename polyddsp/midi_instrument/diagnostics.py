"""Opt-in signal measurements and worker-side diagnostic output."""
from __future__ import annotations

import json
import sys

import numpy as np


def debug_log(event: str, **details) -> None:
    print(f"[debug] {event} {json.dumps(details, default=str)}", file=sys.stderr, flush=True)


def signal_levels(audio: np.ndarray) -> dict:
    values = np.asarray(audio, dtype=np.float64).reshape(-1)
    finite = np.isfinite(values)
    invalid = int(values.size - np.count_nonzero(finite))
    values = values[finite]
    return {
        "peak": float(np.max(np.abs(values))) if values.size else 0.0,
        "rms": float(np.sqrt(np.mean(values * values))) if values.size else 0.0,
        "nonfinite": invalid,
    }
