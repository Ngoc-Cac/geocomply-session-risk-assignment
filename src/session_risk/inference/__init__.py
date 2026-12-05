"""Load data-only model artifacts for scoring raw session rows."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from ._v1 import load_v1

__all__ = ["Predictor", "load_predictor"]


class Predictor(Protocol):
    def predict(self, row: Mapping[str, object]) -> float:
        """Return the suspicious-class logit for one raw session."""
        ...


def load_predictor(path: str | Path) -> Predictor:
    """Validate a serving artifact and select its scoring adapter."""
    with Path(path).open(encoding="utf-8") as artifact:
        state = json.load(artifact)
    if not isinstance(state, dict):
        raise TypeError("Model artifact must be a JSON object")
    version = state.get("format_version")
    if type(version) is int and version == 1:
        return load_v1(state)
    raise ValueError(f"Unsupported model format version: {version!r}")
