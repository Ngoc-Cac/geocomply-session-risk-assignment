import math
from collections.abc import Mapping
from dataclasses import dataclass

from .models import ScoreResult


@dataclass(frozen=True)
class Scorer:
    predictor: object
    model_version: str
    threshold: float = 0.5

    def score(self, row: Mapping[str, object]) -> ScoreResult:
        try:
            logit = self.predictor.predict(row)
        except (TypeError, ValueError, KeyError) as error:
            return ScoreResult(
                risk_probability=None,
                verdict="invalid",
                model_version=self.model_version,
                error=f"{type(error).__name__}: {error}",
            )
        probability = 1 / (1 + math.exp(-logit))
        # verdict should be an enum when this is referenced somewhere in the API
        return ScoreResult(
            risk_probability=probability,
            verdict="suspicious" if probability >= self.threshold else "clear",
            model_version=self.model_version,
        )
