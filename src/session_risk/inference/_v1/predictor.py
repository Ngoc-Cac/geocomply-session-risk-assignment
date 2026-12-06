import math
from collections.abc import Mapping
from dataclasses import dataclass

from .features import CONSISTENCY_FEATURE, extract_features
from .imputation import ClusterFill


@dataclass(frozen=True)
class PredictorV1:
    feature_order: tuple[str, ...]
    sensor_sample_counts: bool
    scalers: tuple[tuple[float, float], ...]
    imputation: float | ClusterFill
    coefficients: tuple[float, ...]
    intercept: float

    def predict(self, row: Mapping[str, object]) -> float:
        raw = extract_features(row, self.sensor_sample_counts)
        scaled = {
            name: (raw[name] - center) / scale
            for name, (center, scale) in zip(
                self.feature_order, self.scalers, strict=True
            )
        }
        if math.isnan(scaled[CONSISTENCY_FEATURE]):
            fill = self.imputation
            scaled[CONSISTENCY_FEATURE] = (
                fill.fill(scaled) if isinstance(fill, ClusterFill) else fill
            )
        logit = (
            sum(
                scaled[name] * slope
                for name, slope in zip(
                    self.feature_order, self.coefficients, strict=True
                )
            )
            + self.intercept
        )
        if not math.isfinite(logit):
            raise ValueError("Session features produced a non-finite logit")
        return logit
