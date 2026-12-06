import math
from collections.abc import Mapping
from dataclasses import dataclass

from ._validation import finite_number, numeric_vector
from .features import CONSISTENCY_FEATURE


@dataclass(frozen=True)
class ClusterFill:
    inputs: tuple[str, ...]
    centroids: tuple[tuple[float, ...], ...]
    fills: tuple[float, ...]

    def fill(self, scaled: Mapping[str, float]) -> float:
        point = tuple(scaled[name] for name in self.inputs)
        nearest = min(
            range(len(self.centroids)),
            key=lambda i: math.dist(point, self.centroids[i]),
        )
        return self.fills[nearest]


def load_imputation(state: dict, features: tuple[str, ...]) -> float | ClusterFill:
    match state.get("kind"):
        case "constant":
            return finite_number(state.get("fill"), "imputation.fill")
        case "kmeans":
            inputs = state.get("inputs")
            allowed = set(features) - {CONSISTENCY_FEATURE}
            if (
                not isinstance(inputs, list)
                or not inputs
                or not all(isinstance(name, str) and name in allowed for name in inputs)
                or len(set(inputs)) != len(inputs)
            ):
                raise ValueError(
                    "imputation.inputs must name distinct predictor features"
                )
            centroids = state.get("centroids")
            if not isinstance(centroids, list) or not centroids:
                raise ValueError(
                    "imputation.centroids must contain at least one centroid"
                )
            return ClusterFill(
                tuple(inputs),
                tuple(
                    numeric_vector(row, len(inputs), "imputation.centroids")
                    for row in centroids
                ),
                numeric_vector(state.get("fills"), len(centroids), "imputation.fills"),
            )
        case _:
            raise ValueError("Unsupported v1 imputation kind")
