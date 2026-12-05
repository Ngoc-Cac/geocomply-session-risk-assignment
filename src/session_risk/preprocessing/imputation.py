from dataclasses import dataclass

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from ._sensor_consistency import build_consistency_transformer


@dataclass(frozen=True)
class ImputationConfig:
    method: str = "zero"
    candidate_clusters: tuple[int, ...] = (4, 8, 16)
    selection_folds: int = 3

    def __post_init__(self) -> None:
        if self.method not in ("zero", "median", "kmeans"):
            raise ValueError("imputation.method must be zero, median, or kmeans")
        if not self.candidate_clusters or any(
            not isinstance(k, int) or k < 1 for k in self.candidate_clusters
        ):
            raise ValueError(
                "imputation.candidate_clusters must contain positive integers"
            )
        if len(set(self.candidate_clusters)) != len(self.candidate_clusters):
            raise ValueError(
                "imputation.candidate_clusters must not contain duplicates"
            )
        if not isinstance(self.selection_folds, int) or self.selection_folds < 2:
            raise ValueError(
                "imputation.selection_folds must be an integer of at least 2"
            )


def build_imputer(
    preprocessing: ColumnTransformer,
    *,
    method: str,
    cluster_columns: tuple[str, ...],
    n_clusters: int,
    seed: int,
) -> KMeansImputer | None:
    """Configure consistency handling and return any post-scaling imputer."""
    if method == "median":
        preprocessing.set_params(
            consistency=build_consistency_transformer(strategy="median")
        )
    elif method == "kmeans":
        if not cluster_columns:
            raise ValueError("K-means imputation requires clustering columns")
        preprocessing.set_params(consistency=StandardScaler()).set_output(
            transform="pandas"
        )
        return KMeansImputer(cluster_columns, n_clusters, seed)
    return None


class KMeansImputer(TransformerMixin, BaseEstimator):
    """Fill blank sensor consistency values with the assigned cluster's mean."""

    def __init__(
        self,
        columns: tuple[str, ...],
        n_clusters: int,
        random_state: int,
    ):
        self.columns = columns
        self.n_clusters = n_clusters
        self.random_state = random_state

    # y is needed in the signature becasue sklearn passes it from the pipeline
    def fit(self, X: pd.DataFrame, y=None):
        # Labels are accepted for sklearn compatibility; only feature values determine the clusters.
        values = X["sensor_consistency"]
        if not values.notna().any():
            raise ValueError(
                "Cluster mean imputation requires an observed sensor_consistency value"
            )
        self.clusterer_ = KMeans(self.n_clusters, random_state=self.random_state).fit(
            X[list(self.columns)]
        )

        self.means_ = (
            values.groupby(self.clusterer_.labels_)
            .mean()
            .reindex(range(self.n_clusters))
            .fillna(values.mean())
            .to_numpy()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        rows = X.copy()
        missing = rows["sensor_consistency"].isna()
        if missing.any():
            clusters = self.clusterer_.predict(rows.loc[missing, list(self.columns)])
            rows.loc[missing, "sensor_consistency"] = self.means_[clusters]
        return rows
