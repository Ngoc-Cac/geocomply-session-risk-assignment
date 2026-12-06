import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from session_risk.features import extract_features
from session_risk.preprocessing import build_preprocessor
from session_risk.preprocessing.imputation import build_post_imputer


def model_inputs(sessions: pd.DataFrame) -> pd.DataFrame:
    return sessions.drop(columns=["session_id", "account_id", "label"])


def build_pipeline(
    *,
    C: float,
    solver: str,
    max_iter: int,
    sensor_sample_counts: bool = False,
    imputation_method: str = "zero",
    cluster_columns: tuple[str, ...] = (),
    n_clusters: int = 4,
    seed: int = 42,
) -> Pipeline:
    """Build an unfitted logistic regression pipeline for raw session rows."""
    feat_extractor = FunctionTransformer(
        extract_features, kw_args={"use_sensor_type_counts": sensor_sample_counts}
    )
    preprocessing = build_preprocessor(
        sensor_sample_counts=sensor_sample_counts,
        imputation_method=imputation_method,
    )
    imputer = build_post_imputer(
        method=imputation_method,
        cluster_columns=cluster_columns,
        n_clusters=n_clusters,
        seed=seed,
    )

    steps: list[tuple[str, BaseEstimator]] = [
        ("features", feat_extractor),
        ("preprocessing", preprocessing),
    ]
    if imputer is not None:
        steps.append(("imputer", imputer))
    steps.append(
        ("classifier", LogisticRegression(C=C, solver=solver, max_iter=max_iter))
    )
    return Pipeline(steps)
