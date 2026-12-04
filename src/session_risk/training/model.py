import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from session_risk.features import extract_features
from session_risk.preprocessing import build_preprocessor


def model_inputs(sessions: pd.DataFrame) -> pd.DataFrame:
    return sessions.drop(columns=["session_id", "account_id", "label"])


def build_pipeline(
    *,
    C: float,
    solver: str,
    max_iter: int,
    sensor_sample_counts: bool = False,
) -> Pipeline:
    """Build an unfitted logistic regression pipeline for raw session rows."""
    feat_extractor = FunctionTransformer(
        extract_features,
        kw_args={"use_sensor_type_counts": sensor_sample_counts}
    )
    return Pipeline([
        ("features", feat_extractor),
        (
            "preprocessing",
            build_preprocessor(sensor_sample_counts=sensor_sample_counts),
        ),
        ("classifier", LogisticRegression(C=C, solver=solver, max_iter=max_iter)),
    ])
