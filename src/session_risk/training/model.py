import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from session_risk.features import extract_features
from session_risk.preprocessing import build_preprocessor


def model_inputs(sessions: pd.DataFrame) -> pd.DataFrame:
    return sessions.drop(columns=["session_id", "account_id", "label"])


def build_pipeline(*, C: float, solver: str, max_iter: int) -> Pipeline:
    """Build an unfitted logistic regression pipeline for raw session rows."""
    return Pipeline([
        ("features", FunctionTransformer(extract_features)),
        ("preprocessing", build_preprocessor()),
        ("classifier", LogisticRegression(C=C, solver=solver, max_iter=max_iter)),
    ])
