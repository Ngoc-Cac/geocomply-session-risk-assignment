import numpy as np
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

GROUP_ORDER = 20


def _log_step_ratio(values):
    # A module-level function lets joblib serialize this transform.
    return np.log1p(values * 1000)


def build_group() -> tuple[str, Pipeline, list[str]]:
    return (
        "step",
        make_pipeline(
            FunctionTransformer(_log_step_ratio, feature_names_out="one-to-one"),
            StandardScaler(),
        ),
        ["step_ratio"],
    )
