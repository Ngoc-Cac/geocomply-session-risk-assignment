import numpy as np
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

GROUP_ORDER = 10


def build_group() -> tuple[str, Pipeline, list[str]]:
    return (
        "handshake",
        make_pipeline(
            FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
            StandardScaler(),
        ),
        ["handshake_ms"],
    )
