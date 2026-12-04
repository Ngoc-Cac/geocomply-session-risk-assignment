import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

__all__ = ["build_preprocessor"]


def _log_step_ratio(values):
    return np.log1p(values * 1000)


def build_preprocessor() -> ColumnTransformer:
    """Return a fresh transformer for the numeric baseline feature table.

    Output order: handshake_ms, step_ratio, sensor_consistency, retry_count,
    sensor_avg_var, sensor_count, permission_count, utc_hour_cos, utc_hour_sin.
    """
    return ColumnTransformer(
        [
            (
                "handshake",
                make_pipeline(
                    FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                    StandardScaler(),
                ),
                ["handshake_ms"],
            ),
            (
                "step",
                make_pipeline(
                    FunctionTransformer(_log_step_ratio, feature_names_out="one-to-one"),
                    StandardScaler(),
                ),
                ["step_ratio"],
            ),
            (
                "consistency",
                make_pipeline(
                    StandardScaler(),
                    SimpleImputer(strategy="constant", fill_value=0),
                ),
                ["sensor_consistency"],
            ),
            (
                "standard",
                StandardScaler(),
                [
                    "retry_count",
                    "sensor_avg_var",
                    "sensor_count",
                    "permission_count",
                    "utc_hour_cos",
                    "utc_hour_sin",
                ],
            ),
        ],
        verbose_feature_names_out=False,
    )
