from importlib import import_module
from itertools import chain
from pkgutil import iter_modules
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from ._sensor_consistency import build_consistency_transformer

__all__ = ["build_preprocessor", "cluster_columns", "feature_columns"]


def _discover_groups() -> tuple[Any, ...]:
    modules = (
        import_module(f".{module.name}", __name__)
        for module in iter_modules(__path__)
        if module.name.startswith("_") and not module.ispkg
    )
    return tuple(
        sorted(
            (module for module in modules if hasattr(module, "build_group")),
            key=lambda module: (module.GROUP_ORDER, module.__name__),
        )
    )


def _groups(*, sensor_sample_counts: bool) -> tuple[tuple[str, Any, list[str]], ...]:
    return tuple(
        group.build_group()
        for group in _discover_groups()
        if sensor_sample_counts
        or not getattr(group, "REQUIRES_SENSOR_SAMPLE_COUNTS", False)
    )


def _configure_consistency(
    group: tuple[str, Any, list[str]], imputation_method: str
) -> tuple[str, Any, list[str]]:
    name, _, columns = group
    if name != "consistency":
        return group
    if imputation_method == "kmeans":
        return name, StandardScaler(), columns
    strategy = "median" if imputation_method == "median" else "constant"
    return name, build_consistency_transformer(strategy=strategy), columns


def build_preprocessor(
    *, sensor_sample_counts: bool = False, imputation_method: str = "zero"
) -> ColumnTransformer:
    """Return a fresh transformer for the numeric session feature table.

    The consistency branch is built for the requested imputation method: zero or
    median scale first and then impute, while kmeans leaves scaling to the
    caller's post-imputer and preserves column names.

    Baseline order: handshake_ms, step_ratio, sensor_consistency, retry_count,
    sensor_avg_var, sensor_count, permission_count, utc_hour_cos, utc_hour_sin.
    Optional sensor sample counts are appended.
    """
    groups = (
        _configure_consistency(group, imputation_method)
        for group in _groups(sensor_sample_counts=sensor_sample_counts)
    )
    preprocessor = ColumnTransformer(list(groups), verbose_feature_names_out=False)
    if imputation_method == "kmeans":
        preprocessor.set_output(transform="pandas")
    return preprocessor


def feature_columns(*, sensor_sample_counts: bool = False) -> tuple[str, ...]:
    """Return feature columns in the order produced by preprocessing groups."""
    return tuple(
        chain.from_iterable(
            columns
            for _, _, columns in _groups(sensor_sample_counts=sensor_sample_counts)
        )
    )


def cluster_columns() -> tuple[str, ...]:
    """Return the predictor columns used to cluster rows for imputation."""
    return tuple(
        column for column in feature_columns() if column != "sensor_consistency"
    )
