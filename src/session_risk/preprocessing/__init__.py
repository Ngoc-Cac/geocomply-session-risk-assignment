from importlib import import_module
from pkgutil import iter_modules

from sklearn.compose import ColumnTransformer

__all__ = ["build_preprocessor"]


def build_preprocessor(*, sensor_sample_counts: bool = False) -> ColumnTransformer:
    """Return a fresh transformer for the numeric session feature table.

    Baseline order: handshake_ms, step_ratio, sensor_consistency, retry_count,
    sensor_avg_var, sensor_count, permission_count, utc_hour_cos, utc_hour_sin.
    Optional sensor sample counts are appended.
    """
    modules = (
        import_module(f".{module.name}", __name__)
        for module in iter_modules(__path__)
        if module.name.startswith("_") and not module.ispkg
    )
    groups = sorted(
        (module for module in modules if hasattr(module, "build_group")),
        key=lambda module: (module.GROUP_ORDER, module.__name__),
    )
    return ColumnTransformer(
        [
            group.build_group()
            for group in groups
            if sensor_sample_counts
            or not getattr(group, "REQUIRES_SENSOR_SAMPLE_COUNTS", False)
        ],
        verbose_feature_names_out=False,
    )
