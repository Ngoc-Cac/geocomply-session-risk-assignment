import pandas as pd

from .permissions import count_permissions
from .sensors import SENSOR_SAMPLE_COUNT_COLUMNS, extract_sensor_features
from .timestamps import extract_utc_hour_features


def extract_features(
    rows: pd.DataFrame,
    *,
    use_sensor_type_counts: bool = False,
) -> pd.DataFrame:
    """Return numeric baseline features and, optionally, per-type sample counts."""
    sensors = extract_sensor_features(
        rows["sensor_payload"], per_type_counts=use_sensor_type_counts
    )
    time = extract_utc_hour_features(rows["event_ts"])

    features = {
        "handshake_ms": pd.to_numeric(rows["handshake_ms"]),
        "sensor_consistency": pd.to_numeric(rows["sensor_consistency"]).astype(
            float
        ),
        "retry_count": pd.to_numeric(rows["retry_count"]),
        "sensor_avg_var": sensors["sensor_avg_var"],
        "sensor_count": sensors["sensor_count"],
        "permission_count": (
            rows["granted_permissions"].map(count_permissions).astype(int)
        ),
        "step_ratio": pd.to_numeric(rows["step_ratio"]),
        "utc_hour_cos": time["utc_hour_cos"],
        "utc_hour_sin": time["utc_hour_sin"],
    }
    features = pd.DataFrame(features, index=rows.index)
    if use_sensor_type_counts:
        features = pd.concat([features, sensors[SENSOR_SAMPLE_COUNT_COLUMNS]], axis=1)
    return features
