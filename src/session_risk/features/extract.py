import pandas as pd

from .permissions import count_permissions
from .sensors import extract_sensor_features
from .timestamps import extract_utc_hour_features


def extract_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Return the nine numeric baseline features on the input row index."""
    sensors = extract_sensor_features(rows["sensor_payload"])
    time = extract_utc_hour_features(rows["event_ts"])
    return pd.DataFrame(
        {
            "handshake_ms": pd.to_numeric(rows["handshake_ms"]),
            "sensor_consistency": pd.to_numeric(rows["sensor_consistency"]).astype(float),
            "retry_count": pd.to_numeric(rows["retry_count"]),
            "sensor_avg_var": sensors["sensor_avg_var"],
            "sensor_count": sensors["sensor_count"],
            "permission_count": rows["granted_permissions"].map(count_permissions).astype(int),
            "step_ratio": pd.to_numeric(rows["step_ratio"]),
            "utc_hour_cos": time["utc_hour_cos"],
            "utc_hour_sin": time["utc_hour_sin"],
        },
        index=rows.index,
    )
