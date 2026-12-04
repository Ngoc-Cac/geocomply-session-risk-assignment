import json
from statistics import mean

import pandas as pd

_SENSOR_TYPES = ("accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot")
SENSOR_SAMPLE_COUNT_COLUMNS = [f"{sensor}_count" for sensor in _SENSOR_TYPES]


def _sample_counts(sensors: dict) -> dict[str, int]:
    return {
        f"{sensor}_count": sensors[sensor]["n"] if sensor in sensors else 0
        for sensor in _SENSOR_TYPES
    }


def extract_sensor_features(
    payloads: pd.Series,
    *,
    per_type_counts: bool = False,
) -> pd.DataFrame:
    readings = payloads.map(json.loads)
    variance = readings.map(
        lambda sensors: mean(sensor["var"] for sensor in sensors.values())
    )
    features = pd.DataFrame(
        {
            "sensor_avg_var": variance.astype(float),
            "sensor_count": readings.map(len).astype(int),
        },
        index=payloads.index,
    )
    if per_type_counts:
        counts = pd.DataFrame(
            [_sample_counts(sensors) for sensors in readings],
            index=payloads.index,
            columns=SENSOR_SAMPLE_COUNT_COLUMNS,
            dtype=int,
        )
        return pd.concat([features, counts], axis=1)
    return features
