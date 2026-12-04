import json
from statistics import mean

import pandas as pd


def extract_sensor_features(payloads: pd.Series) -> pd.DataFrame:
    readings = payloads.map(json.loads)
    variance = readings.map(
        lambda sensors: mean(sensor["var"] for sensor in sensors.values())
    )
    return pd.DataFrame(
        {
            "sensor_avg_var": variance.astype(float),
            "sensor_count": readings.map(len).astype(int),
        },
        index=payloads.index,
    )
