import numpy as np
import pandas as pd


def extract_utc_hour_features(timestamps: pd.Series) -> pd.DataFrame:
    utc_hour = pd.to_datetime(timestamps, format="ISO8601", utc=True).dt.hour
    hour_angle = utc_hour * 2 * np.pi / 24
    return pd.DataFrame(
        {
            "utc_hour_cos": np.cos(hour_angle),
            "utc_hour_sin": np.sin(hour_angle),
        },
        index=timestamps.index,
    )
