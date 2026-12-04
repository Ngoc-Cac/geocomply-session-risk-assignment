import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from session_risk.features import extract_features


def test_extracts_baseline_features_from_raw_sessions():
    rows = pd.DataFrame(
        [
            {
                "account_id": "acct_a",
                "label": 1,
                "handshake_ms": "27.5",
                "sensor_consistency": "",
                "retry_count": "2",
                "sensor_payload": '{"gyro": {"var": 0.5}, "accel": {"var": 1.5}}',
                "granted_permissions": "camera;camera;;wifi.state;",
                "step_ratio": "0.002",
                "event_ts": "2026-09-06T00:55:00-06:00",
                "hour_of_day": 20,
            },
            {
                "account_id": "acct_b",
                "label": 0,
                "handshake_ms": "9",
                "sensor_consistency": 0.0,
                "retry_count": "0",
                "sensor_payload": '{"light": {"var": 0.75}}',
                "granted_permissions": "",
                "step_ratio": "0",
                "event_ts": "2026-09-06T18:40:00Z",
                "hour_of_day": 12,
            },
        ],
        index=pd.Index(["session-b", "session-a"], name="source_row"),
    )
    expected = pd.DataFrame(
        {
            "handshake_ms": [27.5, 9.0],
            "sensor_consistency": [np.nan, 0.0],
            "retry_count": [2, 0],
            "sensor_avg_var": [1.0, 0.75],
            "sensor_count": [2, 1],
            "permission_count": [2, 0],
            "step_ratio": [0.002, 0.0],
            "utc_hour_cos": [0.0, 0.0],
            "utc_hour_sin": [1.0, -1.0],
        },
        index=rows.index,
    )

    assert_frame_equal(extract_features(rows), expected, atol=1e-12)
