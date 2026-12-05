import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from statistics import mean

from ._validation import finite_number, require_object

CONSISTENCY_FEATURE = "sensor_consistency"
BASE_FEATURES = (
    "handshake_ms",
    "step_ratio",
    CONSISTENCY_FEATURE,
    "retry_count",
    "sensor_avg_var",
    "sensor_count",
    "permission_count",
    "utc_hour_cos",
    "utc_hour_sin",
)
_SENSOR_TYPES = ("accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot")
COUNT_FEATURES = tuple(f"{sensor}_count" for sensor in _SENSOR_TYPES)


def extract_features(row: Mapping[str, object], counts: bool) -> dict[str, float]:
    payload = row["sensor_payload"]
    timestamp = row["event_ts"]
    permissions = row["granted_permissions"]
    if not all(isinstance(value, str) for value in (payload, timestamp, permissions)):
        raise ValueError(
            "sensor_payload, event_ts, and granted_permissions must be strings"
        )
    sensors = require_object(json.loads(str(payload)), "sensor_payload")
    if not sensors:
        raise ValueError("sensor_payload must contain at least one reporting sensor")
    event = datetime.fromisoformat(str(timestamp))
    utc_hour = event.astimezone(UTC).hour if event.tzinfo is not None else event.hour
    angle = utc_hour * 2 * math.pi / 24
    consistency = row[CONSISTENCY_FEATURE]
    values = {
        "handshake_ms": math.log1p(float(str(row["handshake_ms"]))),
        "step_ratio": math.log1p(float(str(row["step_ratio"])) * 1000),
        CONSISTENCY_FEATURE: math.nan
        if consistency in ("", None)
        else float(str(consistency)),
        "retry_count": float(str(row["retry_count"])),
        "sensor_avg_var": mean(
            finite_number(summary["var"], "sensor variance")
            for summary in sensors.values()
        ),
        "sensor_count": float(len(sensors)),
        "permission_count": float(len(set(str(permissions).split(";")) - {""})),
        "utc_hour_cos": math.cos(angle),
        "utc_hour_sin": math.sin(angle),
    }
    if counts:
        values.update(
            {
                f"{sensor}_count": finite_number(
                    sensors[sensor]["n"], "sensor sample count"
                )
                if sensor in sensors
                else 0.0
                for sensor in _SENSOR_TYPES
            }
        )
    return values
