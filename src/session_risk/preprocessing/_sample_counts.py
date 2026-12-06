from sklearn.preprocessing import StandardScaler

from session_risk.features.sensors import SENSOR_SAMPLE_COUNT_COLUMNS

GROUP_ORDER = 50
REQUIRES_SENSOR_SAMPLE_COUNTS = True


def build_group() -> tuple[str, StandardScaler, list[str]]:
    return "sample_counts", StandardScaler(), list(SENSOR_SAMPLE_COUNT_COLUMNS)
