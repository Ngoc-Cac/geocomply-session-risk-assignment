from sklearn.preprocessing import StandardScaler

GROUP_ORDER = 40


def build_group() -> tuple[str, StandardScaler, list[str]]:
    return (
        "standard",
        StandardScaler(),
        [
            "retry_count",
            "sensor_avg_var",
            "sensor_count",
            "permission_count",
            "utc_hour_cos",
            "utc_hour_sin",
        ],
    )
