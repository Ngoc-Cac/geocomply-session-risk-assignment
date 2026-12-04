from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

GROUP_ORDER = 30


def build_group() -> tuple[str, Pipeline, list[str]]:
    return (
        "consistency",
        make_pipeline(
            StandardScaler(),
            SimpleImputer(strategy="constant", fill_value=0),
        ),
        ["sensor_consistency"],
    )
