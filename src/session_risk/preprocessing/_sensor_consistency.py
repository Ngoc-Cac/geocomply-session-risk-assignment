from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

GROUP_ORDER = 30


def build_consistency_transformer(*, strategy: str) -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        SimpleImputer(strategy=strategy, fill_value=0),
    )


def build_group() -> tuple[str, Pipeline, list[str]]:
    return (
        "consistency",
        build_consistency_transformer(strategy="constant"),
        ["sensor_consistency"],
    )
