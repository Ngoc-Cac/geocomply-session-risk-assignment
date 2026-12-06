import numpy as np
import pandas as pd
import pytest
from hamcrest import assert_that, equal_to, has_item, instance_of, is_
from numpy.testing import assert_allclose
from sklearn.preprocessing import StandardScaler

from session_risk import preprocessing
from session_risk.features.sensors import SENSOR_SAMPLE_COUNT_COLUMNS
from session_risk.preprocessing import (
    build_preprocessor,
    cluster_columns,
    feature_columns,
)


@pytest.fixture
def training_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "handshake_ms": [0, 3],
            "sensor_consistency": [0.25, 0.75],
            "retry_count": [0, 2],
            "sensor_avg_var": [0.5, 1.5],
            "sensor_count": [2, 6],
            "permission_count": [1, 5],
            "step_ratio": [0, 0.003],
            "utc_hour_cos": [0, 1],
            "utc_hour_sin": [-1, 0],
        }
    )


def test_transforms_shuffled_columns_using_training_statistics(training_features):
    held_out_features = pd.DataFrame(
        {
            "utc_hour_sin": [0, 1],
            "step_ratio": [0, 0.007],
            "sensor_count": [4, 7],
            "retry_count": [1, 4],
            "handshake_ms": [7, 0],
            "sensor_avg_var": [0.25, 1.5],
            "utc_hour_cos": [1, 0],
            "permission_count": [0, 4],
            "sensor_consistency": [0.75, 0.5],
        }
    )
    preprocessor = build_preprocessor().fit(training_features)

    assert_that(
        preprocessor.get_feature_names_out().tolist(),
        equal_to(
            [
                "handshake_ms",
                "step_ratio",
                "sensor_consistency",
                "retry_count",
                "sensor_avg_var",
                "sensor_count",
                "permission_count",
                "utc_hour_cos",
                "utc_hour_sin",
            ]
        ),
    )
    assert_allclose(
        preprocessor.transform(held_out_features),
        [
            [2, -1, 1, 0, -1.5, 0, -1.5, 1, 1],
            [-1, 2, 0, 3, 1, 1.5, 0.5, -1, 3],
        ],
        atol=1e-12,
    )


def test_scales_sensor_consistency_before_imputing_missing_values(training_features):
    missing_row = training_features.iloc[[0]].assign(sensor_consistency=np.nan)
    training_with_missing = pd.concat(
        [training_features, missing_row], ignore_index=True
    )
    held_out_features = training_features.assign(sensor_consistency=[np.nan, 0.0])

    preprocessor = build_preprocessor().fit(training_with_missing)
    transformed = pd.DataFrame(
        preprocessor.transform(held_out_features),
        columns=preprocessor.get_feature_names_out(),
    )

    assert_allclose(transformed["sensor_consistency"], [0.0, -2.0])


def test_discovers_new_group_in_its_declared_order(
    training_features, tmp_path, monkeypatch
):
    (tmp_path / "_test_extra_group.py").write_text(
        "from sklearn.preprocessing import StandardScaler\n\n"
        "GROUP_ORDER = 15\n\n"
        "def build_group():\n"
        "    return 'extra', StandardScaler(), ['extra_feature']\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        preprocessing, "__path__", [*preprocessing.__path__, str(tmp_path)]
    )
    features = training_features.assign(extra_feature=[5, 9])

    preprocessor = build_preprocessor().fit(features)

    assert_that(
        preprocessor.get_feature_names_out()[:3].tolist(),
        equal_to(["handshake_ms", "extra_feature", "step_ratio"]),
    )
    assert_that(
        feature_columns()[:3],
        equal_to(("handshake_ms", "extra_feature", "step_ratio")),
    )
    assert_that(cluster_columns(), has_item("extra_feature"))
    assert_allclose(preprocessor.transform(features)[:, 1], [-1, 1])


def test_feature_columns_match_preprocessor_output_order(training_features):
    preprocessor = build_preprocessor().fit(training_features)

    assert_that(
        feature_columns(),
        equal_to(tuple(preprocessor.get_feature_names_out().tolist())),
    )


def test_feature_columns_append_optional_sensor_sample_counts():
    assert_that(
        feature_columns(sensor_sample_counts=True),
        equal_to(feature_columns() + tuple(SENSOR_SAMPLE_COUNT_COLUMNS)),
    )


def test_cluster_columns_are_base_predictors_without_consistency():
    assert_that(
        cluster_columns(),
        equal_to(
            (
                "handshake_ms",
                "step_ratio",
                "retry_count",
                "sensor_avg_var",
                "sensor_count",
                "permission_count",
                "utc_hour_cos",
                "utc_hour_sin",
            )
        ),
    )


def test_builds_consistency_branch_from_imputation_method(training_features):
    zero = build_preprocessor().fit(training_features)
    median = build_preprocessor(imputation_method="median").fit(training_features)
    kmeans = build_preprocessor(imputation_method="kmeans").fit(training_features)

    zero_imputer = zero.named_transformers_["consistency"].named_steps["simpleimputer"]
    median_imputer = median.named_transformers_["consistency"].named_steps[
        "simpleimputer"
    ]
    assert_that(zero_imputer.strategy, equal_to("constant"))
    assert_that(zero_imputer.fill_value, equal_to(0))
    assert_that(median_imputer.strategy, equal_to("median"))
    assert_that(kmeans.named_transformers_["consistency"], instance_of(StandardScaler))


def test_kmeans_preprocessing_keeps_frame_output_for_post_imputer(training_features):
    preprocessor = build_preprocessor(imputation_method="kmeans").fit(training_features)

    transformed = preprocessor.transform(training_features)

    assert_that(isinstance(transformed, pd.DataFrame), is_(True))
    assert_that("sensor_consistency" in transformed.columns, is_(True))
