import numpy as np
import pandas as pd
import pytest
from hamcrest import assert_that, equal_to, instance_of, is_
from pandas.testing import assert_frame_equal

from session_risk.preprocessing.imputation import KMeansImputer, build_post_imputer


def test_fills_only_missing_consistency_with_the_training_cluster_mean():
    training = pd.DataFrame(
        {
            "handshake_ms": [-10, -9, -8, -1, 0, 9, 10],
            "sensor_consistency": [-1.0, -1.0, 0.5, 0.75, 0.75, np.nan, np.nan],
        }
    )
    held_out = pd.DataFrame(
        {
            "handshake_ms": [-10, 10, 10],
            "sensor_consistency": [np.nan, np.nan, 0.2],
        },
        index=[4, 9, 2],
    )

    imputer = KMeansImputer(("handshake_ms",), 3, 42)
    result = imputer.fit(training).transform(held_out)

    # The cluster around 10 has no observed values, so it uses the global mean.
    assert_frame_equal(result, held_out.assign(sensor_consistency=[-0.5, 0.0, 0.2]))


def test_post_imputer_only_exists_for_kmeans():
    for method in ("zero", "median"):
        assert_that(
            build_post_imputer(
                method=method,
                cluster_columns=("handshake_ms",),
                n_clusters=2,
                seed=42,
            ),
            is_(None),
        )

    imputer = build_post_imputer(
        method="kmeans",
        cluster_columns=("handshake_ms",),
        n_clusters=2,
        seed=42,
    )

    assert_that(imputer, instance_of(KMeansImputer))
    assert_that(imputer.columns, equal_to(("handshake_ms",)))
    assert_that(imputer.n_clusters, equal_to(2))
    assert_that(imputer.random_state, equal_to(42))


def test_kmeans_post_imputer_requires_cluster_columns():
    with pytest.raises(ValueError, match="clustering columns"):
        build_post_imputer(method="kmeans", cluster_columns=(), n_clusters=2, seed=42)
