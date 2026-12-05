from hamcrest import assert_that, equal_to

from session_risk.training.model import build_pipeline


def test_pipeline_includes_post_imputer_only_for_kmeans():
    baseline = build_pipeline(C=1.0, solver="lbfgs", max_iter=100)
    clustered = build_pipeline(
        C=1.0,
        solver="lbfgs",
        max_iter=100,
        imputation_method="kmeans",
        cluster_columns=("handshake_ms",),
    )

    assert_that(
        [name for name, _ in baseline.steps],
        equal_to(["features", "preprocessing", "classifier"]),
    )
    assert_that(
        [name for name, _ in clustered.steps],
        equal_to(["features", "preprocessing", "imputer", "classifier"]),
    )
