import numpy as np
import pandas as pd
import pytest
from hamcrest import assert_that, equal_to, has_property, is_, none, not_
from numpy.testing import assert_allclose
from sklearn.base import BaseEstimator, ClassifierMixin

from session_risk.training.train_utils import (
    cross_validated_predictions,
    evaluate_predictions,
)


class RankedFixtureClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, rows, labels):
        assert_that(self, not_(has_property("training_accounts_")))
        self.training_accounts_ = set(rows["fixture_account"])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, rows):
        assert_that(
            self.training_accounts_.isdisjoint(rows["fixture_account"]), is_(True)
        )
        scores = rows["fixture_score"].to_numpy()
        return np.column_stack((1 - scores, scores))


@pytest.fixture
def sessions():
    visits = [
        ("2026-09-03T00:00:00Z", 1, 0.90),
        ("2026-09-02T00:00:00Z", 1, 0.85),
        ("2026-09-02T00:00:00Z", 0, 0.86),
        ("2026-09-01T00:00:00Z", 0, 0.10),
    ]
    rows = pd.DataFrame(
        {
            "session_id": f"session-{account}-{visit}",
            "account_id": f"acct-{account}",
            "fixture_account": f"acct-{account}",
            "event_ts": timestamp,
            "label": label,
            "fixture_score": score,
        }
        for account in range(10)
        for visit, (timestamp, label, score) in enumerate(visits)
    )
    return rows


def test_reports_one_held_out_prediction_per_session(sessions):
    predictions = cross_validated_predictions(
        RankedFixtureClassifier(), sessions, folds=5, seed=42
    )

    assert_that(
        predictions.columns.tolist(),
        equal_to(["session_id", "account_id", "event_ts", "label", "fold", "score"]),
    )
    assert_that(
        predictions["session_id"].tolist(), equal_to(sessions["session_id"].tolist())
    )
    assert_that(sorted(predictions["fold"].unique()), equal_to([1, 2, 3, 4, 5]))
    assert_that(
        predictions.groupby("account_id")["fold"].nunique().tolist(), equal_to([1] * 10)
    )
    assert_allclose(predictions["score"], sessions["fixture_score"])

    metrics = evaluate_predictions(predictions, threshold=0.85)

    assert_that([fold["fold"] for fold in metrics["folds"]], equal_to([1, 2, 3, 4, 5]))
    assert_allclose([fold["ap"] for fold in metrics["folds"]], 5 / 6)
    assert_that(metrics["overall"]["confusion_matrix"], equal_to([[10, 10], [10, 10]]))
    assert_that(
        metrics["overall"]["classification_report"]["1"]["recall"], equal_to(0.5)
    )
    assert_that(
        metrics["overall"]["classification_report"]["weighted avg"]["f1-score"],
        equal_to(0.5),
    )


def test_marks_fold_ap_unavailable_when_there_are_no_positives(sessions):
    predictions = sessions.assign(fold=1, score=0.10)
    predictions.loc[predictions["label"].eq(0), "fold"] = 2

    metrics = evaluate_predictions(predictions, threshold=0.5)

    normal_only = metrics["folds"][1]
    assert_that(normal_only["positives"], equal_to(0))
    assert_that(normal_only["ap"], none())
    assert_that(normal_only["confusion_matrix"], equal_to([[20, 0], [0, 0]]))
    assert_that(metrics["mean_fold_ap"], equal_to(1.0))
