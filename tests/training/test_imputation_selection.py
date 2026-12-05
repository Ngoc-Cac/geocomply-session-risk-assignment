import json

import pandas as pd
from hamcrest import assert_that, equal_to, has_items
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.model_selection import StratifiedGroupKFold

from session_risk.inference import load_predictor
from session_risk.training.data_models import (
    CrossValidationConfig,
    EvaluationConfig,
    ImputationConfig,
    LogisticRegressionConfig,
    TrainingConfig,
    TrainingResult,
)
from session_risk.training.run import run_training


def test_kmeans_selection_uses_only_outer_training_accounts(monkeypatch, tmp_path):
    sessions = pd.DataFrame(
        {
            "session_id": f"{account}-{label}",
            "account_id": account,
            "event_ts": f"2026-09-01T0{label}:00:00Z",
            "handshake_ms": 10 + account + label * 20,
            "sensor_consistency": ""
            if account == 0 and label == 0
            else 0.9 - label * 0.6,
            "retry_count": label,
            "sensor_payload": json.dumps({"gyro": {"var": 1 + account / 10}}),
            "granted_permissions": "camera",
            "step_ratio": 0.001,
            "label": label,
        }
        for account in range(8)
        for label in (0, 1)
    )
    config = TrainingConfig(
        model=LogisticRegressionConfig(C=1.0, solver="lbfgs", max_iter=100),
        cross_validation=CrossValidationConfig(folds=2, seed=42),
        evaluation=EvaluationConfig(threshold=0.5),
        imputation=ImputationConfig(
            method="kmeans", candidate_clusters=(3, 2), selection_folds=2
        ),
    )
    original_split = StratifiedGroupKFold.split
    split_accounts = []

    def record_split(self, rows, labels, groups):
        split_accounts.append(set(groups))
        yield from original_split(self, rows, labels, groups)

    monkeypatch.setattr(StratifiedGroupKFold, "split", record_split)

    result = run_training(sessions, config)

    all_accounts = set(sessions["account_id"])
    expected_scopes = [
        all_accounts - set(held_out["account_id"])
        for _, held_out in result.predictions.groupby("fold")
    ]
    assert_that(
        split_accounts, equal_to([all_accounts, *expected_scopes, all_accounts])
    )
    imputation = result.metrics["imputation"]
    assert_that(imputation["reconstruction_observed"], equal_to(15))
    for selection in [*imputation["folds"], imputation["final"]]:
        assert_that(selection["selected_clusters"], equal_to(2))
        assert_that(selection["candidate_mean_ap"], has_items("2", "3"))

    paths = result.save(tmp_path)
    raw = sessions.drop(columns="label")
    assert_array_equal(
        TrainingResult.load_checkpoint(tmp_path).decision_function(raw),
        result.model.decision_function(raw),
    )
    serving = load_predictor(tmp_path / paths["serving_model"])
    assert_allclose(
        [serving.predict(row) for row in raw.to_dict("records")],
        result.model.decision_function(raw),
        atol=1e-12,
        rtol=0,
    )
