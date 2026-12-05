import json
import subprocess
import sys
import tomllib
from hashlib import sha256

import pandas as pd
import pytest
from hamcrest import assert_that, equal_to, has_key, has_length, is_, not_
from numpy.testing import assert_allclose, assert_array_equal
from pandas.testing import assert_frame_equal
from sklearn.preprocessing import FunctionTransformer

from session_risk.inference import load_predictor
from session_risk.inference.export import export_predictor
from session_risk.training.data_models import (
    LogisticRegressionConfig,
    TrainingConfig,
    TrainingResult,
)


@pytest.mark.parametrize(
    ("sensor_sample_counts", "imputation_method"),
    [(False, "zero"), (True, "zero"), (False, "median")],
)
def test_training_manifest_reproduces_saved_results(
    tmp_path,
    sensor_sample_counts,
    imputation_method,
):
    config_path = tmp_path / "training.toml"
    features_toml = (
        "[features]\nsensor_sample_counts = true\n" if sensor_sample_counts else ""
    )
    config_path.write_text(
        "description = 'Fixture settings'\n"
        "[model]\nC = 0.5\nsolver = 'lbfgs'\nmax_iter = 50\n"
        "[cross_validation]\nfolds = 3\nseed = 13\n"
        f"[evaluation]\nthreshold = 0.7\n{features_toml}"
        f"[imputation]\nmethod = '{imputation_method}'\n",
        encoding="utf-8",
    )
    sessions = pd.DataFrame(
        {
            "session_id": f"{account}{label:02}",
            "account_id": account,
            "event_ts": f"2026-09-01T0{label}:00:00Z",
            "handshake_ms": 5 + label,
            "sensor_consistency": ""
            if account == "01" and label == 0
            else 0.8 - 0.5 * label,
            "retry_count": label,
            "sensor_payload": json.dumps({"gyro": {"var": 0.5, "n": 20 - 12 * label}}),
            "granted_permissions": "camera",
            "step_ratio": 0.001,
            "label": label,
        }
        for account in ("01", "02", "03", "04", "05", "06")
        for label in (0, 1)
    )
    source = tmp_path / "sessions.csv"
    sessions.to_csv(source, index=False)
    original = tmp_path / "original"
    reproduced = tmp_path / "reproduced"
    manifest_path = original / "manifest.toml"

    for config, output_dir in ((config_path, original), (manifest_path, reproduced)):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "session_risk._cli.main",
                "train",
                str(source),
                "--config",
                str(config),
                "--output-dir",
                str(output_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    config = TrainingConfig.load_config(config_path)
    assert_that(
        config.model,
        equal_to(LogisticRegressionConfig(C=0.5, solver="lbfgs", max_iter=50)),
    )
    assert_that(config.features.sensor_sample_counts, is_(sensor_sample_counts))
    assert_that(TrainingConfig.load_config(manifest_path), equal_to(config))
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    assert_that(manifest["model"]["kind"], equal_to("logistic_regression"))
    assert_that(
        manifest["manifest"]["training_csv_sha256"],
        equal_to(sha256(source.read_bytes()).hexdigest()),
    )
    assert_that(manifest["manifest"]["model"], equal_to("checkpoint/model.joblib"))
    assert_that((original / "model.joblib").exists(), is_(False))
    assert_that((original / manifest["manifest"]["model"]).is_file(), is_(True))
    assert_that((original / manifest["manifest"]["predictions"]).is_file(), is_(True))
    persisted_metrics = json.loads(
        (original / manifest["manifest"]["metrics"]).read_text()
    )
    assert_that(persisted_metrics, not_(has_key("config")))
    assert_that(persisted_metrics, not_(has_key("training_csv_sha256")))
    assert_that(persisted_metrics["folds"], has_length(3))
    assert_that(persisted_metrics["threshold"], equal_to(0.7))

    result = TrainingResult.load(original)
    rerun = TrainingResult.load(reproduced)
    assert_that(result.metrics, equal_to(persisted_metrics))
    assert_that(rerun.metrics, equal_to(persisted_metrics))
    assert_frame_equal(result.predictions, rerun.predictions, check_exact=True)
    assert_that(
        result.predictions["session_id"].tolist(),
        equal_to(sessions["session_id"].tolist()),
    )
    assert_that(
        result.predictions["account_id"].tolist(),
        equal_to(sessions["account_id"].tolist()),
    )
    raw_sessions = sessions.drop(columns="label")
    checkpoint = TrainingResult.load_checkpoint(original)
    feature_names = (
        checkpoint.named_steps["preprocessing"].get_feature_names_out().tolist()
    )
    assert_that(feature_names, has_length(17 if sensor_sample_counts else 9))
    assert_that("gyro_count" in feature_names, is_(sensor_sample_counts))
    assert_array_equal(
        checkpoint.decision_function(raw_sessions),
        rerun.model.decision_function(raw_sessions),
    )
    assert_that(manifest["manifest"]["serving_model"], equal_to("model.json"))
    predictor = load_predictor(original / manifest["manifest"]["serving_model"])
    assert_allclose(
        [predictor.predict(row) for row in raw_sessions.to_dict("records")],
        checkpoint.decision_function(raw_sessions),
        atol=1e-12,
        rtol=0,
    )

    checkpoint.steps.insert(-1, ("unexpected", FunctionTransformer()))
    with pytest.raises(ValueError, match="model steps"):
        export_predictor(checkpoint, original / "unsupported.json")
