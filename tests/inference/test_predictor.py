import json
from pathlib import Path

import pytest
from hamcrest import assert_that, close_to

from session_risk.inference import load_predictor

_FIXTURE = Path(__file__).with_name("model-v1.json")


def test_v1_fixture_scores_raw_session():
    predictor = load_predictor(_FIXTURE)
    row = {
        "handshake_ms": "3",
        "step_ratio": "0.001",
        "sensor_consistency": "",
        "retry_count": "2",
        "sensor_payload": '{"gyro":{"var":0.5},"accel":{"var":1.5}}',
        "granted_permissions": "camera;camera;;wifi.state",
        "event_ts": "2026-09-06T00:55:00-06:00",
    }
    assert_that(predictor.predict(row), close_to(49.52258872223978, 1e-12))
    assert_that(
        predictor.predict({**row, "sensor_consistency": 0.75}),
        close_to(54.02258872223978, 1e-12),
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format_version": 2}, "Unsupported model format version"),
        ({"format_version": True}, "Unsupported model format version"),
        ({"classifier": {"coefficients": [1], "intercept": 0}}, "coefficients"),
        ({"imputation": {"kind": "constant", "fill": float("inf")}}, "finite"),
        (
            {
                "imputation": {
                    "kind": "kmeans",
                    "inputs": ["retry_count"],
                    "centroids": [[1, 2]],
                    "fills": [0],
                }
            },
            "centroids",
        ),
    ],
)
def test_loader_rejects_invalid_artifacts(tmp_path, change, message):
    state = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    path = tmp_path / "model.json"
    path.write_text(json.dumps(state | change), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_predictor(path)
