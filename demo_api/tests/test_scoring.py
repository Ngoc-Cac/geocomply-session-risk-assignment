import csv
import unittest
from pathlib import Path

from hamcrest import assert_that, equal_to, is_, none, not_none
from session_risk.inference import load_predictor
from sessions.scoring import Scorer


def _stream_row() -> dict[str, str]:
    candidates = [
        Path(__file__).resolve().parents[3] / "asset" / "data" / "stream_sessions.csv",
        Path(
            "/home/cactr/Projects/temp/ml-intern-assignment/asset/data/stream_sessions.csv"
        ),
    ]
    for path in candidates:
        if path.exists():
            with path.open(encoding="utf-8", newline="") as source:
                return next(csv.DictReader(source))
    raise FileNotFoundError("stream_sessions.csv not found")


class ScoringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.scorer = Scorer(
            load_predictor(root / "assets" / "model" / "baseline.json"),
            model_version="baseline-v0.1.1",
            threshold=0.5,
        )
        cls.row = _stream_row()

    def test_scores_valid_row(self):
        result = self.scorer.score(self.row)

        assert_that(result.verdict, equal_to("clear"))
        assert_that(result.model_version, equal_to("baseline-v0.1.1"))
        assert_that(result.error, is_(none()))
        assert_that(result.risk_probability, not_none())
        assert result.risk_probability is not None
        assert 0.0 <= result.risk_probability <= 1.0

    def test_blank_sensor_consistency_is_imputed_by_model(self):
        row = dict(self.row)
        row["sensor_consistency"] = ""

        result = self.scorer.score(row)

        assert_that(result.error, is_(none()))
        assert_that(result.verdict in {"clear", "suspicious"}, is_(True))
        assert_that(result.risk_probability, not_none())

    def test_unscorable_row_is_quarantined_not_raised(self):
        row = dict(self.row)
        row["sensor_payload"] = "{"

        result = self.scorer.score(row)

        assert_that(result.verdict, equal_to("invalid"))
        assert_that(result.risk_probability, is_(none()))
        assert_that(result.error, not_none())
