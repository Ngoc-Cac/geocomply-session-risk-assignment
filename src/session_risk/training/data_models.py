import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from session_risk.inference.export import export_predictor
from session_risk.preprocessing.imputation import ImputationConfig

_MODEL_PATH = Path("checkpoint/model.joblib")
_SERVING_MODEL_FILENAME = "model.json"
_PREDICTIONS_FILENAME = "predictions.csv"
_METRICS_FILENAME = "metrics.json"


@dataclass(frozen=True)
class LogisticRegressionConfig:
    kind: ClassVar[str] = "logistic_regression"
    C: float
    solver: str
    max_iter: int


@dataclass(frozen=True)
class CrossValidationConfig:
    folds: int
    seed: int


@dataclass(frozen=True)
class EvaluationConfig:
    threshold: float

    def __post_init__(self) -> None:
        if type(self.threshold) not in (int, float) or not 0 <= self.threshold <= 1:
            raise ValueError("Evaluation threshold must be a number between 0 and 1")


@dataclass(frozen=True)
class FeatureConfig:
    sensor_sample_counts: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_sample_counts, bool):
            raise TypeError("features.sensor_sample_counts must be a boolean")


@dataclass(frozen=True)
class TrainingConfig:
    model: LogisticRegressionConfig
    cross_validation: CrossValidationConfig
    evaluation: EvaluationConfig
    features: FeatureConfig = field(default_factory=FeatureConfig)
    imputation: ImputationConfig = field(default_factory=ImputationConfig)

    @staticmethod
    def load_config(path: Path) -> TrainingConfig:
        """Load either a training config or a saved run manifest."""
        with path.open("rb") as file:
            settings = tomllib.load(file)
        required = {"model", "cross_validation", "evaluation"}
        if not all(isinstance(settings.get(name), dict) for name in required):
            raise ValueError(
                "Training config requires [model], [cross_validation], and [evaluation]"
            )
        model = settings["model"].copy()
        kind = model.pop("kind", LogisticRegressionConfig.kind)
        if kind != LogisticRegressionConfig.kind:
            raise ValueError(f"Unsupported model kind: {kind!r}")
        try:
            imputation = settings.get("imputation", {})
            if not isinstance(imputation, dict):
                raise TypeError("imputation must be a TOML table")
            imputation = imputation.copy()
            if "candidate_clusters" in imputation:
                candidates = imputation["candidate_clusters"]
                if not isinstance(candidates, list):
                    raise TypeError("imputation.candidate_clusters must be an array")
                imputation["candidate_clusters"] = tuple(candidates)
            return TrainingConfig(
                model=LogisticRegressionConfig(**model),
                cross_validation=CrossValidationConfig(**settings["cross_validation"]),
                evaluation=EvaluationConfig(**settings["evaluation"]),
                features=FeatureConfig(**settings.get("features", {})),
                imputation=ImputationConfig(**imputation),
            )
        except TypeError as error:
            raise ValueError(f"Invalid training config: {error}") from error


@dataclass
class TrainingResult:
    model: Pipeline
    predictions: pd.DataFrame
    metrics: dict

    def save(self, output_dir: Path) -> dict[str, str]:
        """Write the result artifacts into a staging directory and return relative paths."""
        metrics = json.dumps(self.metrics, indent=2, allow_nan=False) + "\n"
        model_path = self.save_checkpoint(output_dir)
        export_predictor(self.model, output_dir / _SERVING_MODEL_FILENAME)
        self.predictions.to_csv(output_dir / _PREDICTIONS_FILENAME, index=False)
        (output_dir / _METRICS_FILENAME).write_text(metrics, encoding="utf-8")
        return {
            "model": model_path.relative_to(output_dir).as_posix(),
            "serving_model": _SERVING_MODEL_FILENAME,
            "predictions": _PREDICTIONS_FILENAME,
            "metrics": _METRICS_FILENAME,
        }

    def save_checkpoint(self, output_dir: Path) -> Path:
        """Save the fitted pipeline under the run's checkpoint directory."""
        path = output_dir / _MODEL_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            joblib.dump(self.model, staged)
            staged.replace(path)
        return path

    @staticmethod
    def load_checkpoint(output_dir: Path) -> Pipeline:
        """Load a trusted run's fitted pipeline without loading evaluation results."""
        path = output_dir / _MODEL_PATH
        legacy_path = output_dir / path.name
        if not path.exists() and legacy_path.is_file():
            path = legacy_path
        return joblib.load(path)

    @staticmethod
    def load(output_dir: Path) -> TrainingResult:
        """Load the fitted pipeline, held-out predictions, and metrics of a trusted run."""
        metrics = json.loads(
            (output_dir / _METRICS_FILENAME).read_text(encoding="utf-8")
        )
        predictions = pd.read_csv(
            output_dir / _PREDICTIONS_FILENAME,
            dtype={"session_id": str, "account_id": str, "event_ts": str},
            keep_default_na=False,
        )
        return TrainingResult(
            TrainingResult.load_checkpoint(output_dir), predictions, metrics
        )
