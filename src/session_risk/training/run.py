import pandas as pd

from .data_models import TrainingConfig, TrainingResult
from .model import build_pipeline, model_inputs
from .train_utils import cross_validated_predictions, evaluate_predictions


def run_training(sessions: pd.DataFrame, config: TrainingConfig) -> TrainingResult:
    """Evaluate held-out accounts, then fit the final model on all sessions."""
    labels = pd.to_numeric(sessions["label"])
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Training data must contain both binary labels 0 and 1")

    sessions = sessions.assign(label=labels)
    model_config = config.model
    pipeline = build_pipeline(
        C=model_config.C,
        solver=model_config.solver,
        max_iter=model_config.max_iter,
        sensor_sample_counts=config.features.sensor_sample_counts,
    )
    split = config.cross_validation

    predictions = cross_validated_predictions(
        pipeline,
        sessions,
        folds=split.folds,
        seed=split.seed
    )
    metrics = evaluate_predictions(
        predictions,
        threshold=config.evaluation.threshold
    )
    pipeline.fit(model_inputs(sessions), labels)
    return TrainingResult(pipeline, predictions, metrics)
