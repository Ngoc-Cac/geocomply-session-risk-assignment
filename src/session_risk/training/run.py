import pandas as pd
from sklearn.pipeline import Pipeline

from session_risk.preprocessing.imputation_selection import (
    fit_with_imputation_selection,
    reconstruction_metrics,
    summarize_imputation,
)

from .data_models import TrainingConfig, TrainingResult
from .model import build_pipeline, model_inputs
from .train_utils import (
    account_grouped_splits,
    evaluate_predictions,
    predictions_from_folds,
)

_CLUSTER_INPUTS = (
    "handshake_ms",
    "step_ratio",
    "retry_count",
    "sensor_avg_var",
    "sensor_count",
    "permission_count",
    "utc_hour_cos",
    "utc_hour_sin",
)


def run_training(sessions: pd.DataFrame, config: TrainingConfig) -> TrainingResult:
    """Evaluate held-out accounts, then fit the final model on all sessions."""
    labels = pd.to_numeric(sessions["label"])
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Training data must contain both binary labels 0 and 1")

    sessions = sessions.assign(label=labels)
    model_config = config.model
    split = config.cross_validation
    pipeline = build_pipeline(
        C=model_config.C,
        solver=model_config.solver,
        max_iter=model_config.max_iter,
        sensor_sample_counts=config.features.sensor_sample_counts,
        imputation_method=config.imputation.method,
        cluster_columns=_CLUSTER_INPUTS,
        seed=split.seed,
    )
    return fit_and_evaluate(pipeline, sessions, config)


def fit_and_evaluate(
    pipeline: Pipeline, sessions: pd.DataFrame, config: TrainingConfig
) -> TrainingResult:
    """Evaluate the outer holdouts, then use the same fitting operation on all rows."""
    split = config.cross_validation
    imputation_folds = []

    def fit(training: pd.DataFrame) -> tuple[Pipeline, dict]:
        return fit_with_imputation_selection(
            pipeline,
            model_inputs(training),
            training["label"],
            accounts=training["account_id"],
            config=config.imputation,
            seed=split.seed,
        )

    def fitted_folds():
        splits = account_grouped_splits(sessions, folds=split.folds, seed=split.seed)
        for fold, (train, held_out) in enumerate(splits, start=1):
            model, selection = fit(sessions.iloc[train])
            imputation_folds.append(
                {
                    "fold": fold,
                    **selection,
                    **reconstruction_metrics(
                        model, model_inputs(sessions.iloc[held_out])
                    ),
                }
            )
            yield held_out, model

    predictions = predictions_from_folds(sessions, fitted_folds())
    metrics = evaluate_predictions(predictions, threshold=config.evaluation.threshold)
    model, final_selection = fit(sessions)
    metrics["imputation"] = summarize_imputation(
        config.imputation.method, imputation_folds, final_selection
    )
    return TrainingResult(model, predictions, metrics)
