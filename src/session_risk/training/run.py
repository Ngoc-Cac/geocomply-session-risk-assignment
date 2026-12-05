import pandas as pd
from sklearn.pipeline import Pipeline

from session_risk.preprocessing import cluster_columns as cluster_input_columns

from .data_models import TrainingConfig, TrainingResult
from .imputation import (
    fit_with_imputation_selection,
    reconstruction_metrics,
    summarize_imputation,
)
from .model import build_pipeline, model_inputs
from .train_utils import (
    account_grouped_splits,
    evaluate_predictions,
    predictions_from_folds,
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
        cluster_columns=cluster_input_columns(),
        seed=split.seed,
    )
    return _fit_and_evaluate(pipeline, sessions, config)


def _fit_and_evaluate(
    pipeline: Pipeline, sessions: pd.DataFrame, config: TrainingConfig
) -> TrainingResult:
    """Evaluate the outer holdouts, then use the same fitting operation on all rows."""
    split = config.cross_validation
    imputation_folds = []
    fitted_folds = []

    for fold, (train, held_out) in enumerate(
        account_grouped_splits(sessions, folds=split.folds, seed=split.seed),
        start=1,
    ):
        model, selection = _fit_with_selection(
            pipeline, sessions.iloc[train], config, seed=split.seed
        )
        imputation_folds.append(
            {
                "fold": fold,
                **selection,
                **reconstruction_metrics(model, model_inputs(sessions.iloc[held_out])),
            }
        )
        fitted_folds.append((held_out, model))

    predictions = predictions_from_folds(sessions, fitted_folds)
    metrics = evaluate_predictions(predictions, threshold=config.evaluation.threshold)
    model, final_selection = _fit_with_selection(
        pipeline, sessions, config, seed=split.seed
    )
    metrics["imputation"] = summarize_imputation(
        config.imputation.method, imputation_folds, final_selection
    )
    return TrainingResult(model, predictions, metrics)


def _fit_with_selection(
    pipeline: Pipeline,
    training: pd.DataFrame,
    config: TrainingConfig,
    *,
    seed: int,
) -> tuple[Pipeline, dict]:
    return fit_with_imputation_selection(
        pipeline,
        model_inputs(training),
        training["label"],
        accounts=training["account_id"],
        config=config.imputation,
        seed=seed,
    )
