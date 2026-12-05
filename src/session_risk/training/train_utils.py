from collections.abc import Iterable
from statistics import mean
from typing import Protocol, SupportsInt, cast

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedGroupKFold

from .model import model_inputs


class _ProbabilityModel(Protocol):
    @property
    def classes_(self) -> np.ndarray: ...

    def predict_proba(self, X: pd.DataFrame, /) -> np.ndarray: ...


def _classification_metrics(predictions: pd.DataFrame, threshold: float) -> dict:
    actual = predictions["label"]
    scores = predictions["score"]
    classified = scores.gt(threshold).astype(int)
    positives = int(actual.eq(1).sum())
    return {
        "sessions": len(predictions),
        "accounts": int(predictions["account_id"].nunique()),
        "positives": positives,
        "ap": float(average_precision_score(actual, scores)) if positives else None,
        "confusion_matrix": confusion_matrix(
            actual, classified, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            actual,
            classified,
            labels=[0, 1],
            output_dict=True,
            zero_division=0,
        ),
    }


def evaluate_predictions(predictions: pd.DataFrame, *, threshold: float) -> dict:
    """Summarize held-out predictions per fold and pooled across folds."""
    folds = [
        {
            "fold": int(cast(SupportsInt, fold)),
            **_classification_metrics(held_out, threshold),
        }
        for fold, held_out in predictions.groupby("fold", sort=True)
    ]
    fold_ap = [fold["ap"] for fold in folds if fold["ap"] is not None]
    return {
        "threshold": threshold,
        "folds": folds,
        "mean_fold_ap": mean(fold_ap) if fold_ap else None,
        "overall": _classification_metrics(predictions, threshold),
    }


def account_grouped_splits(sessions: pd.DataFrame, *, folds: int, seed: int):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return splitter.split(sessions, sessions["label"], groups=sessions["account_id"])


def predictions_from_folds(
    sessions: pd.DataFrame,
    fitted_folds: Iterable[tuple[np.ndarray, _ProbabilityModel]],
) -> pd.DataFrame:
    """Score each held-out fold and return predictions in input row order."""
    rows = model_inputs(sessions)
    fold_numbers = np.empty(len(sessions), dtype=int)
    scores = np.empty(len(sessions))
    for fold, (held_out, model) in enumerate(fitted_folds, start=1):
        positive = np.flatnonzero(model.classes_ == 1).item()
        scores[held_out] = model.predict_proba(rows.iloc[held_out])[:, positive]
        fold_numbers[held_out] = fold

    metadata = sessions[["session_id", "account_id", "event_ts", "label"]]
    return metadata.assign(fold=fold_numbers, score=scores)


def cross_validated_predictions(
    estimator: BaseEstimator,
    sessions: pd.DataFrame,
    *,
    folds: int,
    seed: int,
) -> pd.DataFrame:
    """Fit the same estimator for each account-grouped fold and score its holdout."""
    rows = model_inputs(sessions)
    labels = sessions["label"]
    fitted = (
        (held_out, clone(estimator).fit(rows.iloc[train], labels.iloc[train]))
        for train, held_out in account_grouped_splits(sessions, folds=folds, seed=seed)
    )
    return predictions_from_folds(sessions, fitted)
