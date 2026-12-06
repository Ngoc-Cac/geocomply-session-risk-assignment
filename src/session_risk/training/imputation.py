import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from session_risk.preprocessing.imputation import ImputationConfig


def fit_with_imputation_selection(
    pipeline: Pipeline,
    rows: pd.DataFrame,
    labels: pd.Series,
    *,
    accounts: pd.Series,
    config: ImputationConfig,
    seed: int,
) -> tuple[Pipeline, dict]:
    """Fit a pipeline, selecting the cluster count within these accounts if needed."""
    if config.method != "kmeans":
        return clone(pipeline).fit(rows, labels), {}

    candidates = sorted(config.candidate_clusters)
    if len(candidates) == 1:
        model = (
            clone(pipeline)
            .set_params(imputer__n_clusters=candidates[0])
            .fit(rows, labels)
        )
        return model, {"selected_clusters": candidates[0], "candidate_mean_ap": {}}

    if accounts.nunique() < config.selection_folds:
        raise ValueError("Not enough training accounts for imputation.selection_folds")
    splitter = StratifiedGroupKFold(
        n_splits=config.selection_folds, shuffle=True, random_state=seed
    )
    splits = [
        (train, held_out)
        for train, held_out in splitter.split(rows, labels, groups=accounts)
        if labels.iloc[held_out].eq(1).any()
    ]
    if not splits:
        raise ValueError(
            "No inner holdout has positive labels for imputation selection"
        )

    # GridSearchCV breaks ties by candidate order, so the smaller k wins.
    search = GridSearchCV(
        pipeline,
        {"imputer__n_clusters": candidates},
        scoring="average_precision",
        cv=splits,
        error_score="raise",
    ).fit(rows, labels)
    return search.best_estimator_, {
        "selected_clusters": search.best_params_["imputer__n_clusters"],
        "candidate_mean_ap": {
            str(k): float(score)
            for k, score in zip(
                candidates, search.cv_results_["mean_test_score"], strict=True
            )
        },
    }


def reconstruction_metrics(model: Pipeline, held_out: pd.DataFrame) -> dict:
    """Mask known held-out readings and measure imputation error in original units."""
    actual = pd.to_numeric(held_out["sensor_consistency"])
    observed = actual.notna()
    if not observed.any():
        return {"reconstruction_observed": 0, "reconstruction_mae": None}

    masked = held_out.loc[observed].assign(sensor_consistency=np.nan)
    transformed = np.asarray(model[:-1].transform(masked))
    preprocessor = model.named_steps["preprocessing"]
    column = preprocessor.get_feature_names_out().tolist().index("sensor_consistency")
    branch = preprocessor.named_transformers_["consistency"]
    scaler = (
        branch
        if isinstance(branch, StandardScaler)
        else branch.named_steps["standardscaler"]
    )
    fills = scaler.inverse_transform(transformed[:, [column]]).ravel()
    return {
        "reconstruction_observed": len(fills),
        "reconstruction_mae": float(mean_absolute_error(actual.loc[observed], fills)),
    }


def summarize_imputation(method: str, folds: list[dict], final_selection: dict) -> dict:
    """Combine fold diagnostics, weighting reconstruction error by observed readings."""
    observed = sum(fold["reconstruction_observed"] for fold in folds)
    error = sum(
        fold["reconstruction_mae"] * fold["reconstruction_observed"]
        for fold in folds
        if fold["reconstruction_mae"] is not None
    )
    return {
        "method": method,
        "folds": folds,
        "final": final_selection,
        "reconstruction_observed": observed,
        "reconstruction_mae": error / observed if observed else None,
    }
