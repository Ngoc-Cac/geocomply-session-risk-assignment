"""Export supported fitted pipelines to the v1 serving format."""

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

from session_risk.features import extract_features
from session_risk.preprocessing._step_ratio import _log_step_ratio
from session_risk.preprocessing.imputation import KMeansImputer

from ._v1 import BASE_FEATURES, COUNT_FEATURES, load_v1


def _supported(condition: bool, part: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported v1 serving pipeline: {part}")


def _feature_options(extractor: FunctionTransformer) -> bool:
    _supported(
        type(extractor) is FunctionTransformer
        and extractor.func is extract_features
        and not extractor.validate,
        "feature extractor",
    )
    options = extractor.kw_args or {}
    counts = options.get("use_sensor_type_counts", False)
    _supported(
        set(options) <= {"use_sensor_type_counts"} and isinstance(counts, bool),
        "feature options",
    )
    return counts


def _export_scalers(
    preprocessor: ColumnTransformer, counts: bool, cluster_fill: bool
) -> tuple[dict, float]:
    _supported(
        type(preprocessor) is ColumnTransformer
        and preprocessor.remainder == "drop"
        and not preprocessor.transformer_weights,
        "column transformer",
    )
    groups = {
        "handshake": BASE_FEATURES[:1],
        "step": BASE_FEATURES[1:2],
        "consistency": BASE_FEATURES[2:3],
        "standard": BASE_FEATURES[3:],
    }
    if counts:
        groups["sample_counts"] = COUNT_FEATURES
    branches = [
        branch for branch in preprocessor.transformers_ if branch[0] != "remainder"
    ]
    _supported(
        [name for name, _, _ in branches] == list(groups), "preprocessing groups"
    )

    scalers = {}
    fill = 0.0
    logged = {"handshake": np.log1p, "step": _log_step_ratio}
    for name, transformer, columns in branches:
        _supported(tuple(columns) == groups[name], f"{name} columns")
        scaler = transformer
        if name in logged:
            if type(transformer) is not Pipeline or len(transformer.steps) != 2:
                raise ValueError(f"Unsupported v1 serving pipeline: {name} transform")
            transform, scaler = (step for _, step in transformer.steps)
            _supported(
                type(transform) is FunctionTransformer
                and transform.func is logged[name]
                and not transform.validate
                and not transform.kw_args,
                f"{name} transform",
            )
        elif name == "consistency" and not cluster_fill:
            if type(transformer) is not Pipeline or len(transformer.steps) != 2:
                raise ValueError(
                    "Unsupported v1 serving pipeline: consistency transform"
                )
            scaler, imputer = (step for _, step in transformer.steps)
            _supported(
                type(imputer) is SimpleImputer
                and imputer.strategy in ("constant", "median")
                and not imputer.add_indicator
                and isinstance(imputer.missing_values, (float, np.floating))
                and bool(np.isnan(imputer.missing_values)),
                "consistency imputer",
            )
            fill = float(imputer.statistics_[0])
        if (
            type(scaler) is not StandardScaler
            or not scaler.with_mean
            or not scaler.with_std
        ):
            raise ValueError(f"Unsupported v1 serving pipeline: {name} scaler")
        center, scale = scaler.mean_, scaler.scale_
        if not isinstance(center, np.ndarray) or not isinstance(scale, np.ndarray):
            raise TypeError(f"Missing fitted scaler parameters: {name}")
        scalers.update(
            zip(
                columns,
                zip(center.tolist(), scale.tolist(), strict=True),
                strict=True,
            )
        )
    return scalers, fill


def export_predictor(model: Pipeline, path: Path) -> None:
    """Write a data-only artifact from a fitted session risk pipeline."""
    _supported(type(model) is Pipeline, "model")
    check_is_fitted(model)
    names = [name for name, _ in model.steps]
    cluster_fill = names == ["features", "preprocessing", "imputer", "classifier"]
    _supported(
        cluster_fill or names == ["features", "preprocessing", "classifier"],
        "model steps",
    )
    counts = _feature_options(model.named_steps["features"])
    preprocessor = model.named_steps["preprocessing"]
    scalers, fill = _export_scalers(preprocessor, counts, cluster_fill)
    classifier = model.named_steps["classifier"]
    _supported(
        type(classifier) is LogisticRegression
        and classifier.classes_.tolist() == [0, 1],
        "binary logistic regression classifier",
    )

    imputation = {"kind": "constant", "fill": fill}
    if cluster_fill:
        imputer = model.named_steps["imputer"]
        _supported(
            type(imputer) is KMeansImputer and type(imputer.clusterer_) is KMeans,
            "K-means imputer",
        )
        imputation = {
            "kind": "kmeans",
            "inputs": list(imputer.columns),
            "centroids": imputer.clusterer_.cluster_centers_.tolist(),
            "fills": imputer.means_.tolist(),
        }
    state = {
        "format_version": 1,
        "feature_order": preprocessor.get_feature_names_out().tolist(),
        "features": {"sensor_sample_counts": counts},
        "scalers": {name: list(values) for name, values in scalers.items()},
        "imputation": imputation,
        "classifier": {
            "coefficients": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
        },
    }
    load_v1(state)
    path.write_text(
        json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
