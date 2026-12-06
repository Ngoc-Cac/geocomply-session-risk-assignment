from ._validation import finite_number, numeric_vector, require_object
from .features import BASE_FEATURES, COUNT_FEATURES
from .imputation import load_imputation
from .predictor import PredictorV1


def load_v1(state: dict) -> PredictorV1:
    options = require_object(state.get("features"), "features")
    counts = options.get("sensor_sample_counts")
    if not isinstance(counts, bool):
        raise TypeError("features.sensor_sample_counts must be a boolean")
    feature_order = BASE_FEATURES + COUNT_FEATURES if counts else BASE_FEATURES
    if state.get("feature_order") != list(feature_order):
        raise ValueError("Invalid v1 feature_order")
    scalers = require_object(state.get("scalers"), "scalers")
    if set(scalers) != set(feature_order):
        raise ValueError("scalers must match feature_order")
    scaling = []
    for name in feature_order:
        center, scale = numeric_vector(scalers[name], 2, f"scalers.{name}")
        if scale <= 0:
            raise ValueError("scaler scales must be positive")
        scaling.append((center, scale))
    classifier = require_object(state.get("classifier"), "classifier")
    return PredictorV1(
        feature_order,
        counts,
        tuple(scaling),
        load_imputation(
            require_object(state.get("imputation"), "imputation"), feature_order
        ),
        numeric_vector(
            classifier.get("coefficients"),
            len(feature_order),
            "classifier.coefficients",
        ),
        finite_number(classifier.get("intercept"), "classifier.intercept"),
    )
