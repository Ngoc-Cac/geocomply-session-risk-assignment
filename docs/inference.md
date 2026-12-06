# Inference

The serving path loads a data-only `model.json` and scores raw session rows using
only the Python standard library. No scikit-learn, pandas, numpy, or joblib
imports are needed at load or predict time.

## Artifact

`TrainingResult.save` writes `model.json` with
`session_risk.inference.export.export_predictor`, which validates the fitted
pipeline and the resulting artifact before writing. The loader in
`session_risk.inference._v1` interprets it.

### Top-level fields

| Field | Type | Meaning |
| --- | --- | --- |
| `format_version` | integer | The current checkpoint specification version that the library exports. Currently `1`. |
| `feature_order` | string array | Must match the v1 base features plus optional counts |
| `features.sensor_sample_counts` | boolean | Whether count features are present |
| `scalers` | object | `feature → [center, scale]`; `scale > 0` |
| `imputation` | object | `constant` or `kmeans` |
| `classifier` | object | `coefficients` and `intercept` |

### Imputation

Constant:

```json
{"kind": "constant", "fill": 0.0}
```

K-means:

```json
{
  "kind": "kmeans",
  "inputs": ["handshake_ms", "step_ratio"],
  "centroids": [[0.1, -0.2], [1.0, 0.5]],
  "fills": [-0.3, 0.8]
}
```

| Field | Meaning |
| --- | --- |
| `inputs` | Distinct predictor features, excluding `sensor_consistency` |
| `centroids` | One vector per cluster, same length as `inputs` |
| `fills` | Scaled-space fill for each cluster |

All imputation values are in scaled space.

### Scoring

1. Extract raw features: `log1p(handshake_ms)`, `log1p(step_ratio * 1000)`, and
   the rest untransformed.
2. Standardize each feature: `(value - center) / scale`.
3. If `sensor_consistency` is `NaN`, use the constant fill or, for `kmeans`, the
   fill of the nearest centroid in `inputs` space.
4. `logit = Σ(scaled[i] * coefficients[i]) + intercept`.
5. Raise `ValueError` if the logit is not finite.

`predict` returns the logit, not a probability.

### Artifact validation

`load_predictor` rejects:

| Problem | Error |
| --- | --- |
| `format_version` is not the integer `1` | `ValueError` |
| `feature_order` does not match v1 | `ValueError` |
| `scalers` keys differ from `feature_order` | `ValueError` |
| A scaler scale is not positive | `ValueError` |
| Coefficients, centroids, fills, or intercept have the wrong shape or are non-finite | `ValueError` |
| A numeric field is not a number | `TypeError` |
| `imputation.kind` is unknown | `ValueError` |

## API

### load_predictor

```
load_predictor(path: str | Path) -> Predictor
```

Reads a `model.json` artifact, validates `format_version`, and returns a frozen
scorer.

### Predictor.predict

```
predict(row: Mapping[str, object]) -> float
```

Returns the suspicious-class logit. Convert to a probability with
`1 / (1 + exp(-logit))`.

| Key | Type | Notes |
| --- | --- | --- |
| `handshake_ms` | number or string | |
| `step_ratio` | number or string | |
| `sensor_consistency` | number, string, `""`, or `None` | Empty or `None` is imputed |
| `retry_count` | number or string | |
| `sensor_payload` | JSON string | Must contain at least one sensor |
| `granted_permissions` | string | |
| `event_ts` | ISO 8601 string | Naive timestamps treated as UTC |

Example:

```python
predictor = load_predictor("run/model.json")
logit = predictor.predict({
    "handshake_ms": "3",
    "step_ratio": "0.001",
    "sensor_consistency": "",
    "retry_count": "2",
    "sensor_payload": '{"gyro":{"var":0.5}}',
    "granted_permissions": "camera;wifi",
    "event_ts": "2026-09-06T00:55:00Z",
})
```

### Row errors

| Situation | Error |
| --- | --- |
| Malformed row value or non-finite logit | `ValueError` |

## Guarantee

`session_risk.inference` and `_v1` use only the standard library. A v1 artifact
keeps its original feature and scoring behavior across library versions.

`_v1` is frozen. Changing behavior means adding `_v2` and emitting
`format_version: 2`; never edit v1 in place. See
[DEVELOPMENT.md → Compatibility](../DEVELOPMENT.md#compatibility).
