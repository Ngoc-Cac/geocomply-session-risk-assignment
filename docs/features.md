# Features

`extract_features` turns raw session columns into a numeric feature table.
`build_preprocessor` then transforms that table into model inputs. This page
covers raw inputs, derived features, preprocessing, and imputation.

## Required raw columns

| Column | Used as |
| --- | --- |
| `handshake_ms` | Numeric |
| `step_ratio` | Numeric |
| `sensor_consistency` | Numeric; empty becomes `NaN` |
| `retry_count` | Numeric |
| `sensor_payload` | JSON object: `{"<type>": {"var": <number>, "n": <int>}}` |
| `granted_permissions` | `;`-separated string |
| `event_ts` | ISO 8601 timestamp |

`session_id`, `account_id`, and `label` are not read by the extractor.

## extract_features

```
extract_features(rows: DataFrame, *, use_sensor_type_counts: bool = False) -> DataFrame
```

Returns a numeric `DataFrame` with the same index.

## Pass-through numeric columns

These raw columns keep their value, except `sensor_consistency`, where an empty
value becomes `NaN` and is later imputed.

| Column | Handling |
| --- | --- |
| `handshake_ms` | Numeric |
| `step_ratio` | Numeric |
| `sensor_consistency` | Numeric; empty → `NaN` |
| `retry_count` | Numeric |

## Derived features

These are computed from the raw columns.

| Feature | Formula |
| --- | --- |
| `sensor_avg_var` | Mean of `var` over reported sensors |
| `sensor_count` | Number of reported sensors |
| `permission_count` | Count of unique non-empty permissions |
| `utc_hour_cos` | `cos(utc_hour * 2π / 24)` |
| `utc_hour_sin` | `sin(utc_hour * 2π / 24)` |

## Optional sensor counts

With `use_sensor_type_counts=True`, eight columns are appended:

`accel_count`, `baro_count`, `grav_count`, `gyro_count`, `light_count`,
`mag_count`, `prox_count`, `rot_count`.

Each is the sensor's `n`, or `0` when that type did not report.

## Model input order

1. `handshake_ms`
2. `step_ratio`
3. `sensor_consistency`
4. `retry_count`
5. `sensor_avg_var`
6. `sensor_count`
7. `permission_count`
8. `utc_hour_cos`
9. `utc_hour_sin`

The eight optional count columns follow, in the order listed above.

## Preprocessing

```
build_preprocessor(*, sensor_sample_counts: bool = False, imputation_method: str = "zero") -> ColumnTransformer
feature_columns(*, sensor_sample_counts: bool = False) -> tuple[str, ...]
cluster_columns() -> tuple[str, ...]
```

| Order | Group | Columns | Transform |
| --- | --- | --- | --- |
| 10 | `handshake` | `handshake_ms` | `log1p` → `StandardScaler` |
| 20 | `step` | `step_ratio` | `log1p(x * 1000)` → `StandardScaler` |
| 30 | `consistency` | `sensor_consistency` | Depends on method |
| 40 | `standard` | `retry_count`, `sensor_avg_var`, `sensor_count`, `permission_count`, `utc_hour_cos`, `utc_hour_sin` | `StandardScaler` |
| 50 | `sample_counts` | Eight `*_count` columns | `StandardScaler` |

`sample_counts` is included only when `sensor_sample_counts=True`.

`feature_columns()` returns the same order. `cluster_columns()` returns the base
features without `sensor_consistency`.

## Imputation

| Method | Consistency branch | Fill |
| --- | --- | --- |
| `zero` | `StandardScaler` → `SimpleImputer(constant 0)` | `0` in scaled space |
| `median` | `StandardScaler` → `SimpleImputer(median)` | Training median in scaled space |
| `kmeans` | `StandardScaler` only | Cluster mean, by `KMeansImputer` after preprocessing |

Scaling happens before imputation in every branch. Fills are therefore in
standardized units, not raw units. See [Configuration → imputation](configuration.md#imputation)
for the config keys.

### KMeansImputer

```
build_post_imputer(*, method, cluster_columns, n_clusters, seed) -> KMeansImputer | None
```

Returns `None` unless `method == "kmeans"`.

`KMeansImputer` clusters rows on `cluster_columns` (scaled), then fills each
missing `sensor_consistency` with the mean consistency of its cluster. A cluster
with no observed consistency uses the overall mean.

### ImputationConfig

```
ImputationConfig(method="zero", candidate_clusters=(4, 8, 16), selection_folds=3)
```

Cluster-count selection happens in `run_training`, not in the transformer. See
[Training](training.md).

## Adding a feature group

Create `src/session_risk/preprocessing/_name.py`:

```python
GROUP_ORDER = 60

def build_group():
    return "name", transformer, ["column"]
```

Groups are discovered automatically. Set `REQUIRES_SENSOR_SAMPLE_COUNTS = True`
if the group needs the optional count columns.

## Errors

- Malformed `sensor_payload` JSON raises the JSON decoder's `ValueError`.
- An empty `sensor_payload` object raises `ValueError` (mean of no variances).
- A missing or malformed timestamp raises a pandas parse error.

`extract_features` does not drop bad rows. The training CLI surfaces these as a
non-zero exit; see [Training → Exit codes](training.md#exit-codes).
