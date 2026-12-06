# Training configuration (`train.toml`)

One TOML file configures a run. `TrainingConfig.load_config` also accepts a
previous run's `manifest.toml`.

## Minimal config

```toml
[model]
C = 1.0
solver = "lbfgs"
max_iter = 100

[cross_validation]
folds = 5
seed = 42

[evaluation]
threshold = 0.5
```

## Required and optional tables

| Table | Required | Purpose |
| --- | --- | --- |
| `[model]` | yes | Classifier settings |
| `[cross_validation]` | yes | Account-grouped outer folds |
| `[evaluation]` | yes | Score cutoff |
| `[features]` | no | Optional feature variant |
| `[imputation]` | no | Missing-value strategy |

## [model]

Only logistic regression is supported as of the current iteration. The model is
built from scikit-learn's `LogisticRegression`.

| Key | Type | Default | Effect |
| --- | --- | --- | --- |
| `kind` | string | `"logistic_regression"` | Classifier kind; only `logistic_regression` is accepted |
| `C` | float | required | Inverse L2 regularization strength |
| `solver` | string | required | Passed to `LogisticRegression` |
| `max_iter` | int | required | Maximum solver iterations |

## [cross_validation]

| Key | Type | Default | Effect |
| --- | --- | --- | --- |
| `folds` | int | required | Number of account-grouped outer folds |
| `seed` | int | required | Shuffle seed |

## [evaluation]

| Key | Type | Default | Effect |
| --- | --- | --- | --- |
| `threshold` | number | required | Between 0 and 1; scores strictly greater are class 1 |

## [features]

| Key | Type | Default | Effect |
| --- | --- | --- | --- |
| `sensor_sample_counts` | bool | `false` | Append eight `<sensor>_count` features |

See [Features → Optional sensor counts](features.md#optional-sensor-counts).

## [imputation]

| Key | Type | Default | Effect |
| --- | --- | --- | --- |
| `method` | `"zero"`, `"median"`, `"kmeans"` | `"zero"` | Missing `sensor_consistency` strategy |
| `candidate_clusters` | int array | `[4, 8, 16]` | `kmeans` only; positive, unique |
| `selection_folds` | int | `3` | `kmeans` only; at least 2 |

Method behavior:

| Method | Pipeline |
| --- | --- |
| `zero` | Standardize `sensor_consistency`, then fill blanks with `0` in scaled space |
| `median` | Standardize, then fill blanks with the training median in scaled space |
| `kmeans` | Standardize; cluster rows on the other scaled features; fill blanks with the cluster's mean consistency |

For `kmeans`, candidates are scored by account-grouped inner CV using average
precision. Ties go to the smaller cluster count. See
[Features → Imputation](features.md#imputation).

## Validation

| Situation | Error |
| --- | --- |
| Missing a required table | `ValueError: Training config requires [model], [cross_validation], and [evaluation]` |
| Unknown key or missing field in a required table | `ValueError: Invalid training config: ...` |
| Unsupported `model.kind` | `ValueError: Unsupported model kind: '...'` |
| `threshold` outside 0..1 | `ValueError: Evaluation threshold must be a number between 0 and 1` |
| `sensor_sample_counts` not bool | `ValueError: Invalid training config: features.sensor_sample_counts must be a boolean` |
| Bad imputation values | `ValueError: imputation.method must be ...` and similar |

Unknown top-level tables (for example `[manifest]` and `description`) are
ignored. Values not covered by the rules above are passed to scikit-learn and
fail when the pipeline is built or fitted.

## Manifest reuse

Every run writes `manifest.toml` with the same tables plus `[manifest]`. Pass it
back as the config to reproduce the run:

```bash
uv run session_risk train sessions_train.csv -c run/manifest.toml -o rerun/
```

The `[manifest]` table records the input hash and artifact paths. It does not
affect training. See [Training → Outputs](training.md#outputs).

## Full example

```toml
[model]
kind = "logistic_regression"
C = 1.0
solver = "lbfgs"
max_iter = 100

[cross_validation]
folds = 5
seed = 42

[evaluation]
threshold = 0.5

[features]
sensor_sample_counts = true

[imputation]
method = "kmeans"
candidate_clusters = [4, 8, 16]
selection_folds = 3
```
