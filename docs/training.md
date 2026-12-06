# Training

Train evaluates a classifier on held-out accounts, refits it on all sessions, and
writes the run artifacts. Only logistic regression is supported as of the current
iteration.

## CLI

```
session_risk train TRAINING_CSV --config CONFIG --output-dir DIR
```

| Argument | Required | Meaning |
| --- | --- | --- |
| `TRAINING_CSV` | yes | Labelled sessions CSV |
| `--config`, `-c` | yes | Training TOML or a run's `manifest.toml` |
| `--output-dir`, `-o` | yes | New directory; must not exist |

The command:

1. Reads the CSV as strings, preserving empty values.
2. Loads and validates the config.
3. Runs account-grouped evaluation, then fits the final model.
4. Writes artifacts to a staging directory and renames it into place.
5. Prints fold and pooled metrics.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `2` | Argument error, existing output directory, invalid config or data, or OS error |

Errors are printed as `session_risk: <message>`.

### Example

```bash
uv run session_risk train sessions_train.csv -c train.toml -o artifacts/baseline
```

See [Outputs](#outputs) for the files it writes.

## Python API

### run_training

```
run_training(sessions: DataFrame, config: TrainingConfig) -> TrainingResult
```

`sessions` must contain `session_id`, `account_id`, `label`, and the raw columns
listed in [Features → Required raw columns](features.md#required-raw-columns).
`label` must be numeric and contain both `0` and `1`; otherwise `run_training`
raises `ValueError`.

Pipeline steps:

```
features → preprocessing → [imputer] → classifier
```

`imputer` is present only for `imputation.method = "kmeans"`.

Evaluation:

- Outer folds are `StratifiedGroupKFold`, grouped by `account_id`, stratified by
  `label`, using `cross_validation.folds` and `seed`.
- Each row is scored by the fold model that did not train on its account.
- The final model is refit on all sessions.

For `kmeans`, the cluster count is selected inside each fit using
account-grouped inner folds and average precision. See
[Configuration → imputation](configuration.md#imputation).

### TrainingConfig

```
TrainingConfig.load_config(path: Path) -> TrainingConfig
```

Accepts a training TOML or a run's `manifest.toml`. See
[Configuration](configuration.md).

### TrainingResult

| Member | Meaning |
| --- | --- |
| `model` | Fitted scikit-learn `Pipeline` |
| `predictions` | Held-out predictions, one row per session |
| `metrics` | Evaluation summary |

| Method | Effect |
| --- | --- |
| `save(output_dir)` | Writes `checkpoint/model.joblib`, `model.json`, `predictions.csv`, and `metrics.json`; returns relative paths. Does not write `manifest.toml`. |
| `load_checkpoint(output_dir)` | Loads the fitted pipeline with `joblib`. Trusted runs only. |
| `load(output_dir)` | Loads predictions, metrics, and the checkpoint. |

`load_checkpoint` also accepts a legacy `output_dir/model.joblib`.

### Determinism

`seed` controls fold shuffling and KMeans. Repeating a run with the same data,
config, library versions, and hardware produces the same splits and scores.

## Outputs

The CLI writes:

```
run/
  checkpoint/model.joblib
  model.json
  predictions.csv
  metrics.json
  manifest.toml
```

`TrainingResult.save` writes the first four; the CLI adds `manifest.toml`.

### checkpoint/model.joblib

The fitted scikit-learn `Pipeline`, saved with `joblib`. It references project
code by module path, so load it with the same Python and dependency versions
(`uv.lock`). Treat it as trusted input. See
[DEVELOPMENT.md → Compatibility](../DEVELOPMENT.md#compatibility).

### model.json

The frozen serving artifact. See [Inference → Artifact](inference.md#artifact).

### predictions.csv

Held-out predictions in input row order. Each row was scored by a model that did
not train on its account.

| Column | Meaning |
| --- | --- |
| `session_id` | Session id |
| `account_id` | Account id |
| `event_ts` | Session timestamp |
| `label` | Ground-truth label |
| `fold` | Outer fold, `1..folds` |
| `score` | Predicted probability of class 1 |

### metrics.json

```json
{
  "threshold": 0.5,
  "folds": [],
  "mean_fold_ap": 0.91,
  "overall": {},
  "imputation": {}
}
```

| Field | Meaning |
| --- | --- |
| `threshold` | Score cutoff used for labels |
| `folds` | One entry per outer fold |
| `mean_fold_ap` | Mean fold average precision; folds without positives are skipped |
| `overall` | Pooled metrics across all held-out rows |
| `imputation` | Per-fold imputation diagnostics (cluster selection and reconstruction) |

Each fold entry also has a `fold` number. Fold and overall entries contain
`sessions`, `accounts`, `positives`, `ap`, `confusion_matrix`, and
`classification_report`. `ap` is `null` when a fold has no positives.

`metrics.json` does not repeat the config or the input hash; those live in
`manifest.toml`.

### manifest.toml

The config tables plus a `[manifest]` table:

| Key | Meaning |
| --- | --- |
| `training_csv_sha256` | SHA-256 of the input CSV |
| `model` | Checkpoint path, relative to the run |
| `serving_model` | `model.json` |
| `predictions` | `predictions.csv` |
| `metrics` | `metrics.json` |

`manifest.toml` is a valid `--config` input; see
[Configuration → Manifest reuse](configuration.md#manifest-reuse).
