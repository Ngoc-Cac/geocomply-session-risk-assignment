# session-risk

Build and serve a suspicious-session classifier.

- **Train** turns raw session rows into features, preprocesses them, fits a
  classifier, and evaluates on held-out accounts.
- **Serve** loads a frozen, data-only `model.json` and scores new rows using only
  the Python standard library.

Only logistic regression is supported as of the current iteration.

## Quick Reference

| I want to… | Read |
| --- | --- |
| Add the library to a project | [Getting started → Add as a dependency](getting-started.md#add-as-a-dependency) |
| Work on the library | [Getting started → Local setup](getting-started.md#local-setup) |
| Know every TOML key and default | [Configuration](configuration.md) |
| See why my config was rejected | [Configuration → Validation](configuration.md#validation) |
| Reuse a run's `manifest.toml` as config | [Configuration → Manifest reuse](configuration.md#manifest-reuse) |
| Train from a shell | [Training → CLI](training.md#cli) |
| Train from Python | [Training → Python API](training.md#python-api) |
| See what training wrote | [Training → Outputs](training.md#outputs) |
| Understand a feature | [Features](features.md) |
| Check the model input order | [Features → Model input order](features.md#model-input-order) |
| Score one raw row | [Inference → API](inference.md#api) |
| Inspect `model.json` | [Inference → Artifact](inference.md#artifact) |
| Confirm an old artifact still loads | [DEVELOPMENT.md → Compatibility](../DEVELOPMENT.md#compatibility) |

## Public surface

| Module | Exports |
| --- | --- |
| `session_risk.features` | `extract_features` |
| `session_risk.preprocessing` | `build_preprocessor`, `feature_columns`, `cluster_columns` |
| `session_risk.preprocessing.imputation` | `ImputationConfig`, `build_post_imputer`, `KMeansImputer` |
| `session_risk.training.data_models` | `TrainingConfig`, `TrainingResult` |
| `session_risk.training.run` | `run_training` |
| `session_risk.inference` | `load_predictor`, `Predictor` |

`_v1`, `_cli`, and modules whose names start with `_` are internal. Their paths
appear in saved artifacts, so they are kept stable; see
[Compatibility](../DEVELOPMENT.md#compatibility).
