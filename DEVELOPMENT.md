# Development

## Setup

```bash
git clone https://github.com/Ngoc-Cac/geocomply-session-risk-assignment.git
cd geocomply-session-risk-assignment
uv sync
```

Python `>=3.14`. Runtime dependencies are pinned in `uv.lock`.

## Checks

```bash
uv run pytest tests -q
uv run ruff check src tests
uv run ty check src/session_risk
```

## Release

On `main`, run:

```bash
./scripts/release.sh patch
```

`scripts/release.sh major|minor|patch` bumps the version in `pyproject.toml`,
commits, and creates an annotated `vX.Y.Z` tag. It requires a clean tree,
including untracked files. Push both explicitly:

```bash
git push --follow-tags origin main
```

## Compatibility

There are three separate compatibility concerns in this library.

### Package version

`pyproject.toml` holds the released version; currently `0.1.1`.

### Serving format

`model.json` carries its own integer `format_version`, independent of the package
version.

- `1` is implemented in `session_risk.inference._v1`.
- v1 is frozen; behavior changes require `2` and a new `_v2` module.
- The v1 loader uses only the standard library, so artifacts do not depend on
  scikit-learn, pandas, numpy, or joblib versions.

See [Inference → Artifact](docs/inference.md#artifact).

### Checkpoints

Additionally, the training CLI also pickles the entire model pipeline
`checkpoint/model.joblib`, in case one wants to resume it. **This pickled
pipeline is neither frozen nor cross-version compatible.**

- Load it only with a compatible Python and dependency set (`uv.lock`).
- It references project functions by module path, including
  `session_risk.features.extract.extract_features` and
  `session_risk.preprocessing._step_ratio._log_step_ratio`. Keep those paths
  importable.
- `TrainingResult.load_checkpoint` falls back to `output_dir/model.joblib` for
  older runs.
- Treat checkpoints as trusted input.

See [Training → Outputs](docs/training.md#outputs).
