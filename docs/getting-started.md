# Getting started

Python 3.14+ and [uv](https://docs.astral.sh/uv/).

## Add as a dependency

Install it from the Git repository and pin a tag or commit:

```bash
uv add "session-risk @ git+https://github.com/Ngoc-Cac/geocomply-session-risk-assignment.git@v0.1.1"
```

## Local setup

```bash
git clone https://github.com/Ngoc-Cac/geocomply-session-risk-assignment.git
cd geocomply-session-risk-assignment
uv sync
```

## Train

Write a config (see [Configuration](configuration.md)):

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

Run:

```bash
uv run session_risk train sessions_train.csv --config train.toml --output-dir run/
```

The output directory must not exist. The command prints held-out metrics and
writes:

```
run/
  checkpoint/model.joblib
  model.json
  predictions.csv
  metrics.json
  manifest.toml
```

See [Training → Outputs](training.md#outputs).

## Score one row

```python
from session_risk.inference import load_predictor

predictor = load_predictor("run/model.json")
score = predictor.predict({
    "handshake_ms": "3",
    "step_ratio": "0.001",
    "sensor_consistency": "",
    "retry_count": "2",
    "sensor_payload": '{"gyro":{"var":0.5}}',
    "granted_permissions": "camera;wifi",
    "event_ts": "2026-09-06T00:55:00Z",
})
```

`score` is a logit. The probability of a suspicious session is
`1 / (1 + exp(-score))`. See [Inference](inference.md).
