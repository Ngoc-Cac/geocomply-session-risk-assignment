# Session risk

```mermaid
flowchart TD
    subgraph session-risk Library
        train["Labeled training CSV"] --> features["Extract and preprocess nine core features"]
        features --> evaluation["Evaluate on held-out accounts"]
        evaluation --> artifact["Export model.json"]
    end

    subgraph Replayer
      stream["Unlabeled replay CSV"] --> replay["CSV replayer"]
    end

    subgraph Serving["Scoring API"]
        replay -->|"POST /sessions"| api["FastAPI scorer"]
        api --> database["PostgreSQL: scores and unscored records"]
    end

    artifact -->|"Bundled with the demo; loaded at startup"| api
```

## Quickstart

### Prerequisites

- Git to clone the repository, and Make to run the targets below.
- Docker with Compose to run the demo. Its containers provide Python 3.14 and
  PostgreSQL 18.
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for local
  library setup, notebooks, and the optional demo dashboard. The demo itself
  does not require host `uv`.

### For the Demo Stack

```sh
git clone https://github.com/Ngoc-Cac/geocomply-session-risk-assignment.git
cd geocomply-session-risk-assignment
make demo
```

`make demo` starts the stack and runs one replay. With an empty database,
it will be populated with **4,430 stored sessions: 4,422 scored and 8 unscored**.
The stack stays running so you can
[inspect the results](demo_api/README.md#4-watch-the-results).
The [demo README](demo_api/README.md#quickstart) covers configuration and shutdown.

### For the library

From the repository root, set up the local library environment with:

```sh
make library-setup
```

See the [library documentation](docs/index.md) for installation and usage notes.

## The developed model

For this assignment, I chose to develop the training utilities as a library,
managed with `uv`. The library is designed with the following intentions:
- It hosts and provides several model utilities and preprocessor, adapted
  directly to the given training data.
- It provides a way to checkpoint models, as well as freezing them for
  downstream deployment.
- The choice of a library was so that we can have more freedom over how the
  solution can be iteratively improved over time, while still allowing for easy
  rollback when necessary.

For more details on the development workflows, please check out
[DEVELOPMENT.md](DEVELOPMENT.md).

### The features chosen for this first "release"

For this first release, I chose the following nine features:

| Column | How it is used internally | How it is derived |
| --- | --- | --- |
| `handshake_ms` | Log-scaled and standardized | - |
| `step_ratio` | Log-scaled and standardized | - |
| `sensor_consistency` | Standardized and imputed for missing values | - |
| `retry_count` | Standardized | - |
| `sensor_avg_var` | Standardized | The mean of variance over all sensors in `sensor_payload` |
| `sensor_count` | Standardized | Counts of sensor types `sensor_payload` |
| `permission_count` | Standardized | Counts of unique permission types in `granted_permissions` for a session |
| `utc_hour_cos` | Standardized | The cosine component of the UTC hour values, extracted from `event_ts` |
| `utc_hour_sin` | Standardized | The sine component of the UTC hour values, extracted from `event_ts` |

This was primarily influenced by my initial exploratory analysis, where these
nine features were found to have high correlation w.r.t. the `label` target.

More about these findings can be found in [`notebooks/eda.ipynb`](notebooks/eda.ipynb).

### How the baseline model performed (and other methods too)

I evaluated logistic regression on five account-grouped folds because replay
contains unseen accounts. Mean average precision was **0.918**. At the 0.5
cutoff, the model caught **529 of 646** flagged sessions with **67 false positives**.

![Baseline on held-out accounts: confusion matrix with 0.46% false positives and 81.89% recall, precision–recall curve with 0.917 AP, and ROC curve with 0.988 AUC.](asset/figures/baseline-evaluation.png)

I also experimented briefly with two classifiers, namely scikit-learn's
Histogram-based gradient boosting, and KNN algorithms. However, the results
showed almost no significant differences.

Apart from the model investigation itself, an experimentation was also done on
the other features I have left out of the baseline, including device specs,
different derivation of the raw sensor payload, as well as software specs. Once
again, this experiment concludes that these new features did not bring a
significant improvement to the existing baseline.

The experiments can be foound at
[Baseline evaluation](notebooks/logistic_baseline.ipynb),
[Experiments](notebooks/miscellaneous_experiments.ipynb),
[Replay data check](notebooks/replay_data_check.ipynb).

## The pipeline

After evaluation, training refits on all labeled sessions and exports a
versioned, data-only `model.json`. The demo bundles that artifact and scores
to avoid loading a scikit-learn checkpoint.
See [training outputs](docs/training.md#outputs) for the artifact details.

### Scoring API

Any HTTP client can send one session or a batch to `POST /sessions`. The API
scores each session with the bundled model and writes the score and verdict, or
the reason it could not score the session, to PostgreSQL.

Writes are idempotent by `session_id`. Sessions that pass request validation but
have unusable model inputs go into the unscored table. If the model cannot load,
the API does not start.

```mermaid
flowchart LR
    client["HTTP client"]

    subgraph stack["Scoring API stack"]
        api["FastAPI scoring service"]
        model["Bundled baseline.json"]
        db[("PostgreSQL")]
        model -->|"Load at startup"| api
        api -->|"Write scores or scoring errors"| db
    end

    client -->|"POST /sessions"| api
```

I chose a plain HTTP service to keep the demo simple. The biggest issue is that
the client waits for scoring and storage before it gets a response.

For more information regarding this API service, please refer to
[`demo_api/README.md`](demo_api/README).

### Replayer

The replayer reads `stream_sessions.csv` and sends sessions to the scoring API.
It uses `event_ts` to pace requests, or skips the timing delay in `no_wait` mode.

Each request, whether it contains one session or a batch, runs in an async
task. The replayer allows four requests in flight by default, configurable up
to 16. If the scoring API slows down, the replayer waits for a slot before
sending more, even in `no_wait` mode.

```mermaid
flowchart LR
    client["HTTP client"]

    subgraph replay_service["Replayer service"]
        control["Replay control: /replay"]
        csv["stream_sessions.csv"]
        scheduler["Read and pace rows or batches"]
        dispatch["Send requests concurrently"]
        control -->|"Start, pause, or resume"| scheduler
        scheduler --> dispatch
    end

    api["Scoring API"]
    client --> control
    csv --> scheduler
    dispatch -->|"POST /sessions"| api
```

## Limitations and future work

### Model and data

- **Unexpected missing or malformed inputs.** The baseline handles missing
  values in `sensor_consistency`, but expects its other required inputs to be
  present and valid. If a session passes request validation but can't be scored,
  the API simply stores the payload and the reason it was left unscored.
- **Feature analysis.** Pearson correlation can miss nonlinear effects and
  interactions. I would re-investigate the left-out features before ruling out
  inputs based on the correlation analysis alone.
- **Account history.** The repository has not investigated lag features that
  could be derived per account. With more time, I would investigate and measure
  label autocorrelation at different session lags to see whether suspicious
  activity clusters. For the model, features such as the time since the previous
  session and verdicts/labels of the last *N* sessions for an account could
  also provide useful signals.
- **Alternative classifiers.** Finally, I would want to compare a small MLP or
  XGBoost with logistic regression on the same account-grouped folds to see
  whether modeling interactions improves held-out performance.

### Operating the service

- **Training automation.** Once the training workflow is settled,
  reproducible runs could be made automated, using a tool like MLflow to track
  configurations, metrics, and artifacts for model releases.
- **Operational alerts**. The designed pipeline should also alert on service
  outages, rising unscored rates, etc.
- **Scaling if needed.** The demo hasn't been load-tested. I would measure
  throughput and latency, and redesign the architecture as needed. On high
  demand, requests can be distributed across multiple API instances, using
  Kubernetes. Additionally, if the benefits justify the complexity,
  [Celery](https://github.com/celery/celery) could queue scoring jobs so clients
  don’t have to wait for a prediction.
- **Authentication and data access.** Before production, API authentication and
  restricting database access are a **must**. If multiple tenants from different
  organisation uses the service, tenant-scoped authorization in the API service
  could also be considered for more appropriate management.
