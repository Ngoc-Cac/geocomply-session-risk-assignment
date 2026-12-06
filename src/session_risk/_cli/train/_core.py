import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from session_risk.training.data_models import TrainingConfig
from session_risk.training.run import run_training

_TEMPLATE = files(__name__).joinpath("report_template.txt").read_text(encoding="utf-8")
_FOLD_SUMMARY_KEYS = ("fold", "sessions", "accounts", "positives", "ap")
_POSITIVE_CLASS_METRIC_KEYS = ("precision", "recall", "f1-score")


def _print_metrics(metrics: dict) -> None:
    overall = metrics["overall"]
    report = overall["classification_report"]
    labels = ["0", "1"]

    by_fold = pd.DataFrame(
        [
            {
                **{key: fold[key] for key in _FOLD_SUMMARY_KEYS},
                **{
                    key: fold["classification_report"]["1"][key]
                    for key in _POSITIVE_CLASS_METRIC_KEYS
                },
            }
            for fold in metrics["folds"]
        ]
    ).set_index("fold")
    by_class = pd.DataFrame.from_dict(
        {key: report[key] for key in [*labels, "weighted avg"]},
        orient="index",
    ).astype({"support": int})

    matrix = pd.DataFrame(
        overall["confusion_matrix"],
        index=pd.Index(labels, name="Actual"),
        columns=pd.Index(labels, name="Predicted"),
    )
    print(
        _TEMPLATE.format(
            cutoff=metrics["threshold"],
            fold_table=by_fold.round(4).to_string(na_rep="N/A"),
            mean_fold_ap=metrics["mean_fold_ap"],
            pooled_ap=overall["ap"],
            accuracy=report["accuracy"],
            class_table=by_class.round(4).to_string(),
            confusion_matrix=matrix.to_string(),
        ),
        end="",
    )


def _write_manifest(
    directory: Path,
    config: TrainingConfig,
    data_hash: str,
    artifact_paths: dict[str, str],
) -> None:
    sections = asdict(config)
    sections["model"] = {"kind": config.model.kind, **sections["model"]}
    sections["manifest"] = {
        "training_csv_sha256": data_hash,
        **artifact_paths,
    }
    tables = []
    for name, values in sections.items():
        entries = [
            f"{key} = {json.dumps(value, allow_nan=False)}"
            for key, value in values.items()
        ]
        tables.append("\n".join([f"[{name}]", *entries]))
    (directory / "manifest.toml").write_text(
        "\n\n".join(tables) + "\n", encoding="utf-8"
    )


def run_train(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    config = TrainingConfig.load_config(args.config)
    source = args.training_csv.read_bytes()
    sessions = pd.read_csv(BytesIO(source), dtype=str, keep_default_na=False)
    result = run_training(sessions, config)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".training-", dir=output_dir.parent) as staging_dir:
        staging = Path(staging_dir)
        artifact_paths = result.save(staging)
        _write_manifest(staging, config, sha256(source).hexdigest(), artifact_paths)
        staging.rename(output_dir)

    _print_metrics(result.metrics)
    print(
        f"\nSaved checkpoint, serving model, predictions, metrics, and manifest to {output_dir}"
    )
