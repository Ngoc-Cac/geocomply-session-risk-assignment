import argparse
from importlib.resources import files
from pathlib import Path

from ._core import run_train

_TEMPLATE = files(__name__).joinpath("report_template.txt").read_text(encoding="utf-8")


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "train",
        help="Train and evaluate the logistic regression baseline"
    )
    parser.add_argument(
        "training_csv",
        type=Path,
        help="Labeled sessions CSV"
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        required=True,
        help="Training settings in TOML"
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        required=True,
        help="New directory for training results"
    )
    parser.set_defaults(handler=run_train)
