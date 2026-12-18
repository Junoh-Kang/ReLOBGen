"""Train a frozen-backbone reference-selection head from a strict YAML file."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import sys
from typing import Optional, Sequence

from relobgen.reference_selection.config import ReferenceSelectionTrainingConfig


def build_parser(prog: Optional[str] = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Train the frozen-backbone reference-selection head.",
    )
    parser.add_argument("--config", type=Path, required=True, help="strict YAML config")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> ReferenceSelectionTrainingConfig:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        import yaml

        with args.config.open(encoding="utf-8") as file:
            raw = yaml.safe_load(file)
        return ReferenceSelectionTrainingConfig.from_mapping(raw)
    except ModuleNotFoundError:
        parser.error("PyYAML is required to use --config")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


def run_command(config: ReferenceSelectionTrainingConfig, *, command: str = "") -> int:
    del command
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("WANDB_DIR", str(config.wandb.directory))
    if not config.wandb.enabled:
        os.environ.setdefault("WANDB_MODE", "offline")
    from relobgen.reference_selection.training import train_reference_selection_head

    train_reference_selection_head(config)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_command(parse_args(argv), command=_shell_command(argv))


def _shell_command(argv: Optional[Sequence[str]] = None) -> str:
    values = sys.argv[1:] if argv is None else argv
    return " ".join(
        shlex.quote(str(value))
        for value in [sys.executable, "-m", "relobgen.cli.train_reference_head", *values]
    )


if __name__ == "__main__":
    raise SystemExit(main())
