"""CLI for schema-versioned LOBS5 training."""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import shlex
import sys
from typing import Any, Sequence

from relobgen.configs.training import TrainConfig


def str2bool(value):
    """Parse common command-line boolean spellings."""
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("yes", "true", "t", "y", "1"):
        return True
    if lowered in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _add_override(
    parser: argparse.ArgumentParser, section: str, field: str, **kwargs: Any
) -> None:
    parser.add_argument(
        f"--{section}-{field.replace('_', '-')}",
        dest=f"{section}_{field}",
        default=None,
        **kwargs,
    )


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="Train the LOBS5 model.")
    parser.add_argument(
        "--config", required=True, help="Strict YAML training configuration."
    )
    _add_override(parser, "runtime", "num_devices", type=int)
    _add_override(parser, "runtime", "run_seed", type=int)
    _add_override(parser, "runtime", "log_every_steps", type=int)
    _add_override(parser, "runtime", "profile_stages", type=str2bool)
    _add_override(parser, "wandb", "enabled", type=str2bool)
    _add_override(parser, "wandb", "project")
    _add_override(parser, "wandb", "entity")
    _add_override(parser, "wandb", "directory", type=Path)
    _add_override(parser, "checkpoint", "directory", type=Path)
    _add_override(parser, "checkpoint", "resume_from", type=Path)
    _add_override(parser, "checkpoint", "resume_step", type=int)
    return parser


def _load_config(path: str, parser: argparse.ArgumentParser) -> TrainConfig:
    try:
        import yaml
    except ModuleNotFoundError:
        parser.error("PyYAML is required to use --config")
    try:
        with Path(path).open(encoding="utf-8") as file:
            raw = yaml.safe_load(file)
        if not isinstance(raw, dict):
            raise ValueError("YAML config must be a mapping at the top level")
        return TrainConfig.from_mapping(raw)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = build_parser()
    parsed = parser.parse_args(argv)
    config = _load_config(parsed.config, parser)
    runtime = config.runtime
    wandb = config.wandb
    checkpoint = config.checkpoint
    for section_name, section in (
        ("runtime", runtime),
        ("wandb", wandb),
        ("checkpoint", checkpoint),
    ):
        changes = {
            field.name: getattr(parsed, f"{section_name}_{field.name}")
            for field in __import__("dataclasses").fields(section)
            if hasattr(parsed, f"{section_name}_{field.name}")
            and getattr(parsed, f"{section_name}_{field.name}") is not None
        }
        if changes:
            updated = replace(section, **changes)
            if section_name == "runtime":
                runtime = updated
            elif section_name == "wandb":
                wandb = updated
            else:
                checkpoint = updated
    config = config.with_overrides(runtime=runtime, wandb=wandb, checkpoint=checkpoint)
    config.validate()
    return config


def _set_torch_spawn_start_method() -> None:
    import torch

    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass


def _resolve_num_devices(config: TrainConfig) -> TrainConfig:
    import jax

    count = jax.local_device_count()
    requested = config.runtime.num_devices or count
    if requested != count:
        raise ValueError("runtime.num_devices must match jax.local_device_count()")
    if config.training.bsz % requested:
        raise ValueError("training.bsz must be divisible by runtime.num_devices")
    return config.with_overrides(runtime=replace(config.runtime, num_devices=requested))


def run_command(config: TrainConfig, *, command: str = "") -> int:
    del command
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("WANDB_DIR", str(config.wandb.directory))
    if not config.wandb.enabled:
        os.environ.setdefault("WANDB_MODE", "offline")
    _set_torch_spawn_start_method()
    config = _resolve_num_devices(config)
    from relobgen.training.train import train

    train(config)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_command(parse_args(argv), command=_shell_command(argv))


def _shell_command(argv: Sequence[str] | None = None) -> str:
    values = sys.argv[1:] if argv is None else argv
    return " ".join(
        shlex.quote(str(value))
        for value in [sys.executable, "-m", "relobgen.cli.train", *values]
    )


if __name__ == "__main__":
    raise SystemExit(main())
