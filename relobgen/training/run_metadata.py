"""Run provenance and reproducibility metadata."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping

import jax

from relobgen.configs.training import MARKETGPT, TrainConfig


def _file_records(paths) -> list[dict[str, Any]]:
    records = []
    for value in paths:
        path = Path(value)
        stat = path.stat()
        records.append(
            {
                "path": str(path),
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    return records


def _dataset_metadata(dataset, args) -> dict[str, Any]:
    provenance = getattr(dataset, "preprocessing_provenance", None)
    metadata = {
        "book_representation": args.book_representation,
        "stored_book_width": getattr(args, "stored_book_width", None),
        "book_depth": getattr(args, "book_depth", None),
        "observed_stored_book_width": getattr(
            getattr(dataset, "dataset_train", None),
            "observed_stored_book_width",
            None,
        ),
        "observed_prepared_book_width": getattr(dataset, "d_book", None),
        "train_date_from": args.train_date_from,
        "train_date_to": args.train_date_to,
        "train_days": args.train_days,
        "val_date_from": args.val_date_from,
        "val_date_to": args.val_date_to,
        "val_days": args.val_days,
        "train_files": _file_records(dataset.train_files),
        "validation_files": _file_records(dataset.val_files),
        "train_book_files": _file_records(dataset.train_book_files or []),
        "validation_book_files": _file_records(dataset.val_book_files or []),
        "dataset_stage": (
            provenance.dataset_stage if provenance is not None else None
        ),
        "message_preprocessing": (
            provenance.message_preprocessing if provenance is not None else None
        ),
    }
    return metadata


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_metadata(
    repo_root: Path,
    output_dir: Path,
    *,
    patch_name: str = "git_diff.patch",
) -> dict[str, Any]:
    """Read Git provenance without mutating the container's global config."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lobs5-git-config-") as config_dir:
        config_path = Path(config_dir) / "config"
        config_path.write_text(
            f"[safe]\n\tdirectory = {repo_root}\n",
            encoding="utf-8",
        )
        git_env = os.environ.copy()
        git_env["GIT_CONFIG_GLOBAL"] = str(config_path)

        def git(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", *args],
                cwd=repo_root,
                check=False,
                capture_output=True,
                text=True,
                env=git_env,
            )

        sha_result = git("rev-parse", "HEAD")
        status_result = git("status", "--porcelain")
        sha = sha_result.stdout.strip() if sha_result.returncode == 0 else None
        dirty = (
            bool(status_result.stdout.strip())
            if status_result.returncode == 0
            else None
        )
        patch_path = None
        if dirty:
            diff_result = git("diff", "--binary", "HEAD")
            if diff_result.returncode == 0:
                patch_path = output_dir / patch_name
                patch_path.write_text(diff_result.stdout, encoding="utf-8")
            print(
                "[!] Training started from a dirty Git worktree; "
                "the tracked diff was saved with the run metadata.",
                flush=True,
            )
    return {
        "commit_sha": sha,
        "dirty": dirty,
        "tracked_diff_path": str(patch_path) if patch_path is not None else None,
        "rev_parse_error": sha_result.stderr.strip() or None,
        "status_error": status_result.stderr.strip() or None,
    }


def write_json(path: Path, value: Mapping[str, Any], *, overwrite: bool = True) -> None:
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _model_metadata(config: TrainConfig, args, *, vocab_size: int) -> dict[str, Any]:
    if config.model.architecture == MARKETGPT:
        return {
            "architecture": MARKETGPT,
            "d_model": args.d_model,
            "vocab_size": vocab_size,
            "msg_seq_len": args.msg_seq_len,
            "objective": "next_token_all_positions",
        }
    return {
        "ssm_size_base": args.ssm_size_base,
        "d_model": args.d_model,
        "vocab_size": vocab_size,
        "msg_seq_len": args.msg_seq_len,
        "objective": "one_masked_prediction_target_per_sample",
    }


def collect_run_metadata(
    dataset,
    args,
    output_dir: Path,
    *,
    git_patch_name: str = "git_diff.patch",
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    config = getattr(args, "resolved_config", None)
    if not isinstance(config, TrainConfig):
        raise TypeError("run metadata requires the resolved TrainConfig")
    return {
        "git": git_metadata(repo_root, output_dir, patch_name=git_patch_name),
        "dataset": _dataset_metadata(dataset, args),
        "training_config": config.to_dict(),
        "model": _model_metadata(config, args, vocab_size=int(dataset.d_output)),
        "training": {
            "global_batch_size": args.bsz,
            "num_devices": args.num_devices,
            "max_train_samples": args.max_train_samples,
            "warmup_ratio": args.warmup_ratio,
            "lr_min": args.lr_min,
            "validate_every_train_samples": args.validate_every_train_samples,
            "checkpoint_every_train_samples": args.checkpoint_every_train_samples,
        },
        "seeds": {
            "run_seed": args.run_seed,
            "model_seed": args.model_seed,
            "training_seed": args.training_seed,
            "first_epoch_seed": args.first_epoch_seed,
            "validation_subset_seed": args.validation_subset_seed,
        },
        "software": {
            "python": platform.python_version(),
            "jax": _package_version("jax"),
            "flax": _package_version("flax"),
            "optax": _package_version("optax"),
            "orbax-checkpoint": _package_version("orbax-checkpoint"),
        },
        "devices": [
            {
                "id": int(device.id),
                "platform": device.platform,
                "device_kind": device.device_kind,
            }
            for device in jax.local_devices()
        ],
    }
