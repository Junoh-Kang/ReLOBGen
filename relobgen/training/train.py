"""Sample-budget training loop for the LOBS5 predictor."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from argparse import Namespace
from typing import Any, Mapping

from flax import jax_utils
import jax
from jax import random
import numpy as np
import wandb

from relobgen.data.dataloading import (
    create_lobster_prediction_dataset,
    create_lobster_train_loader,
)
from relobgen.data.lobster_dataset import LOBSTER_Dataset
from relobgen.data.selection import build_target_subset_manifest
from relobgen.evaluation.teacher_forced import (
    aggregate_validation_losses,
    evaluate_validation_targets,
)
from relobgen.checkpointing import ExactResumeState, save_training_checkpoint
from relobgen.training.init_train import (
    init_train_state,
    load_checkpoint,
    runtime_args_from_train_config,
)
from relobgen.training.progress import TrainingProgress
from relobgen.training.run_metadata import collect_run_metadata, write_json
from relobgen.training.train_helpers import (
    eval_step,
    prep_batch,
    set_optimizer_learning_rates,
    train_step,
    warmup_cosine_learning_rate,
)
from relobgen.configs.training import MARKETGPT, TrainConfig


_WANDB_TRAINING_METRIC_NAMES = {
    "train/nll_window_mean": "overall/train_nll",
    "train/samples_per_second": "runtime/samples_per_second",
    "train/loader_wait_fraction": "runtime/loader_wait_fraction",
    "train/wall_samples_per_second": "runtime/wall_samples_per_second",
}


class _MetricWindow:
    """Sample-weighted train metric accumulator between log events."""

    def __init__(
        self,
        *,
        weighted_nll: float = 0.0,
        samples: int = 0,
        steps: int = 0,
        training_seconds: float = 0.0,
        loader_wait_seconds: float = 0.0,
        batch_wall_seconds: float = 0.0,
        profiled_steps: int = 0,
        host_preparation_seconds: float = 0.0,
        transfer_seconds: float = 0.0,
        device_step_seconds: float = 0.0,
        messages_per_sample: int = 500,
    ) -> None:
        self.weighted_nll = float(weighted_nll)
        self.samples = int(samples)
        self.steps = int(steps)
        self.training_seconds = float(training_seconds)
        self.loader_wait_seconds = float(loader_wait_seconds)
        self.batch_wall_seconds = float(batch_wall_seconds)
        self.profiled_steps = int(profiled_steps)
        self.host_preparation_seconds = float(host_preparation_seconds)
        self.transfer_seconds = float(transfer_seconds)
        self.device_step_seconds = float(device_step_seconds)
        self.messages_per_sample = int(messages_per_sample)

    def add(
        self,
        *,
        nll: float,
        samples: int,
        training_seconds: float,
        loader_wait_seconds: float = 0.0,
        batch_wall_seconds: float | None = None,
        host_preparation_seconds: float | None = None,
        transfer_seconds: float | None = None,
        device_step_seconds: float | None = None,
    ) -> None:
        self.weighted_nll += float(nll) * int(samples)
        self.samples += int(samples)
        self.steps += 1
        self.training_seconds += float(training_seconds)
        self.loader_wait_seconds += float(loader_wait_seconds)
        self.batch_wall_seconds += float(
            training_seconds + loader_wait_seconds
            if batch_wall_seconds is None
            else batch_wall_seconds
        )
        profile_values = (
            host_preparation_seconds,
            transfer_seconds,
            device_step_seconds,
        )
        if any(value is not None for value in profile_values):
            if not all(value is not None for value in profile_values):
                raise ValueError("all detailed training stage timings must be provided")
            self.profiled_steps += 1
            self.host_preparation_seconds += float(host_preparation_seconds)
            self.transfer_seconds += float(transfer_seconds)
            self.device_step_seconds += float(device_step_seconds)

    def metrics(self) -> dict[str, float]:
        if self.samples <= 0 or self.steps <= 0:
            raise ValueError("cannot log an empty training metric window")
        safe_seconds = max(self.training_seconds, np.finfo(np.float64).eps)
        safe_wall_seconds = max(
            self.batch_wall_seconds,
            np.finfo(np.float64).eps,
        )
        metrics = {
            "train/nll_window_mean": self.weighted_nll / self.samples,
            "train/samples_per_second": self.samples / safe_seconds,
            "train/messages_per_second": (
                self.samples * self.messages_per_sample / safe_seconds
            ),
            "train/step_time_seconds": self.training_seconds / self.steps,
            "train/loader_wait_time_seconds": self.loader_wait_seconds / self.steps,
            "train/batch_wall_time_seconds": self.batch_wall_seconds / self.steps,
            "train/loader_wait_fraction": (
                self.loader_wait_seconds / safe_wall_seconds
            ),
            "train/wall_samples_per_second": self.samples / safe_wall_seconds,
        }
        if self.profiled_steps:
            metrics.update(
                {
                    "profile/host_preparation_time_seconds": (
                        self.host_preparation_seconds / self.profiled_steps
                    ),
                    "profile/transfer_time_seconds": (
                        self.transfer_seconds / self.profiled_steps
                    ),
                    "profile/device_step_time_seconds": (
                        self.device_step_seconds / self.profiled_steps
                    ),
                }
            )
        return metrics

    def state_dict(self) -> dict[str, float | int]:
        return {
            "weighted_nll": self.weighted_nll,
            "samples": self.samples,
            "steps": self.steps,
            "training_seconds": self.training_seconds,
            "loader_wait_seconds": self.loader_wait_seconds,
            "batch_wall_seconds": self.batch_wall_seconds,
            "profiled_steps": self.profiled_steps,
            "host_preparation_seconds": self.host_preparation_seconds,
            "transfer_seconds": self.transfer_seconds,
            "device_step_seconds": self.device_step_seconds,
            "messages_per_sample": self.messages_per_sample,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "_MetricWindow":
        return cls(**state)

    def clear(self) -> None:
        self.weighted_nll = 0.0
        self.samples = 0
        self.steps = 0
        self.training_seconds = 0.0
        self.loader_wait_seconds = 0.0
        self.batch_wall_seconds = 0.0
        self.profiled_steps = 0
        self.host_preparation_seconds = 0.0
        self.transfer_seconds = 0.0
        self.device_step_seconds = 0.0


def _block_until_ready(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        block_until_ready = getattr(leaf, "block_until_ready", None)
        if block_until_ready is not None:
            block_until_ready()


def _args_dict(args) -> dict[str, Any]:
    if hasattr(args, "resolved_config"):
        return args.resolved_config.to_dict()
    try:
        values = dict(vars(args))
    except TypeError:
        values = dict(args)
    return values


def _derive_seed(run_seed: int, namespace: str, index: int = 0) -> int:
    payload = f"{int(run_seed)}:{namespace}:{int(index)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1)


def _epoch_seed(args, epoch_index: int) -> int:
    return _derive_seed(args.run_seed, "training-epoch", epoch_index)


def _runtime_args(config: TrainConfig) -> Namespace:
    """Temporary adapter for model kernels; persisted config stays nested."""
    values = vars(runtime_args_from_train_config(config)).copy()
    values.update(
        {
            **config.wandb.__dict__,
            **config.checkpoint.__dict__,
            "USE_WANDB": config.wandb.enabled,
            "wandb_project": config.wandb.project,
            "wandb_entity": config.wandb.entity,
            "wandb_dir": config.wandb.directory,
            "checkpoint_dir": config.checkpoint.directory,
            "restore": config.checkpoint.resume_from,
            "restore_step": config.checkpoint.resume_step,
            "profile_training_stages": config.runtime.profile_stages,
            "log_every_n_steps": config.runtime.log_every_steps,
            "resolved_config": config,
        }
    )
    return Namespace(**values)


def _configure_wandb_metrics() -> None:
    if not hasattr(wandb, "define_metric"):
        return
    wandb.define_metric("train_samples_seen", hidden=True)
    for section in (
        "overall",
        "fields",
        "add",
        "cancel",
        "delete",
        "execute",
        "runtime",
    ):
        wandb.define_metric(f"{section}/*", step_metric="train_samples_seen")


def _progress_metrics(progress: TrainingProgress) -> dict[str, int]:
    return {
        "train_samples_seen": progress.train_samples_seen,
    }


def _wandb_nll_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Project canonical validation metrics into the W&B dashboard taxonomy."""
    payload: dict[str, Any] = {}
    for key, value in metrics.items():
        if key == "val/nll":
            payload["overall/val_nll"] = value
        elif key == "val/invalid_probability_mass":
            payload["overall/invalid_probability_mass"] = value
        elif key.startswith("val/field/") and key.endswith("/nll"):
            field = key.removeprefix("val/field/").removesuffix("/nll")
            if "/" not in field:
                payload[f"fields/{field}/val_nll"] = value
        elif key.startswith("val/event/") and key.endswith("/nll"):
            parts = key.split("/")
            if len(parts) == 6 and parts[3] == "field":
                _, _, event, _, field, _ = parts
                payload[f"{event}/{field}/val_nll"] = value
    return payload


def _wandb_training_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Project training telemetry into the W&B dashboard taxonomy."""
    return {
        _WANDB_TRAINING_METRIC_NAMES[key]: value
        for key, value in metrics.items()
        if key in _WANDB_TRAINING_METRIC_NAMES
    }


def _loader_for_epoch(dataset, args, epoch_index: int):
    loader = create_lobster_train_loader(
        dataset,
        _epoch_seed(args, epoch_index),
        args.bsz,
        num_workers=args.n_data_workers,
        n_files_shuffle=args.n_files_shuffle,
        reset_train_offsets=epoch_index > 0,
    )
    if len(loader) == 0:
        raise ValueError("training split does not contain one full global batch")
    return loader


def _skip_consumed_batches(loader, batches_in_epoch: int):
    iterator = iter(loader)
    for _ in range(batches_in_epoch):
        try:
            next(iterator)
        except StopIteration as exc:
            raise ValueError(
                "checkpoint batches_in_epoch exceeds the recreated epoch"
            ) from exc
    return iterator


def _validate_resume_config(
    current: Mapping[str, Any], restored: Mapping[str, Any]
) -> None:
    mismatches: list[str] = []
    if current.get("schema_version") != restored.get("schema_version"):
        mismatches.append(
            "schema_version: "
            f"current={current.get('schema_version')!r}, "
            f"checkpoint={restored.get('schema_version')!r}"
        )
    for section in ("data", "token", "model", "training"):
        if current.get(section) != restored.get(section):
            mismatches.append(
                f"{section}: current={current.get(section)!r}, "
                f"checkpoint={restored.get(section)!r}"
            )
    current_runtime = current.get("runtime", {})
    restored_runtime = restored.get("runtime", {})
    for field in ("run_seed", "validation_subset_seed"):
        if current_runtime.get(field) != restored_runtime.get(field):
            mismatches.append(
                f"runtime.{field}: current={current_runtime.get(field)!r}, "
                f"checkpoint={restored_runtime.get(field)!r}"
            )
    if mismatches:
        raise ValueError("resume configuration mismatch: " + "; ".join(mismatches))


def _log_training_window(
    *,
    window: _MetricWindow,
    progress: TrainingProgress,
    regular_lr: float,
    ssm_lr: float,
) -> dict[str, Any]:
    payload = {
        **window.metrics(),
        **_progress_metrics(progress),
        "train/lr": float(regular_lr),
        "train/ssm_lr": float(ssm_lr),
    }
    print(
        "[*] "
        f"samples={progress.train_samples_seen} "
        f"step={progress.global_step} "
        f"train_nll={payload['train/nll_window_mean']:.5f} "
        f"lr={regular_lr:.7g} "
        f"samples/s={payload['train/samples_per_second']:.2f}",
        flush=True,
    )
    wandb.log(_wandb_training_metrics(payload))
    window.clear()
    return payload


def _evaluate_online_validation(
    *,
    dataset,
    manifest: Mapping[str, Any],
    state,
    apply_fn,
    seq_len: int,
    in_dim: int,
    batchnorm: bool,
    num_devices: int,
    batch_size: int,
    use_message_token_input: bool,
    book_depth: int,
    tick_size: int,
    eval_step_fn=eval_step,
) -> dict[str, float]:
    """Run the shared teacher-forced evaluator with the training model adapter."""

    def predict_log_probs(batch):
        inputs, labels, integration_timesteps = prep_batch(
            batch,
            seq_len,
            in_dim,
            num_devices,
            use_message_token_input=use_message_token_input,
            book_depth=book_depth,
            tick_size=tick_size,
        )
        _, log_probs = eval_step_fn(
            inputs,
            labels,
            integration_timesteps,
            state,
            apply_fn,
            batchnorm,
        )
        return log_probs

    losses = evaluate_validation_targets(
        dataset=dataset,
        manifest=manifest,
        batch_size=batch_size,
        predict_log_probs=predict_log_probs,
        book_grid_levels=book_depth,
        tick_size=tick_size,
    )
    return aggregate_validation_losses(
        raw_nll=losses.raw_nll,
        syntax_masked_nll=losses.syntax_masked_nll,
        token_positions=losses.token_positions,
        target_indices=losses.target_indices,
        event_types=losses.event_types,
        message_factorization=dataset.message_factorization,
    )


def train(config: TrainConfig):
    """Train until the configured number of data points has been processed."""
    args = _runtime_args(config)
    if args is not None:
        Path(args.wandb_dir).mkdir(parents=True, exist_ok=True)
    if args is None:
        args = wandb.config
        run = wandb.run
    elif args.USE_WANDB:
        run = wandb.init(
            project=args.wandb_project,
            job_type="model_training",
            config=_args_dict(args),
            entity=args.wandb_entity,
            dir=args.wandb_dir,
        )
    else:
        run = wandb.init(
            mode="offline",
            config=_args_dict(args),
            dir=args.wandb_dir,
        )

    _configure_wandb_metrics()
    args.model_seed = _derive_seed(args.run_seed, "model")
    args.training_seed = _derive_seed(args.run_seed, "training")
    args.first_epoch_seed = _epoch_seed(args, 0)

    run_id = getattr(run, "id", None) or "local"
    checkpoint_dir = (
        Path(args.restore) if args.restore else Path(args.checkpoint_dir)
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_step_fn, eval_step_fn = train_step, eval_step
    if config.model.architecture == MARKETGPT:
        from relobgen.training.marketgpt import (
            lm_eval_step,
            lm_train_step,
            next_token_targets,
        )

        mask_fn = next_token_targets
        train_step_fn, eval_step_fn = lm_train_step, lm_eval_step
    elif args.masking == "causal":
        mask_fn = LOBSTER_Dataset.causal_mask
    else:
        mask_fn = LOBSTER_Dataset.random_mask
    dataset_bundle = create_lobster_prediction_dataset(
        config.data,
        config.token,
        seed=args.first_epoch_seed,
        mask_fn=mask_fn,
        msg_seq_len=args.msg_seq_len,
        bsz=args.bsz,
        use_book_data=args.use_book_data,
        n_data_workers=args.n_data_workers,
        n_cache_files=args.n_cache_files,
        n_files_shuffle=args.n_files_shuffle,
    )
    lobster_dataset = dataset_bundle.dataset
    initial_trainloader = dataset_bundle.train_loader
    n_classes = dataset_bundle.message_output_dim
    seq_len = dataset_bundle.message_sequence_length
    in_dim = dataset_bundle.message_input_dim
    book_seq_len = dataset_bundle.book_sequence_length
    book_dim = config.model.book_grid_levels + 1 if config.model.book_grid_levels else 0
    if lobster_dataset.dataset_val is None:
        raise ValueError("validation split is required for recurring validation")
    if len(initial_trainloader) == 0:
        raise ValueError("training split does not contain one full global batch")

    preprocessing_provenance = lobster_dataset.preprocessing_provenance
    args.dataset_stage = preprocessing_provenance.dataset_stage
    args.message_preprocessing = preprocessing_provenance.message_preprocessing

    validation_manifest = build_target_subset_manifest(
        lobster_dataset.dataset_val,
        num_messages=args.val_num_messages,
        seed=args.validation_subset_seed,
    )
    manifest_path = checkpoint_dir / "validation_subset_manifest.json"
    if args.restore and manifest_path.exists():
        stored_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if stored_manifest.get("manifest_hash") != validation_manifest["manifest_hash"]:
            raise ValueError(
                "validation subset manifest changed since the original run"
            )
    else:
        write_json(manifest_path, validation_manifest)

    write_json(
        checkpoint_dir / "resolved_config.json",
        _args_dict(args),
        overwrite=not bool(args.restore),
    )
    git_patch_name = (
        "git_diff.patch" if not args.restore else f"git_diff_resume_{run_id}.patch"
    )
    metadata = collect_run_metadata(
        lobster_dataset,
        args,
        checkpoint_dir,
        git_patch_name=git_patch_name,
    )
    metadata["validation_subset"] = {
        "manifest_hash": validation_manifest["manifest_hash"],
        "num_messages": validation_manifest["num_messages"],
    }
    metadata_name = (
        "run_metadata.json" if not args.restore else f"resume_metadata_{run_id}.json"
    )
    write_json(checkpoint_dir / metadata_name, metadata)
    if hasattr(run, "summary"):
        run.summary["run_metadata"] = metadata
        run.summary["validation_manifest_hash"] = validation_manifest["manifest_hash"]

    state, model_cls = init_train_state(
        args,
        n_classes=n_classes,
        seq_len=seq_len,
        book_dim=book_dim,
        book_seq_len=book_seq_len,
        print_shapes=True,
    )
    if config.model.architecture == MARKETGPT:
        val_model = model_cls(training=False)
    else:
        val_model = model_cls(training=False, step_rescale=1)

    progress = TrainingProgress(
        max_train_samples=args.max_train_samples,
        validate_every_train_samples=args.validate_every_train_samples,
        checkpoint_every_train_samples=args.checkpoint_every_train_samples,
        messages_per_sample=args.msg_seq_len,
    )
    train_rng = random.PRNGKey(args.training_seed)
    metric_window = _MetricWindow(messages_per_sample=args.msg_seq_len)
    best_val_nll = float("inf")
    best_checkpoint_step = None
    latest_train_metrics: dict[str, Any] = {}
    latest_validation_metrics: dict[str, Any] = {}

    if args.restore:
        restored = load_checkpoint(
            jax_utils.unreplicate(state),
            args.restore,
            _args_dict(args),
            step=args.restore_step,
        )
        if "training" not in restored:
            raise ValueError("checkpoint predates exact sample-based resume metadata")
        _validate_resume_config(
            _args_dict(args),
            restored["config"],
        )
        resume_state = ExactResumeState.from_state_dict(restored["training"])
        if (
            resume_state.validation_manifest_hash
            != validation_manifest["manifest_hash"]
        ):
            raise ValueError("validation subset manifest hash changed since checkpoint")
        expected_epoch_seed = _epoch_seed(args, resume_state.progress.epoch_index)
        if resume_state.epoch_seed != expected_epoch_seed:
            raise ValueError("epoch seed changed since checkpoint")
        state = jax_utils.replicate(restored["model"])
        progress = resume_state.progress
        train_rng = resume_state.train_rng
        metric_window = _MetricWindow.from_state_dict(resume_state.metric_window)
        best_val_nll = resume_state.best_val_nll
        best_checkpoint_step = resume_state.best_checkpoint_step
        latest_train_metrics = dict(restored.get("metrics", {}).get("train", {}))
        latest_validation_metrics = dict(
            restored.get("metrics", {}).get("validation", {})
        )
        print(
            f"[*] Resumed at samples={progress.train_samples_seen}, "
            f"step={progress.global_step}, epoch_index={progress.epoch_index}, "
            f"batches_in_epoch={progress.batches_in_epoch}",
            flush=True,
        )

    if progress.epoch_index == 0:
        trainloader = initial_trainloader
    else:
        trainloader = _loader_for_epoch(lobster_dataset, args, progress.epoch_index)
    train_iterator = _skip_consumed_batches(trainloader, progress.batches_in_epoch)

    base_ssm_lr = args.ssm_lr_base
    base_regular_lr = args.lr_factor * base_ssm_lr
    while progress.train_samples_seen < progress.max_train_samples:
        iteration_started = time.monotonic()
        try:
            batch = next(train_iterator)
        except StopIteration:
            progress.start_next_epoch()
            trainloader = _loader_for_epoch(lobster_dataset, args, progress.epoch_index)
            train_iterator = iter(trainloader)
            continue

        batch_started = time.monotonic()
        loader_wait_seconds = batch_started - iteration_started
        regular_lr = float(
            warmup_cosine_learning_rate(
                progress.train_samples_seen,
                base_lr=base_regular_lr,
                min_lr=args.lr_min,
                max_train_samples=args.max_train_samples,
                warmup_ratio=args.warmup_ratio,
            )
        )
        ssm_lr = float(
            warmup_cosine_learning_rate(
                progress.train_samples_seen,
                base_lr=base_ssm_lr,
                min_lr=args.lr_min,
                max_train_samples=args.max_train_samples,
                warmup_ratio=args.warmup_ratio,
            )
        )
        state = set_optimizer_learning_rates(
            state,
            regular_lr=regular_lr,
            ssm_lr=ssm_lr,
            opt_config=args.opt_config,
        )
        profile_training_stages = getattr(args, "profile_training_stages", False)
        prep_started = time.monotonic()
        inputs, labels, integration_times = prep_batch(
            batch,
            seq_len,
            in_dim,
            args.num_devices,
            use_message_token_input=args.use_message_token_input,
            book_depth=args.book_depth,
            tick_size=args.tick_size,
        )
        prep_dispatched = time.monotonic()
        host_preparation_seconds = None
        transfer_seconds = None
        device_step_started = None
        if profile_training_stages:
            _block_until_ready((inputs, labels, integration_times))
            transfer_finished = time.monotonic()
            host_preparation_seconds = prep_dispatched - prep_started
            transfer_seconds = transfer_finished - prep_dispatched
            device_step_started = time.monotonic()
        train_rng, drop_rng = random.split(train_rng)
        state, loss = train_step_fn(
            state,
            drop_rng,
            inputs,
            labels,
            integration_times,
            args.batchnorm,
        )
        batch_nll = float(jax.device_get(loss[0]))
        batch_finished = time.monotonic()
        device_step_seconds = (
            batch_finished - device_step_started
            if device_step_started is not None
            else None
        )
        batch_seconds = batch_finished - batch_started
        batch_wall_seconds = batch_finished - iteration_started
        actual_batch_size = int(batch[0].shape[0])
        events = progress.record_batch(actual_batch_size)
        metric_window.add(
            nll=batch_nll,
            samples=actual_batch_size,
            training_seconds=batch_seconds,
            loader_wait_seconds=loader_wait_seconds,
            batch_wall_seconds=batch_wall_seconds,
            host_preparation_seconds=host_preparation_seconds,
            transfer_seconds=transfer_seconds,
            device_step_seconds=device_step_seconds,
        )

        if progress.global_step % args.log_every_n_steps == 0 or events.stop_training:
            latest_train_metrics = _log_training_window(
                window=metric_window,
                progress=progress,
                regular_lr=regular_lr,
                ssm_lr=ssm_lr,
            )

        is_best = False
        if events.validation_due or events.stop_training:
            latest_validation_metrics = _evaluate_online_validation(
                dataset=lobster_dataset.dataset_val,
                manifest=validation_manifest,
                state=state,
                apply_fn=val_model.apply,
                seq_len=seq_len,
                in_dim=in_dim,
                batchnorm=args.batchnorm,
                num_devices=args.num_devices,
                batch_size=args.bsz,
                use_message_token_input=args.use_message_token_input,
                book_depth=args.book_depth,
                tick_size=args.tick_size,
                eval_step_fn=eval_step_fn,
            )
            validation_payload = {
                **_wandb_nll_metrics(latest_validation_metrics),
                **_progress_metrics(progress),
            }
            wandb.log(validation_payload)
            if hasattr(run, "summary"):
                for key, value in latest_validation_metrics.items():
                    if key.endswith("/message_count"):
                        run.summary[key] = value
            print(
                "[*] "
                f"validation samples={progress.train_samples_seen} "
                f"nll={latest_validation_metrics['val/nll']:.5f}",
                flush=True,
            )
            if latest_validation_metrics["val/nll"] < best_val_nll:
                best_val_nll = latest_validation_metrics["val/nll"]
                best_checkpoint_step = progress.train_samples_seen
                is_best = True

        if events.checkpoint_due or events.stop_training or is_best:
            resume_state = ExactResumeState(
                progress=progress,
                train_rng=train_rng,
                metric_window=metric_window.state_dict(),
                validation_manifest_hash=validation_manifest["manifest_hash"],
                best_val_nll=best_val_nll,
                best_checkpoint_step=best_checkpoint_step,
                last_regular_lr=regular_lr,
                last_ssm_lr=ssm_lr,
                epoch_seed=_epoch_seed(args, progress.epoch_index),
                is_final=events.stop_training,
            )
            save_training_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model_state=state,
                config=_args_dict(args),
                train_metrics=latest_train_metrics,
                validation_metrics=latest_validation_metrics,
                resume_state=resume_state,
                checkpoint_interval=args.checkpoint_every_train_samples,
            )
            if is_best:
                write_json(
                    checkpoint_dir / "best_checkpoint.json",
                    {
                        "criterion": "val/nll",
                        "step": best_checkpoint_step,
                        "value": best_val_nll,
                    },
                )
            print(
                f"[*] Saved checkpoint at samples={progress.train_samples_seen}",
                flush=True,
            )

        if hasattr(run, "summary"):
            run.summary["best_val_nll"] = (
                best_val_nll if math.isfinite(best_val_nll) else None
            )
            run.summary["best_checkpoint_step"] = best_checkpoint_step
            run.summary["train_samples_seen"] = progress.train_samples_seen

        if events.stop_training:
            break

    return {
        "checkpoint_dir": checkpoint_dir,
        "progress": progress,
        "best_val_nll": best_val_nll,
        "best_checkpoint_step": best_checkpoint_step,
    }
