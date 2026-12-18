"""Frozen-backbone training for the reference-selection score head."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

from flax import jax_utils
from flax.training import checkpoints
from flax.training.train_state import TrainState
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint
import wandb

from relobgen.reference_selection.checkpointing import (
    BackboneProvenance,
    backbone_config_digest,
    save_selection_head_checkpoint,
)
from relobgen.reference_selection.config import ReferenceSelectionTrainingConfig
from relobgen.reference_selection.data import (
    BoundaryBatch,
    BoundaryMaterializer,
    ReferenceSelectionBoundary,
    ValidationBoundaries,
    collect_validation_candidates,
    deterministic_anchor_positions,
    iter_training_boundaries,
    materialize_boundary_batch,
    select_validation_boundaries,
)
from relobgen.reference_selection.models import CandidateSelectionHead
from relobgen.training.init_train import (
    init_train_state,
    load_checkpoint,
    load_train_config_from_checkpoint,
    runtime_args_from_train_config,
)
from relobgen.training.progress import TrainingProgress
from relobgen.training.train_helpers import warmup_cosine_learning_rate


def exact_chunked_cross_entropy(
    head: CandidateSelectionHead,
    params: Any,
    h_t: jax.Array,
    delta_mid_ticks: jax.Array,
    candidate_token_states: jax.Array,
    labels: jax.Array,
    *,
    candidate_chunk_size: int,
    candidate_mask: Optional[jax.Array] = None,
    project_tokens: Optional[Callable[[jax.Array], jax.Array]] = None,
) -> jax.Array:
    """Exact all-candidate cross entropy, streamed in candidate chunks."""
    nll, _ = _exact_chunked_nll_and_logits(
        head,
        params,
        h_t,
        delta_mid_ticks,
        candidate_token_states,
        labels,
        candidate_chunk_size=candidate_chunk_size,
        candidate_mask=candidate_mask,
        project_tokens=project_tokens,
        return_logits=False,
    )
    return jnp.mean(nll)


def _exact_chunked_nll_and_logits(
    head: CandidateSelectionHead,
    params: Any,
    h_t: jax.Array,
    delta_mid_ticks: jax.Array,
    candidate_token_states: jax.Array,
    labels: jax.Array,
    *,
    candidate_chunk_size: int,
    candidate_mask: Optional[jax.Array],
    project_tokens: Optional[Callable[[jax.Array], jax.Array]],
    return_logits: bool,
) -> tuple[jax.Array, Optional[jax.Array]]:
    candidates = jnp.asarray(candidate_token_states)
    labels = jnp.asarray(labels, dtype=jnp.int32)
    if candidates.ndim not in (3, 4):
        raise ValueError("candidate tokens must have shape [B, C, 8] or [B, C, 8, d_model]")
    if candidates.ndim == 3 and project_tokens is None:
        raise ValueError("candidate token IDs require a frozen token projector")
    batch_size, candidate_count = candidates.shape[:2]
    if candidate_count < 2:
        raise ValueError("exact reference loss requires at least two candidates")
    if labels.shape != (batch_size,):
        raise ValueError("labels must select one candidate for every anchor")
    if candidate_chunk_size <= 0:
        raise ValueError("candidate_chunk_size must be positive")

    log_normalizer = jnp.full((batch_size,), -jnp.inf, dtype=jnp.float32)
    target_logits = jnp.full((batch_size,), -jnp.inf, dtype=jnp.float32)
    chunks: list[jax.Array] = []
    mask = (
        jnp.ones((batch_size, candidate_count), dtype=bool)
        if candidate_mask is None
        else jnp.asarray(candidate_mask, dtype=bool)
    )
    if mask.shape != (batch_size, candidate_count):
        raise ValueError("candidate_mask must have shape [B, C]")
    for start in range(0, candidate_count, candidate_chunk_size):
        stop = min(start + candidate_chunk_size, candidate_count)
        chunk_candidates = candidates[:, start:stop]
        chunk_states = (
            project_tokens(chunk_candidates).astype(jnp.float32)
            if chunk_candidates.ndim == 3
            else chunk_candidates.astype(jnp.float32)
        )
        chunk = head.apply(
            {"params": params},
            h_t,
            delta_mid_ticks,
            chunk_states,
            mask[:, start:stop],
        )
        log_normalizer = jnp.logaddexp(log_normalizer, jax.scipy.special.logsumexp(chunk, axis=-1))
        local_labels = labels - start
        in_chunk = (local_labels >= 0) & (local_labels < stop - start)
        safe_labels = jnp.clip(local_labels, 0, stop - start - 1)
        target_logits = jnp.where(in_chunk, chunk[jnp.arange(batch_size), safe_labels], target_logits)
        if return_logits:
            chunks.append(chunk)
    return log_normalizer - target_logits, (jnp.concatenate(chunks, axis=-1) if return_logits else None)


def selection_learning_rate(
    step: jax.Array,
    *,
    bsz: int,
    config: ReferenceSelectionTrainingConfig,
) -> jax.Array:
    """Sample-budget warmup/cosine schedule evaluated before each update."""
    return warmup_cosine_learning_rate(
        step * config.training.bsz,
        base_lr=config.training.learning_rate,
        min_lr=config.training.min_learning_rate,
        max_train_samples=config.training.max_train_samples,
        warmup_ratio=config.training.warmup_ratio,
    )


def train_reference_selection_head(config: ReferenceSelectionTrainingConfig) -> None:
    """Train only the two selection towers, retaining every periodic checkpoint."""
    config.validate()
    _prepare_output_directory(config)
    backbone_config = load_train_config_from_checkpoint(
        str(config.backbone.checkpoint_directory),
        step=config.backbone.checkpoint_step,
    )
    _validate_backbone(backbone_config)
    validation_candidates = collect_validation_candidates(
        backbone_config.data,
        eligible_level_limit=config.selection_head.eligible_level_limit,
    )
    validation = select_validation_boundaries(
        validation_candidates,
        validation_seed=config.runtime.validation_seed,
    )
    devices = _resolve_devices(config)
    backbone_state, backbone_model = _restore_frozen_backbone(
        backbone_config,
        checkpoint_directory=config.backbone.checkpoint_directory,
        checkpoint_step=config.backbone.checkpoint_step,
    )
    head = CandidateSelectionHead(
        d_model=backbone_config.model.d_model,
        d_selection=config.selection_head.d_selection,
    )
    state = _create_head_state(head, config, backbone_config.model.d_model)
    progress = TrainingProgress(
        max_train_samples=config.training.max_train_samples,
        validate_every_train_samples=config.training.validate_every_train_samples,
        checkpoint_every_train_samples=config.training.checkpoint_every_train_samples,
        messages_per_sample=500,
    )
    best_nll = float("inf")
    best_step: Optional[int] = None
    latest_train: dict[str, Any] = {}
    latest_validation: dict[str, Any] = {}
    provenance = BackboneProvenance(
        d_model=backbone_config.model.d_model,
        checkpoint_step=config.backbone.checkpoint_step,
        config_sha256=backbone_config_digest(backbone_config.to_dict()),
    )
    if config.checkpoint.resume_from is not None:
        restored = _restore_resume(config, state, provenance, validation)
        state = restored["state"]
        progress = TrainingProgress.from_state_dict(restored["training"]["progress"])
        best_nll = float(restored["training"]["best_nll"])
        best_step = restored["training"]["best_step"]
        latest_train = dict(restored.get("metrics", {}).get("train", {}))
        latest_validation = dict(restored.get("metrics", {}).get("validation", {}))

    run = _start_wandb(config)
    _configure_wandb()
    _log(run, {"train_samples_seen": progress.train_samples_seen})
    project_tokens = _frozen_projector(
        state=backbone_state,
        model=backbone_model,
        batchnorm=backbone_config.model.batchnorm,
    )
    train_step = _make_train_step(
        head,
        config.runtime.candidate_chunk_size,
        project_tokens=project_tokens,
        devices=devices,
    )
    replicated_state = jax_utils.replicate(state, devices=devices)
    metric_window: list[float] = []
    materializer = BoundaryMaterializer()
    try:
        while progress.train_samples_seen < progress.max_train_samples:
            epoch_boundaries = iter_training_boundaries(
                backbone_config.data,
                eligible_level_limit=config.selection_head.eligible_level_limit,
                seed=config.runtime.run_seed,
                epoch_index=progress.epoch_index,
            )
            epoch_boundaries = _skip_consumed_boundaries(
                epoch_boundaries,
                progress.batches_in_epoch,
            )
            epoch_has_boundaries = progress.batches_in_epoch > 0
            for boundary in epoch_boundaries:
                epoch_has_boundaries = True
                batch = _make_batch(
                    boundary,
                    token_config=backbone_config.token,
                    book_grid_levels=backbone_config.model.book_grid_levels,
                    tick_size=backbone_config.data.tick_size,
                    seed=config.runtime.run_seed,
                    epoch_index=progress.epoch_index,
                    bsz=config.training.bsz,
                    candidate_chunk_size=config.runtime.candidate_chunk_size,
                    materializer=materializer,
                )
                hidden = _frozen_hidden(
                    batch,
                    state=backbone_state,
                    model=backbone_model,
                    batchnorm=backbone_config.model.batchnorm,
                )
                sharded = _shard_batch(
                    hidden,
                    batch.delta_mid_ticks,
                    batch.candidate_tokens,
                    batch.candidate_mask,
                    batch.labels,
                    len(devices),
                )
                replicated_state, metrics = train_step(replicated_state, *sharded)
                metrics = jax_utils.unreplicate(metrics)
                events = progress.record_batch(config.training.bsz)
                metric_window.append(float(metrics["nll"]))
                if progress.global_step % config.runtime.log_every_steps == 0 or events.stop_training:
                    latest_train = {
                        "selection_head/train_nll": float(np.mean(metric_window)),
                        "train_samples_seen": progress.train_samples_seen,
                    }
                    _log(run, latest_train)
                    metric_window.clear()
                is_best = False
                if events.validation_due or events.stop_training:
                    latest_validation = evaluate_reference_selection_validation(
                        validation,
                        head=head,
                        params=jax_utils.unreplicate(replicated_state).params,
                        backbone_state=backbone_state,
                        backbone_model=backbone_model,
                        token_config=backbone_config.token,
                        book_grid_levels=backbone_config.model.book_grid_levels,
                        tick_size=backbone_config.data.tick_size,
                        batchnorm=backbone_config.model.batchnorm,
                        validation_seed=config.runtime.validation_seed,
                        bsz=config.training.bsz,
                        candidate_chunk_size=config.runtime.candidate_chunk_size,
                    )
                    latest_validation["train_samples_seen"] = progress.train_samples_seen
                    _log(run, latest_validation)
                    if latest_validation["selection_head/validation/overall_nll"] < best_nll:
                        best_nll = latest_validation["selection_head/validation/overall_nll"]
                        best_step = progress.train_samples_seen
                        is_best = True
                if events.checkpoint_due or events.stop_training or is_best:
                    _save_checkpoint(
                        config=config,
                        state=jax_utils.unreplicate(replicated_state),
                        progress=progress,
                        train_metrics=latest_train,
                        validation_metrics=latest_validation,
                        best_nll=best_nll,
                        best_step=best_step,
                        provenance=provenance,
                        validation=validation,
                        is_final=events.stop_training,
                    )
                if events.stop_training:
                    return
            if not epoch_has_boundaries:
                raise ValueError("training split has no eligible cancel/delete boundaries")
            progress.start_next_epoch()
    finally:
        if hasattr(run, "finish"):
            run.finish()


def evaluate_reference_selection_validation(
    validation: ValidationBoundaries,
    *,
    head: CandidateSelectionHead,
    params: Any,
    backbone_state: Any,
    backbone_model: Any,
    token_config: Any,
    book_grid_levels: int | None,
    tick_size: int,
    batchnorm: bool,
    validation_seed: int,
    bsz: int,
    candidate_chunk_size: int,
) -> dict[str, float]:
    """Evaluate fixed anchors; primary NLL restores full event populations."""
    by_event: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    materializer = BoundaryMaterializer()
    for boundary in validation.boundaries:
        batch = _make_batch(
            boundary,
            token_config=token_config,
            book_grid_levels=book_grid_levels,
            tick_size=tick_size,
            seed=validation_seed,
            epoch_index=0,
            bsz=bsz,
            candidate_chunk_size=candidate_chunk_size,
            materializer=materializer,
        )
        hidden = _frozen_hidden(
            batch,
            state=backbone_state,
            model=backbone_model,
            batchnorm=batchnorm,
        )
        nll, logits = _exact_chunked_nll_and_logits(
            head,
            params,
            hidden,
            jnp.asarray(batch.delta_mid_ticks),
            batch.candidate_tokens,
            jnp.asarray(batch.labels),
            candidate_chunk_size=candidate_chunk_size,
            candidate_mask=batch.candidate_mask,
            project_tokens=_frozen_projector(
                state=backbone_state,
                model=backbone_model,
                batchnorm=batchnorm,
            ),
            return_logits=True,
        )
        assert logits is not None
        ranking = jnp.argsort(logits, axis=-1)[:, ::-1]
        labels = jnp.asarray(batch.labels)[:, None]
        by_event[boundary.event_type].append(
            (
                float(jnp.mean(nll)),
                float(jnp.mean(ranking[:, :1] == labels)),
                float(jnp.mean(jnp.any(ranking[:, : min(5, batch.candidate_count)] == labels, axis=-1))),
            )
        )
    event_metrics = {
        event: np.asarray(values, dtype=np.float64).mean(axis=0)
        for event, values in by_event.items()
    }
    cancel = event_metrics.get(2)
    delete = event_metrics.get(3)
    if cancel is None or delete is None:
        raise ValueError("validation requires both eligible cancel and delete boundaries")
    counts = validation.full_event_counts
    total = counts["cancel"] + counts["delete"]
    overall = (cancel[0] * counts["cancel"] + delete[0] * counts["delete"]) / total
    return {
        "selection_head/validation/overall_nll": float(overall),
        "selection_head/validation/top_1_accuracy": float(np.mean([cancel[1], delete[1]])),
        "selection_head/validation/top_5_accuracy": float(np.mean([cancel[2], delete[2]])),
    }


def _make_train_step(
    head: CandidateSelectionHead,
    candidate_chunk_size: int,
    *,
    project_tokens: Callable[[jax.Array], jax.Array],
    devices,
):
    @partial(jax.pmap, axis_name="devices", devices=devices)
    def step(state, h_t, delta_mid_ticks, candidate_tokens, candidate_mask, labels):
        def loss_fn(params):
            loss = exact_chunked_cross_entropy(
                head,
                params,
                h_t,
                delta_mid_ticks,
                candidate_tokens,
                labels,
                candidate_chunk_size=candidate_chunk_size,
                candidate_mask=candidate_mask,
                project_tokens=project_tokens,
            )
            return loss

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        grads = lax.pmean(grads, axis_name="devices")
        state = state.apply_gradients(grads=grads)
        return state, {"nll": lax.pmean(loss, axis_name="devices")}

    return step


def _create_head_state(
    head: CandidateSelectionHead,
    config: ReferenceSelectionTrainingConfig,
    d_model: int,
) -> TrainState:
    params = head.init(
        jax.random.PRNGKey(config.runtime.run_seed),
        jnp.zeros((1, d_model), dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.float32),
        jnp.zeros((1, 2, 8, d_model), dtype=jnp.float32),
        jnp.ones((1, 2), dtype=bool),
    )["params"]
    schedule = lambda step: selection_learning_rate(step, bsz=config.training.bsz, config=config)
    return TrainState.create(
        apply_fn=head.apply,
        params=params,
        tx=optax.adamw(learning_rate=schedule, weight_decay=config.training.weight_decay),
    )


def _restore_frozen_backbone(backbone_config, *, checkpoint_directory: Path, checkpoint_step: int):
    from relobgen.tokenization.encoding import Message_Tokenizer, Vocab

    args = runtime_args_from_train_config(backbone_config)
    args.bsz = 1
    args.num_devices = 1
    state, model_cls = init_train_state(
        args,
        n_classes=Vocab().counter,
        seq_len=backbone_config.model.context_messages * Message_Tokenizer.MSG_LEN,
        book_dim=(
            backbone_config.model.book_grid_levels + 1
            if backbone_config.model.book_grid_levels
            else 0
        ),
        book_seq_len=backbone_config.model.context_messages,
    )
    restored = load_checkpoint(
        jax_utils.unreplicate(state),
        str(checkpoint_directory),
        backbone_config.to_dict(),
        step=checkpoint_step,
    )
    return restored["model"], model_cls(training=False)


def _frozen_hidden(batch: BoundaryBatch, *, state: Any, model: Any, batchnorm: bool):
    from relobgen.inference.onestep.token_sampling import (
        causal_lm_hidden,
        predict_hidden,
    )
    from relobgen.models.marketgpt import MarketGPTModel
    from relobgen.tokenization.encoding import Message_Tokenizer
    from relobgen.tokenization.message_factorization import (
        REFERENCE_FIRST,
        model_field_slices,
    )

    message = jnp.asarray(batch.message_input[None, :], dtype=jnp.int32)
    if isinstance(model, MarketGPTModel):
        # The causal state after event and direction, i.e. the one that predicts
        # the first reference token, as read by the rollout sampler.
        position = (
            message.shape[1]
            - Message_Tokenizer.MSG_LEN
            + model_field_slices(REFERENCE_FIRST)["price_ref"].start
        )
        h_t = causal_lm_hidden(message, position, state, model)
    else:
        book = jnp.asarray(batch.book_input[None, :, :], dtype=jnp.float32)
        h_t = predict_hidden(
            (message, book),
            (
                jnp.ones(message.shape, dtype=jnp.float32),
                jnp.ones(book.shape[:2], dtype=jnp.float32),
            ),
            state,
            model,
            batchnorm,
        )
    return jax.lax.stop_gradient(
        jnp.repeat(h_t.astype(jnp.float32), len(batch.labels), axis=0)
    )


def _frozen_projector(*, state: Any, model: Any, batchnorm: bool):
    from relobgen.inference.onestep.token_sampling import project_message_tokens

    def project(tokens: jax.Array) -> jax.Array:
        return jax.lax.stop_gradient(
            project_message_tokens(tokens, state, model, batchnorm=batchnorm)
        )

    return project


def _make_batch(
    boundary: ReferenceSelectionBoundary,
    *,
    token_config,
    book_grid_levels: int | None,
    tick_size: int,
    seed: int,
    epoch_index: int,
    bsz: int,
    candidate_chunk_size: int = 512,
    materializer: Optional[BoundaryMaterializer] = None,
) -> BoundaryBatch:
    kwargs = {
        "token_config": token_config,
        "book_grid_levels": book_grid_levels,
        "tick_size": tick_size,
        "anchor_positions": deterministic_anchor_positions(
            boundary,
            seed=seed,
            epoch_index=epoch_index,
            bsz=bsz,
        ),
        "candidate_chunk_size": candidate_chunk_size,
    }
    if materializer is not None:
        return materializer.materialize(boundary, **kwargs)
    return materialize_boundary_batch(boundary, **kwargs)


def _shard_batch(h_t, delta, candidates, candidate_mask, labels, n_devices: int):
    bsz = h_t.shape[0]
    if bsz % n_devices:
        raise ValueError("training.bsz must be divisible by runtime.num_devices")
    per_device = bsz // n_devices
    return tuple(
        value.reshape((n_devices, per_device) + value.shape[1:])
        for value in (
            h_t,
            jnp.asarray(delta, dtype=jnp.float32),
            jnp.asarray(candidates, dtype=jnp.int32),
            jnp.asarray(candidate_mask, dtype=bool),
            jnp.asarray(labels, dtype=jnp.int32),
        )
    )


def _skip_consumed_boundaries(
    boundaries: Iterable[ReferenceSelectionBoundary],
    consumed: int,
) -> Iterator[ReferenceSelectionBoundary]:
    """Recreate a deterministic stream and resume after trained boundaries."""
    iterator = iter(boundaries)
    for _ in range(consumed):
        try:
            next(iterator)
        except StopIteration:
            raise ValueError(
                "checkpoint batches_in_epoch exceeds recreated epoch"
            ) from None
    return iterator


def _resolve_devices(config: ReferenceSelectionTrainingConfig):
    visible = jax.local_devices()
    requested = len(visible) if config.runtime.num_devices is None else config.runtime.num_devices
    if requested > len(visible):
        raise ValueError("runtime.num_devices exceeds visible JAX devices")
    if config.training.bsz % requested:
        raise ValueError("training.bsz must be divisible by runtime.num_devices")
    return visible[:requested]


def _validate_backbone(backbone_config) -> None:
    if backbone_config.data.book_representation != "raw_l2":
        raise ValueError("selection-head backbone must use raw_l2")
    if backbone_config.token.factorization != "reference_first":
        raise ValueError("selection-head backbone must use reference_first tokens")
    if backbone_config.model.context_messages != 500:
        raise ValueError("selection-head backbone must use 500-message contexts")


def _prepare_output_directory(config: ReferenceSelectionTrainingConfig) -> None:
    target = config.checkpoint.directory
    if config.checkpoint.resume_from is None:
        if target.exists() and any(target.iterdir()):
            raise FileExistsError("checkpoint.directory already has output; use explicit resume_from and resume_step")
        target.mkdir(parents=True, exist_ok=True)
    else:
        if not config.checkpoint.resume_from.is_dir():
            raise FileNotFoundError("checkpoint.resume_from does not exist")
        target.mkdir(parents=True, exist_ok=True)


def _restore_resume(
    config: ReferenceSelectionTrainingConfig,
    state: TrainState,
    provenance: BackboneProvenance,
    validation: ValidationBoundaries,
):
    restored = checkpoints.restore_checkpoint(
        str(config.checkpoint.resume_from),
        None,
        step=config.checkpoint.resume_step,
        orbax_checkpointer=orbax.checkpoint.PyTreeCheckpointer(),
    )
    if not restored:
        raise FileNotFoundError("no selection-head resume checkpoint found")
    saved = restored.get("config")
    if not isinstance(saved, Mapping) or saved.get("backbone") != provenance.to_dict():
        raise ValueError("resume checkpoint backbone provenance mismatch")
    if saved.get("eligible_level_limit") != config.selection_head.eligible_level_limit:
        raise ValueError("resume checkpoint eligible_level_limit mismatch")
    if _resume_comparable_config(restored.get("resolved_config")) != _resume_comparable_config(config.to_dict()):
        raise ValueError("resume configuration mismatch")
    training = restored.get("training")
    if not isinstance(training, Mapping):
        raise ValueError("resume checkpoint is missing training state")
    _validate_resume_validation(training, validation)
    restored_state = state.replace(params=restored["params"], opt_state=restored["optimizer"])
    return {**restored, "state": restored_state, "training": training}


def _resume_comparable_config(value: Any) -> Any:
    """Exclude the explicit resume locator, not any substantive run setting."""
    if not isinstance(value, Mapping):
        return value
    normalized = dict(value)
    checkpoint = normalized.get("checkpoint")
    if isinstance(checkpoint, Mapping):
        normalized["checkpoint"] = {
            key: item
            for key, item in checkpoint.items()
            if key not in {"resume_from", "resume_step"}
        }
    return normalized


def _validate_resume_validation(
    training: Mapping[str, Any], validation: ValidationBoundaries
) -> None:
    """Resume only when regenerated fixed validation boundaries agree exactly."""
    saved = training.get("validation")
    expected_counts = validation.full_event_counts
    if (
        not isinstance(saved, Mapping)
        or saved.get("identity_digest") != validation.identity_digest
        or saved.get("full_event_counts") != expected_counts
        or saved.get("selected_boundary_count") != len(validation.boundaries)
    ):
        raise ValueError("resume checkpoint validation boundaries mismatch")


def _save_checkpoint(
    *,
    config: ReferenceSelectionTrainingConfig,
    state: TrainState,
    progress: TrainingProgress,
    train_metrics: Mapping[str, Any],
    validation_metrics: Mapping[str, Any],
    best_nll: float,
    best_step: Optional[int],
    provenance: BackboneProvenance,
    validation: ValidationBoundaries,
    is_final: bool,
) -> None:
    save_selection_head_checkpoint(
        checkpoint_directory=config.checkpoint.directory,
        step=progress.train_samples_seen,
        params=state.params,
        optimizer=state.opt_state,
        config={
            "d_model": provenance.d_model,
            "d_selection": config.selection_head.d_selection,
            "eligible_level_limit": config.selection_head.eligible_level_limit,
            "backbone": provenance.to_dict(),
        },
        resolved_config=config.to_dict(),
        training={
            "progress": progress.state_dict(),
            "rng": {"run_seed": config.runtime.run_seed, "epoch_index": progress.epoch_index},
            "best_nll": best_nll,
            "best_step": best_step,
            "is_final": is_final,
            "validation": {
                "full_event_counts": validation.full_event_counts,
                "identity_digest": validation.identity_digest,
                "selected_boundary_count": len(validation.boundaries),
            },
        },
        metrics={"train": dict(train_metrics), "validation": dict(validation_metrics)},
        keep_count=(config.training.max_train_samples // config.training.checkpoint_every_train_samples) + 2,
    )
    if best_step == progress.train_samples_seen:
        path = config.checkpoint.directory / "best_checkpoint.json"
        path.write_text(json.dumps({"step": best_step, "overall_nll": best_nll}, sort_keys=True) + "\n", encoding="utf-8")


def _start_wandb(config: ReferenceSelectionTrainingConfig):
    config.wandb.directory.mkdir(parents=True, exist_ok=True)
    if config.wandb.enabled:
        return wandb.init(
            project=config.wandb.project,
            entity=config.wandb.entity,
            dir=config.wandb.directory,
            job_type="reference_selection_head_training",
            config=config.to_dict(),
        )
    return wandb.init(
        mode="offline",
        dir=config.wandb.directory,
        job_type="reference_selection_head_training",
        config=config.to_dict(),
    )


def _configure_wandb() -> None:
    if hasattr(wandb, "define_metric"):
        wandb.define_metric("train_samples_seen", hidden=True)
        wandb.define_metric("selection_head/*", step_metric="train_samples_seen")


def _log(run: Any, metrics: Mapping[str, Any]) -> None:
    if hasattr(run, "log"):
        run.log(dict(metrics))
    else:
        wandb.log(dict(metrics))
