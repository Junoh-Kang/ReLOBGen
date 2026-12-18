"""Teacher-forced sequence-loss evaluation outside free-running inference."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
from jax.nn import one_hot
import numpy as np

from relobgen.data.book_representation import prepare_model_book
from relobgen.tokenization.constraints import (
    field_semantic_valid_mask_at,
    field_syntax_valid_masks,
)
from relobgen.tokenization.encoding import Message_Tokenizer, Vocab
from relobgen.tokenization.message_factorization import (
    REFERENCE_LAST,
    external_positions_in_model_order,
    field_order,
    model_field_slices,
)
from relobgen.tokenization.message_schema import external_field_slice


@dataclass(frozen=True)
class ValidationTargetLosses:
    """Per-target losses retained for metric slicing."""

    raw_nll: np.ndarray
    syntax_masked_nll: np.ndarray
    token_positions: np.ndarray
    target_indices: np.ndarray
    event_types: np.ndarray
    semantic_invalid_mass: np.ndarray | None = None
    semantic_price_valid_mass: np.ndarray | None = None
    semantic_size_valid_mass: np.ndarray | None = None
    semantic_target_indices: np.ndarray | None = None
    semantic_event_types: np.ndarray | None = None


@partial(jax.jit, static_argnums=(3, 4))
def _predict(model_input, timesteps, state, model, batchnorm):
    if batchnorm:
        return model.apply(
            {"params": state.params, "batch_stats": state.batch_stats},
            *model_input,
            *timesteps,
        )
    return model.apply({"params": state.params}, *model_input, *timesteps)


@jax.jit
def _mask_last_message_token(sequence, token_position):
    index = token_position + sequence.shape[0] - Message_Tokenizer.MSG_LEN
    return sequence.at[index].set(Vocab.MASK_TOK), sequence[index]


@jax.jit
def _filter_valid_logits(logits, valid_mask):
    filtered = jnp.where(valid_mask, logits, -9999)
    return filtered - jax.nn.logsumexp(filtered, axis=-1, keepdims=True)


@jax.jit
def _cross_entropy_loss(logits, labels):
    return -jnp.sum(jax.nn.one_hot(labels, logits.shape[-1]) * logits, axis=-1)


def calc_sequence_losses(
    message_sequence,
    book_sequence,
    state,
    model,
    batchnorm,
    n_input_messages,
    vocab_length,
    valid_mask_array,
):
    """Calculate teacher-forced token losses for sliding message windows."""

    @partial(jax.jit, static_argnums=(1, 2))
    def moving_window(array: jax.Array, size: int, stride: int = 1):
        starts = jnp.arange(0, len(array) - size + 1, stride)
        return jax.vmap(
            lambda start: jax.lax.dynamic_slice(
                array,
                (start, *jnp.zeros(array.ndim - 1, dtype=jnp.int32)),
                (size, *array.shape[1:]),
            )
        )(starts)

    message_length = Message_Tokenizer.MSG_LEN
    absolute_time = slice(
        external_field_slice("time_s").start,
        external_field_slice("time_ns").stop,
    )
    mask_positions = tuple(range(absolute_time.start)) + tuple(
        range(absolute_time.stop, message_length)
    )
    mask_indices = jnp.asarray(mask_positions)
    na_masks = jnp.asarray(
        [
            [position > last_non_masked for position in range(message_length)]
            for last_non_masked in mask_positions
        ],
        dtype=jnp.bool_,
    )

    @jax.jit
    def prepare_inputs(mask_index, na_mask, messages, books):
        messages = messages.copy().reshape((-1, message_length))
        last_message = jnp.where(na_mask, Vocab.HIDDEN_TOK, messages[-1])
        messages = messages.at[-1, :].set(last_message).reshape(-1)
        messages, target = _mask_last_message_token(messages, mask_index)
        inputs = (
            one_hot(messages, vocab_length).astype(jnp.float32),
            books,
        )
        timesteps = (
            jnp.ones(len(messages), dtype=jnp.float32),
            jnp.ones(len(books), dtype=jnp.float32),
        )
        return inputs, timesteps, target.astype(jnp.float32)

    prepare_batch = jax.vmap(prepare_inputs, in_axes=(0, 0, None, None))

    @jax.jit
    def message_losses(carry, inputs):
        messages, books, valid_mask = inputs
        batch_size = 10
        first_inputs, first_steps, first_targets = prepare_batch(
            mask_indices[:batch_size], na_masks[:batch_size], messages, books
        )
        first_logits = _predict(first_inputs, first_steps, state, model, batchnorm)
        second_inputs, second_steps, second_targets = prepare_batch(
            mask_indices[-batch_size:], na_masks[-batch_size:], messages, books
        )
        second_logits = _predict(second_inputs, second_steps, state, model, batchnorm)
        overlap = 2 * batch_size - mask_indices.shape[0]
        logits = jnp.concatenate([first_logits, second_logits[overlap:]], axis=0)
        targets = jnp.concatenate([first_targets, second_targets[overlap:]], axis=0)
        logits = _filter_valid_logits(logits, valid_mask)
        return carry, _cross_entropy_loss(logits, targets)

    message_sequence = message_sequence.reshape((-1, message_length))
    inputs = (
        moving_window(message_sequence, n_input_messages),
        moving_window(book_sequence, n_input_messages),
        jnp.repeat(
            jnp.expand_dims(
                jnp.delete(valid_mask_array, absolute_time, axis=0), axis=0
            ),
            message_sequence.shape[0] - n_input_messages + 1,
            axis=0,
        ),
    )
    _, losses = jax.lax.scan(message_losses, init=0, xs=inputs)
    return losses


EVENT_TYPE_NAMES = {
    1: "add",
    2: "cancel",
    3: "delete",
    4: "execute",
}
REFERENCE_FIELDS = {"price_ref", "size_ref", "time_s_ref", "time_ns_ref"}
_EXCLUDED_VALIDATION_FIELDS = {"time_s", "time_ns"}
_EVENT_PANEL_FIELDS = ("price", "size", "price_ref", "size_ref")


def _fields_for_positions(
    token_positions: np.ndarray,
    message_factorization: str,
) -> np.ndarray:
    fields = np.empty(len(token_positions), dtype="U16")
    slices = model_field_slices(message_factorization)
    for field in field_order(message_factorization):
        field_slice = slices[field]
        fields[
            (token_positions >= field_slice.start)
            & (token_positions < field_slice.stop)
        ] = field
    if np.any(fields == ""):
        raise ValueError("token positions contain values outside the message layout")
    return fields


def predicted_token_positions(
    message_factorization: str = REFERENCE_LAST,
) -> tuple[int, ...]:
    """Return model-native teacher-forced targets for one message layout."""
    positions = np.arange(Message_Tokenizer.MSG_LEN, dtype=np.int64)
    fields = _fields_for_positions(positions, message_factorization)
    return tuple(
        int(position)
        for position, field in zip(positions, fields)
        if field not in _EXCLUDED_VALIDATION_FIELDS
    )


PREDICTED_TOKEN_POSITIONS = predicted_token_positions()


def mask_validation_target(
    sequence,
    *,
    token_position: int,
    message_factorization: str = REFERENCE_LAST,
):
    """Create one causal masked-token target from the final message."""
    if token_position not in predicted_token_positions(message_factorization):
        raise ValueError(f"token_position={token_position} is not a prediction target")
    masked = np.array(sequence, copy=True)
    target = int(masked[-1, token_position])
    masked[-1, token_position] = Vocab.MASK_TOK
    masked[-1, token_position + 1 :] = Vocab.HIDDEN_TOK
    return masked, target


def validation_nll_from_log_probs(log_probs, labels, valid_masks):
    """Return raw and syntax-renormalized token NLL vectors."""
    values = np.asarray(log_probs, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    masks = np.asarray(valid_masks, dtype=bool)
    if values.ndim != 2 or masks.shape != values.shape:
        raise ValueError(
            "log_probs and valid_masks must have matching [batch, vocab] shape"
        )
    if targets.shape != (values.shape[0],):
        raise ValueError("labels must contain one target per log-probability row")
    rows = np.arange(values.shape[0])
    if not np.all(masks[rows, targets]):
        raise ValueError("each validation target must be syntax-valid")

    correct_log_probs = values[rows, targets]
    valid_values = np.where(masks, values, -np.inf)
    row_max = np.max(valid_values, axis=1)
    if not np.all(np.isfinite(row_max)):
        raise ValueError("each validation row must allow at least one token")
    log_valid_mass = row_max + np.log(
        np.sum(np.exp(valid_values - row_max[:, None]), axis=1)
    )
    if np.any(log_valid_mass > 1e-5):
        raise ValueError("syntax-valid probability mass exceeds one")
    log_valid_mass = np.minimum(log_valid_mass, 0.0)
    return -correct_log_probs, -(correct_log_probs - log_valid_mass)


@dataclass(frozen=True)
class _SemanticForward:
    sequence: np.ndarray
    book: np.ndarray
    syntax_mask: np.ndarray
    semantic_mask: np.ndarray
    target_index: int
    kind: str
    sign_token: int | None = None


def _syntax_normalized_probabilities(
    log_probs: np.ndarray,
    syntax_mask: np.ndarray,
) -> np.ndarray:
    allowed = np.where(syntax_mask, log_probs, -np.inf)
    normalizer = np.max(allowed) + np.log(np.sum(np.exp(allowed - np.max(allowed))))
    return np.exp(allowed - normalizer)


def evaluate_semantic_invalid_masses(
    *,
    dataset,
    manifest: Mapping[str, Any],
    batch_size: int,
    predict_log_probs: Callable[[tuple[Any, ...]], Any],
    book_grid_levels: int,
    tick_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return syntax-conditioned semantic-validity masses per target message.

    This is defined only for ``reference_first`` messages. The return order is
    semantic-invalid mass, price-valid mass, size-valid mass conditional on the
    reference price, target indices, and event types. Add size masses are NaN.
    """
    if dataset.message_factorization != "reference_first":
        return (
            np.asarray([], dtype=np.float64),
            np.asarray([], dtype=np.float64),
            np.asarray([], dtype=np.float64),
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.int64),
        )
    if batch_size <= 0:
        raise ValueError("validation batch_size must be positive")

    factorization = dataset.message_factorization
    slices = model_field_slices(factorization)
    price_slice = slices["price"]
    size_position = slices["size"].start
    reference_price_slice = slices["price_ref"]
    syntax_masks = np.take(
        np.asarray(field_syntax_valid_masks()),
        external_positions_in_model_order(factorization),
        axis=0,
    )
    event_values, event_tokens = dataset.vocab.ENCODING["event_type"]
    event_position = slices["event_type"].start
    states: dict[int, dict[str, Any]] = {}
    forwards: list[_SemanticForward] = []

    def semantic_mask(sequence: np.ndarray, book: np.ndarray, position: int) -> np.ndarray:
        return np.asarray(
            field_semantic_valid_mask_at(
                sequence.reshape(-1),
                book,
                token_position=position,
                message_factorization=factorization,
                book_grid_levels=book.shape[-1] - 1,
            )
        )

    def flush() -> None:
        if not forwards:
            return
        while forwards:
            current = forwards[:batch_size]
            del forwards[:batch_size]
            actual_size = len(current)
            padded = [*current]
            while len(padded) < batch_size:
                padded.append(padded[-1])
            batch = (
                np.stack([item.sequence.reshape(-1) for item in padded]),
                np.zeros(batch_size, dtype=np.int64),
                {"book_data": np.stack([item.book for item in padded])},
            )
            log_probs = np.asarray(predict_log_probs(batch)).reshape(batch_size, -1)
            for item, row in zip(current, log_probs[:actual_size]):
                state = states[item.target_index]
                if item.kind == "sign":
                    state["sign_probabilities"] = _syntax_normalized_probabilities(
                        row, item.syntax_mask
                    )
                elif item.kind == "magnitude":
                    probabilities = _syntax_normalized_probabilities(
                        row, item.syntax_mask
                    )
                    state["magnitude_masses"][item.sign_token] = float(
                        np.sum(probabilities[item.semantic_mask])
                    )
                else:
                    probabilities = _syntax_normalized_probabilities(
                        row, item.syntax_mask
                    )
                    state["size_mass"] = float(
                        np.sum(probabilities[item.semantic_mask])
                    )

    for target_index, target_identity in enumerate(manifest["targets"]):
        dataset_index = int(target_identity["dataset_index"])
        sequence, raw_book = dataset.load_unmasked_sequence(dataset_index)
        if raw_book is None:
            raise ValueError("semantic validity evaluation requires model book inputs")
        sequence = np.asarray(sequence)
        raw_book = np.asarray(raw_book)
        semantic_book = np.asarray(
            prepare_model_book(
                raw_book,
                book_grid_levels=book_grid_levels,
                tick_size=tick_size,
            )
        )
        event_token = int(sequence[-1, event_position])
        event_matches = np.asarray(event_values)[np.asarray(event_tokens) == event_token]
        if event_matches.shape != (1,):
            raise ValueError(f"could not decode event type token {event_token}")
        event_type = int(event_matches[0])

        sign_sequence, _ = mask_validation_target(
            sequence,
            token_position=price_slice.start,
            message_factorization=factorization,
        )
        sign_semantic = semantic_mask(
            sign_sequence, semantic_book, price_slice.start
        )
        sign_tokens = np.flatnonzero(syntax_masks[price_slice.start] & sign_semantic)
        states[target_index] = {
            "event_type": event_type,
            "sign_tokens": sign_tokens,
            "sign_probabilities": None,
            "magnitude_masses": {},
            "size_mass": None,
        }
        forwards.append(
            _SemanticForward(
                sign_sequence,
                raw_book,
                syntax_masks[price_slice.start],
                sign_semantic,
                target_index,
                "sign",
            )
        )
        for sign_token in sign_tokens:
            magnitude_sequence, _ = mask_validation_target(
                sequence,
                token_position=price_slice.start + 1,
                message_factorization=factorization,
            )
            magnitude_sequence[-1, price_slice.start] = sign_token
            forwards.append(
                _SemanticForward(
                    magnitude_sequence,
                    raw_book,
                    syntax_masks[price_slice.start + 1],
                    semantic_mask(
                        magnitude_sequence,
                        semantic_book,
                        price_slice.start + 1,
                    ),
                    target_index,
                    "magnitude",
                    int(sign_token),
                )
            )
        if event_type != 1:
            size_sequence, _ = mask_validation_target(
                sequence,
                token_position=size_position,
                message_factorization=factorization,
            )
            size_sequence[-1, price_slice] = sequence[-1, reference_price_slice]
            forwards.append(
                _SemanticForward(
                    size_sequence,
                    raw_book,
                    syntax_masks[size_position],
                    semantic_mask(size_sequence, semantic_book, size_position),
                    target_index,
                    "size",
                )
            )
        if len(forwards) >= batch_size:
            flush()
    flush()

    masses: list[float] = []
    price_masses: list[float] = []
    size_masses: list[float] = []
    event_types: list[int] = []
    for target_index in range(len(manifest["targets"])):
        state = states[target_index]
        sign_probabilities = state["sign_probabilities"]
        price_mass = sum(
            sign_probabilities[sign_token] * state["magnitude_masses"][sign_token]
            for sign_token in state["sign_tokens"]
        )
        valid_mass = price_mass
        if state["event_type"] != 1:
            valid_mass *= state["size_mass"]
            size_masses.append(float(state["size_mass"]))
        else:
            size_masses.append(float("nan"))
        masses.append(float(np.clip(1.0 - valid_mass, 0.0, 1.0)))
        price_masses.append(float(price_mass))
        event_types.append(state["event_type"])
    return (
        np.asarray(masses, dtype=np.float64),
        np.asarray(price_masses, dtype=np.float64),
        np.asarray(size_masses, dtype=np.float64),
        np.arange(len(masses), dtype=np.int64),
        np.asarray(event_types, dtype=np.int64),
    )


def evaluate_validation_targets(
    *,
    dataset,
    manifest: Mapping[str, Any],
    batch_size: int,
    predict_log_probs: Callable[[tuple[Any, ...]], Any],
    book_grid_levels: int | None = None,
    tick_size: int = 100,
) -> ValidationTargetLosses:
    """Evaluate every predicted token in each manifest target message."""
    if batch_size <= 0:
        raise ValueError("validation batch_size must be positive")

    message_factorization = dataset.message_factorization
    validation_positions = predicted_token_positions(message_factorization)
    external_positions = external_positions_in_model_order(message_factorization)
    valid_mask_array = np.asarray(field_syntax_valid_masks())
    raw_losses: list[float] = []
    masked_losses: list[float] = []
    evaluated_positions: list[int] = []
    evaluated_target_indices: list[int] = []
    evaluated_event_types: list[int] = []
    batch_inputs: list[np.ndarray] = []
    batch_labels: list[int] = []
    batch_positions: list[int] = []
    batch_target_indices: list[int] = []
    batch_event_types: list[int] = []
    batch_books: list[np.ndarray] = []

    def flush_batch() -> None:
        if not batch_inputs:
            return
        actual_size = len(batch_inputs)
        while len(batch_inputs) < batch_size:
            batch_inputs.append(batch_inputs[-1])
            batch_labels.append(batch_labels[-1])
            batch_positions.append(batch_positions[-1])
            if batch_books:
                batch_books.append(batch_books[-1])

        inputs_array = np.stack(batch_inputs)
        labels_array = np.asarray(batch_labels, dtype=np.int64)
        if batch_books:
            batch = (
                inputs_array,
                labels_array,
                {"book_data": np.stack(batch_books)},
            )
        else:
            batch = (inputs_array, labels_array)

        log_probs = np.asarray(predict_log_probs(batch)).reshape(batch_size, -1)
        labels = labels_array[:actual_size]
        positions = np.asarray(batch_positions[:actual_size], dtype=np.int64)
        syntax_positions = external_positions[positions]
        raw, syntax_masked = validation_nll_from_log_probs(
            log_probs[:actual_size],
            labels,
            valid_mask_array[syntax_positions],
        )
        raw_losses.extend(raw.tolist())
        masked_losses.extend(syntax_masked.tolist())
        evaluated_positions.extend(positions.tolist())
        evaluated_target_indices.extend(batch_target_indices[:actual_size])
        evaluated_event_types.extend(batch_event_types[:actual_size])
        batch_inputs.clear()
        batch_labels.clear()
        batch_positions.clear()
        batch_target_indices.clear()
        batch_event_types.clear()
        batch_books.clear()

    event_type_values, event_type_tokens = dataset.vocab.ENCODING["event_type"]
    event_type_slice = model_field_slices(message_factorization)["event_type"]
    for target_index, target_identity in enumerate(manifest["targets"]):
        dataset_index = int(target_identity["dataset_index"])
        actual_identity = dataset.sequence_identity(dataset_index)
        for identity_key in ("file", "sequence_start", "target_message_index"):
            if actual_identity[identity_key] != target_identity[identity_key]:
                raise ValueError(
                    "validation subset manifest does not match the current dataset: "
                    f"{identity_key}"
                )

        sequence, book = dataset.load_unmasked_sequence(dataset_index)
        event_type_token = int(sequence[-1, event_type_slice.start])
        matches = np.asarray(event_type_values)[
            np.asarray(event_type_tokens) == event_type_token
        ]
        if matches.shape != (1,):
            raise ValueError(
                f"could not decode event type token {event_type_token} for validation target"
            )
        event_type = int(matches[0])
        for token_position in validation_positions:
            masked_sequence, label = mask_validation_target(
                sequence,
                token_position=token_position,
                message_factorization=message_factorization,
            )
            batch_inputs.append(masked_sequence.reshape(-1))
            batch_labels.append(label)
            batch_positions.append(token_position)
            batch_target_indices.append(target_index)
            batch_event_types.append(event_type)
            if book is not None:
                batch_books.append(book)
            if len(batch_inputs) == batch_size:
                flush_batch()
    flush_batch()

    # Semantic validity needs the model-facing book; message-only models
    # (book_grid_levels=None) report syntax-level metrics only.
    if message_factorization == "reference_first" and book_grid_levels is not None:
        semantic_masses = evaluate_semantic_invalid_masses(
            dataset=dataset,
            manifest=manifest,
            batch_size=batch_size,
            predict_log_probs=predict_log_probs,
            book_grid_levels=book_grid_levels,
            tick_size=tick_size,
        )
    else:
        semantic_masses = (None, None, None, None, None)
    return ValidationTargetLosses(
        raw_nll=np.asarray(raw_losses, dtype=np.float64),
        syntax_masked_nll=np.asarray(masked_losses, dtype=np.float64),
        token_positions=np.asarray(evaluated_positions, dtype=np.int64),
        target_indices=np.asarray(evaluated_target_indices, dtype=np.int64),
        event_types=np.asarray(evaluated_event_types, dtype=np.int64),
        semantic_invalid_mass=semantic_masses[0],
        semantic_price_valid_mass=semantic_masses[1],
        semantic_size_valid_mass=semantic_masses[2],
        semantic_target_indices=semantic_masses[3],
        semantic_event_types=semantic_masses[4],
    )


def _perplexity(nll: float) -> float:
    if nll > float(np.log(np.finfo(np.float64).max)):
        return float("inf")
    return float(np.exp(nll))


def _add_metric_pair(metrics: dict[str, float], prefix: str, nll: float) -> None:
    metrics[f"{prefix}/nll"] = float(nll)
    metrics[f"{prefix}/perplexity"] = _perplexity(nll)


def aggregate_validation_losses(
    *,
    raw_nll: Sequence[float],
    syntax_masked_nll: Sequence[float],
    token_positions: Sequence[int],
    target_indices: Sequence[int] | None = None,
    event_types: Sequence[int] | None = None,
    message_factorization: str = REFERENCE_LAST,
) -> dict[str, float]:
    """Aggregate token NLLs into online-validation metrics."""
    raw = np.asarray(raw_nll, dtype=np.float64)
    masked = np.asarray(syntax_masked_nll, dtype=np.float64)
    positions = np.asarray(token_positions, dtype=np.int64)
    if raw.ndim != 1 or masked.ndim != 1 or positions.ndim != 1:
        raise ValueError(
            "validation losses and token_positions must be one-dimensional"
        )
    if not (len(raw) == len(masked) == len(positions)) or len(raw) == 0:
        raise ValueError(
            "validation losses and token_positions must have equal non-zero length"
        )
    if (target_indices is None) != (event_types is None):
        raise ValueError("target_indices and event_types must be provided together")

    targets = None
    events = None
    if target_indices is not None and event_types is not None:
        targets = np.asarray(target_indices, dtype=np.int64)
        events = np.asarray(event_types, dtype=np.int64)
        if targets.ndim != 1 or events.ndim != 1:
            raise ValueError("target_indices and event_types must be one-dimensional")
        if not (len(targets) == len(events) == len(raw)):
            raise ValueError(
                "target_indices and event_types must align with validation losses"
            )

    fields = _fields_for_positions(positions, message_factorization)
    excluded = sorted(set(fields) & _EXCLUDED_VALIDATION_FIELDS)
    if excluded:
        raise ValueError(
            f"absolute-time fields are excluded from validation: {excluded}"
        )

    metrics: dict[str, float] = {}
    _add_metric_pair(metrics, "val", float(np.mean(raw)))
    _add_metric_pair(metrics, "val/syntax_masked", float(np.mean(masked)))
    metrics["val/nll_syntax_masked"] = metrics.pop("val/syntax_masked/nll")
    metrics["val/perplexity_syntax_masked"] = metrics.pop(
        "val/syntax_masked/perplexity"
    )
    syntax_gaps = raw - masked
    if np.any(syntax_gaps < -1e-10):
        raise ValueError("syntax-masked NLL cannot exceed raw NLL")
    metrics["val/invalid_probability_mass"] = float(
        np.mean(1.0 - np.exp(-np.maximum(syntax_gaps, 0.0)))
    )

    for field in Message_Tokenizer.FIELDS:
        field_mask = fields == field
        if not np.any(field_mask):
            continue
        prefix = f"val/field/{field}"
        _add_metric_pair(metrics, prefix, float(np.mean(raw[field_mask])))
        metrics[f"{prefix}/nll_syntax_masked"] = float(np.mean(masked[field_mask]))
        metrics[f"{prefix}/perplexity_syntax_masked"] = _perplexity(
            metrics[f"{prefix}/nll_syntax_masked"]
        )

    if targets is not None and events is not None:
        for event_type, event_name in EVENT_TYPE_NAMES.items():
            event_mask = events == event_type
            if not np.any(event_mask):
                continue
            event_prefix = f"val/event/{event_name}"
            metrics[f"{event_prefix}/message_count"] = int(
                len(np.unique(targets[event_mask]))
            )
            for field in _EVENT_PANEL_FIELDS:
                field_mask = event_mask & (fields == field)
                if np.any(field_mask):
                    metrics[f"{event_prefix}/field/{field}/nll"] = float(
                        np.mean(raw[field_mask])
                    )
    return metrics


def _summarize_mask(
    losses: ValidationTargetLosses,
    fields: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    if not np.any(mask):
        raise ValueError("cannot summarize an empty target selection")
    selected_fields = fields[mask]
    selected_losses = losses.raw_nll[mask]
    field_nll = {
        field: float(np.mean(selected_losses[selected_fields == field]))
        for field in Message_Tokenizer.FIELDS
        if np.any(selected_fields == field)
    }
    non_reference = ~np.isin(selected_fields, tuple(REFERENCE_FIELDS))
    return {
        "nll": float(np.mean(selected_losses)),
        "reference_excluded_nll": float(np.mean(selected_losses[non_reference])),
        "field_nll": field_nll,
    }


def summarize_target_losses(
    losses: ValidationTargetLosses,
    *,
    message_factorization: str,
) -> dict[str, Any]:
    """Aggregate retained losses overall and by observed event type."""
    lengths = {
        len(losses.raw_nll),
        len(losses.syntax_masked_nll),
        len(losses.token_positions),
        len(losses.target_indices),
        len(losses.event_types),
    }
    if lengths == {0} or len(lengths) != 1:
        raise ValueError("target loss arrays must have equal non-zero length")
    if not np.all(np.isfinite(losses.raw_nll)):
        raise ValueError("raw NLL contains non-finite values")

    fields = _fields_for_positions(losses.token_positions, message_factorization)
    all_mask = np.ones(len(losses.raw_nll), dtype=bool)
    by_event_type: dict[str, Any] = {}
    for event_type, name in EVENT_TYPE_NAMES.items():
        event_mask = losses.event_types == event_type
        if not np.any(event_mask):
            continue
        summary = _summarize_mask(losses, fields, event_mask)
        summary["message_count"] = int(
            len(np.unique(losses.target_indices[event_mask]))
        )
        by_event_type[name] = summary

    if losses.semantic_invalid_mass is not None:
        if (
            losses.semantic_price_valid_mass is None
            or losses.semantic_size_valid_mass is None
            or losses.semantic_target_indices is None
            or losses.semantic_event_types is None
        ):
            raise ValueError("semantic validity arrays must be provided together")
        semantic_masses = np.asarray(losses.semantic_invalid_mass, dtype=np.float64)
        price_masses = np.asarray(losses.semantic_price_valid_mass, dtype=np.float64)
        size_masses = np.asarray(
            losses.semantic_size_valid_mass,
            dtype=np.float64,
        )
        semantic_targets = np.asarray(losses.semantic_target_indices, dtype=np.int64)
        semantic_events = np.asarray(losses.semantic_event_types, dtype=np.int64)
        if not (
            len(semantic_masses)
            == len(price_masses)
            == len(size_masses)
            == len(semantic_targets)
            == len(semantic_events)
        ):
            raise ValueError("semantic validity arrays must have equal lengths")
        if len(semantic_masses):
            overall_semantic_mass = float(np.mean(semantic_masses))
            overall_price_mass = float(np.mean(price_masses))
            size_present = np.isfinite(size_masses)
            overall_size_mass = (
                float(np.mean(size_masses[size_present]))
                if np.any(size_present)
                else None
            )
            for event_type, name in EVENT_TYPE_NAMES.items():
                event_mask = semantic_events == event_type
                if np.any(event_mask):
                    by_event_type[name]["semantic_invalid_mass"] = float(
                        np.mean(semantic_masses[event_mask])
                    )
                    by_event_type[name]["semantic_price_valid_mass"] = float(
                        np.mean(price_masses[event_mask])
                    )
                    event_size_masses = size_masses[event_mask]
                    event_size_present = np.isfinite(event_size_masses)
                    if np.any(event_size_present):
                        by_event_type[name][
                            "semantic_size_valid_mass"
                        ] = float(np.mean(event_size_masses[event_size_present]))
        else:
            overall_semantic_mass = None
            overall_price_mass = None
            overall_size_mass = None
    else:
        overall_semantic_mass = None
        overall_price_mass = None
        overall_size_mass = None

    summary = {
        "message_count": int(len(np.unique(losses.target_indices))),
        "overall": _summarize_mask(losses, fields, all_mask),
        "by_event_type": by_event_type,
    }
    if overall_semantic_mass is not None:
        summary["overall"]["semantic_invalid_mass"] = overall_semantic_mass
        summary["overall"]["semantic_price_valid_mass"] = overall_price_mass
        if overall_size_mass is not None:
            summary["overall"][
                "semantic_size_valid_mass"
            ] = overall_size_mass
    return summary


def save_target_loss_artifact(
    output_root: Path,
    *,
    manifest: Mapping[str, Any],
    losses: ValidationTargetLosses,
    summary: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    arrays = {
        "raw_nll": losses.raw_nll,
        "syntax_masked_nll": losses.syntax_masked_nll,
        "token_positions": losses.token_positions,
        "target_indices": losses.target_indices,
        "event_types": losses.event_types,
    }
    if losses.semantic_invalid_mass is not None:
        arrays.update(
            semantic_invalid_mass=losses.semantic_invalid_mass,
            semantic_price_valid_mass=losses.semantic_price_valid_mass,
            semantic_size_valid_mass=losses.semantic_size_valid_mass,
            semantic_target_indices=losses.semantic_target_indices,
            semantic_event_types=losses.semantic_event_types,
        )
    np.savez_compressed(output_root / "target_losses.npz", **arrays)
    for name, value in (
        ("manifest.json", manifest),
        ("summary.json", summary),
        ("provenance.json", provenance),
    ):
        (output_root / name).write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def load_target_loss_artifact(
    output_root: Path,
) -> tuple[dict[str, Any], ValidationTargetLosses]:
    manifest = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))
    with np.load(output_root / "target_losses.npz", allow_pickle=False) as arrays:
        semantic = (
            arrays["semantic_invalid_mass"],
            arrays["semantic_price_valid_mass"],
            arrays["semantic_size_valid_mass"],
            arrays["semantic_target_indices"],
            arrays["semantic_event_types"],
        ) if "semantic_invalid_mass" in arrays.files else (None, None, None, None, None)
        losses = ValidationTargetLosses(
            raw_nll=arrays["raw_nll"],
            syntax_masked_nll=arrays["syntax_masked_nll"],
            token_positions=arrays["token_positions"],
            target_indices=arrays["target_indices"],
            event_types=arrays["event_types"],
            semantic_invalid_mass=semantic[0],
            semantic_price_valid_mass=semantic[1],
            semantic_size_valid_mass=semantic[2],
            semantic_target_indices=semantic[3],
            semantic_event_types=semantic[4],
        )
    return manifest, losses
