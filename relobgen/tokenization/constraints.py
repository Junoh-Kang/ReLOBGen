"""Syntax-valid token constraints derived from the LOBS5 message schema."""

from __future__ import annotations

from functools import cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from relobgen.tokenization import encoding as token_encoding
from relobgen.tokenization.decoding import decode_message
from relobgen.tokenization.encoding import Message_Tokenizer, Vocab
from relobgen.tokenization.message_factorization import (
    REFERENCE_FIRST,
    model_field_slices,
    to_external_order,
)
from relobgen.tokenization.message_schema import FIELD_SPECS, external_field_slice
from relobgen.replayability.validity import (
    is_non_marketable_add_price,
    valid_modify_size,
)


@cache
def field_syntax_valid_masks(vocab: Vocab | None = None) -> jax.Array:
    """Return the valid vocabulary tokens for every external message position."""
    vocab = Vocab() if vocab is None else vocab
    positions: list[list[int]] = []
    for field in FIELD_SPECS:
        start = external_field_slice(field.name).start
        for offset, decoder_key in enumerate(field.token_codecs):
            for token in vocab.ENCODING[decoder_key][1]:
                positions.append([start + offset, token])

    indices = tuple(jnp.asarray(positions).T)
    constraints = jnp.zeros((Message_Tokenizer.MSG_LEN, len(vocab)), dtype=bool)
    constraints = constraints.at[indices].set(True)
    constraints = constraints.at[:, vocab.MASK_TOK].set(False)
    constraints = constraints.at[:, vocab.HIDDEN_TOK].set(False)
    constraints = constraints.at[:, vocab.NA_TOK].set(False)
    return constraints.at[Message_Tokenizer.NEW_MSG_LEN :, vocab.NA_TOK].set(True)


def field_semantic_valid_mask_at(
    message_context,
    book_context,
    *,
    token_position: int,
    message_factorization: str,
    book_grid_levels: int,
    vocab: Vocab | None = None,
) -> jax.Array:
    """Return a semantic-valid vocabulary mask for one message position.

    ``message_context`` is a flat model-native token context. Its final 22
    tokens are the message currently being completed. ``book_context`` is a
    model-native book context whose final row is the pre-message book. The
    result is a boolean vocabulary mask: ``True`` means semantically valid.
    Syntax constraints are intentionally not included here. Positions without a
    semantic constraint return an all-true mask.
    """
    if message_factorization != REFERENCE_FIRST:
        raise ValueError(
            "semantic validity masking requires message_factorization="
            f"{REFERENCE_FIRST!r}, got {message_factorization!r}"
        )

    vocab = Vocab() if vocab is None else vocab
    message = np.asarray(message_context)[-Message_Tokenizer.MSG_LEN :]
    book = np.asarray(book_context)[-1]
    slices = model_field_slices(message_factorization)
    decoded = decode_message(
        to_external_order(message, message_factorization), vocab.ENCODING
    )
    event_type = decoded.event_type
    direction = decoded.direction

    price_slice = slices["price"]
    size_slice = slices["size"]
    if token_position == price_slice.start:
        valid_prices = _valid_prices(
            book, event_type, direction, decoded.price_ref, book_grid_levels, vocab
        )
        return _price_sign_mask(valid_prices, vocab)
    if token_position == price_slice.start + 1:
        valid_prices = _valid_prices(
            book, event_type, direction, decoded.price_ref, book_grid_levels, vocab
        )
        sign = int(
            token_encoding.decode(
                message[price_slice.start], *vocab.ENCODING["sign"]
            )
        )
        return _price_magnitude_mask(valid_prices, sign, vocab)
    if token_position == size_slice.start:
        if event_type == 1:
            return jnp.ones((len(vocab),), dtype=bool)
        return _size_mask(event_type, decoded.size_ref, vocab)
    return jnp.ones((len(vocab),), dtype=bool)


@cache
def _rollout_mask_constants() -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    int,
]:
    """Return vocabulary constants used by exact-state rollout masking."""
    vocab = Vocab()
    price_values, price_token_ids = vocab.ENCODING["price"]
    canonical_price = np.asarray(price_values) >= 0
    canonical_prices = np.asarray(price_values)[canonical_price]
    canonical_price_token_ids = np.asarray(price_token_ids)[canonical_price]
    all_prices = np.concatenate((-canonical_prices[:0:-1], canonical_prices))
    size_values, size_token_ids = vocab.ENCODING["size"]
    sign_values, sign_token_ids = vocab.ENCODING["sign"]
    return (
        jnp.asarray(all_prices),
        jnp.asarray(canonical_price_token_ids),
        jnp.asarray(size_values),
        jnp.asarray(size_token_ids),
        jnp.asarray(sign_values),
        jnp.asarray(sign_token_ids),
        len(vocab),
    )


_ROLLOUT_MASK_CONSTANTS = _rollout_mask_constants()


def _decode_signed_model_field(
    message: jax.Array,
    field_slice: slice,
    encoder,
) -> jax.Array:
    sign = token_encoding.decode(
        message[field_slice.start], *encoder["sign"]
    )
    magnitude = token_encoding.decode(
        message[field_slice.start + 1 : field_slice.stop], *encoder["price"]
    )
    return token_encoding.combine_field(magnitude, 3, sign)


def _exact_rollout_price_validity(
    all_prices: jax.Array,
    *,
    event_type: jax.Array,
    direction: jax.Array,
    price_ref: jax.Array,
    mid_price: jax.Array,
    tick_size: jax.Array,
    best_bid: jax.Array,
    best_ask: jax.Array,
) -> jax.Array:
    """Return validity of every canonical relative price in rollout state."""
    add_valid = is_non_marketable_add_price(
        all_prices,
        direction=direction,
        mid_price=mid_price,
        tick_size=tick_size,
        best_bid=best_bid,
        best_ask=best_ask,
    )
    return jnp.where(event_type == 1, add_valid, all_prices == price_ref)


@partial(jax.jit, static_argnames=("token_position",))
def rollout_semantic_valid_mask_at(
    message_context: jax.Array,
    *,
    token_position: int,
    encoder,
    mid_price: jax.Array,
    tick_size: jax.Array,
    best_bid: jax.Array,
    best_ask: jax.Array,
) -> jax.Array:
    """Return an exact-state semantic mask at a constrained rollout position.

    Unlike :func:`field_semantic_valid_mask_at`, this path never converts a
    device context to NumPy. It is for rollout inference only: its quote inputs
    come from the same ``RolloutStepState`` used by candidate validity.
    """
    field_slices = model_field_slices(REFERENCE_FIRST)
    message = message_context[-Message_Tokenizer.MSG_LEN :]
    event_type = token_encoding.decode(
        message[field_slices["event_type"].start], *encoder["event_type"]
    )
    direction = token_encoding.decode(
        message[field_slices["direction"].start], *encoder["direction"]
    )
    price_slice = field_slices["price"]
    size_slice = field_slices["size"]
    (
        all_prices,
        canonical_price_token_ids,
        size_values,
        size_token_ids,
        sign_values,
        sign_token_ids,
        vocab_size,
    ) = _ROLLOUT_MASK_CONSTANTS

    if token_position == price_slice.start:
        price_ref = _decode_signed_model_field(
            message, field_slices["price_ref"], encoder
        )
        valid_prices = _exact_rollout_price_validity(
            all_prices,
            event_type=event_type,
            direction=direction,
            price_ref=price_ref,
            mid_price=mid_price,
            tick_size=tick_size,
            best_bid=best_bid,
            best_ask=best_ask,
        )
        sign_allowed = jnp.where(
            sign_values == -1,
            jnp.any(jnp.logical_and(valid_prices, all_prices <= 0)),
            jnp.where(
                sign_values == 1,
                jnp.any(jnp.logical_and(valid_prices, all_prices > 0)),
                False,
            ),
        )
        return jnp.zeros((vocab_size,), dtype=bool).at[sign_token_ids].set(
            sign_allowed
        )

    if token_position == price_slice.start + 1:
        price_ref = _decode_signed_model_field(
            message, field_slices["price_ref"], encoder
        )
        valid_prices = _exact_rollout_price_validity(
            all_prices,
            event_type=event_type,
            direction=direction,
            price_ref=price_ref,
            mid_price=mid_price,
            tick_size=tick_size,
            best_bid=best_bid,
            best_ask=best_ask,
        )
        sign = token_encoding.decode(message[price_slice.start], *encoder["sign"])
        matching = jnp.logical_and(
            valid_prices,
            jnp.where(all_prices <= 0, -1, 1) == sign,
        )
        canonical_valid = jnp.zeros(
            (canonical_price_token_ids.shape[0],), dtype=bool
        ).at[jnp.abs(all_prices)].max(matching)
        return jnp.zeros((vocab_size,), dtype=bool).at[
            canonical_price_token_ids
        ].set(canonical_valid)

    if token_position == size_slice.start:
        size_ref = token_encoding.decode(
            message[field_slices["size_ref"].start], *encoder["size"]
        )
        allowed = valid_modify_size(
            size_values,
            event_type=event_type,
            size_ref=size_ref,
        )
        modify_mask = jnp.zeros((vocab_size,), dtype=bool).at[size_token_ids].set(
            allowed
        )
        return jnp.where(
            event_type == 1,
            jnp.ones((vocab_size,), dtype=bool),
            modify_mask,
        )

    return jnp.ones((vocab_size,), dtype=bool)


def _valid_prices(
    book: np.ndarray,
    event_type: int,
    direction: int,
    reference_price: int,
    book_grid_levels: int,
    vocab: Vocab,
) -> np.ndarray:
    price_values = np.asarray(vocab.ENCODING["price"][0], dtype=np.int64)
    price_values = price_values[price_values >= 0]
    all_prices = np.concatenate((-price_values[:0:-1], price_values))
    if event_type == 1:
        anchor = _best_opposite_quote(book, direction, book_grid_levels)
        if anchor is None:
            return all_prices
        if direction == 0:
            return all_prices[all_prices > anchor]
        return all_prices[all_prices < anchor]

    return np.asarray([reference_price], dtype=np.int64)


def _best_opposite_quote(
    book: np.ndarray,
    direction: int,
    book_grid_levels: int,
) -> int | None:
    grid = book[1:]
    if direction == 0:
        candidates = np.flatnonzero(grid > 0)
        slot = int(candidates[-1]) if candidates.size else None
    else:
        candidates = np.flatnonzero(grid < 0)
        slot = int(candidates[0]) if candidates.size else None
    if slot is None:
        return None
    return slot - book_grid_levels // 2


def _price_sign_mask(valid_prices: np.ndarray, vocab: Vocab) -> jnp.ndarray:
    signs = np.where(valid_prices <= 0, -1, 1)
    return _mask_for_values("sign", np.unique(signs), vocab)


def _price_magnitude_mask(
    valid_prices: np.ndarray,
    sign: int,
    vocab: Vocab,
) -> jnp.ndarray:
    matching = valid_prices[np.where(valid_prices <= 0, -1, 1) == sign]
    return _mask_for_values("price", np.abs(matching), vocab)


def _size_mask(event_type: int, size_ref: int, vocab: Vocab) -> jnp.ndarray:
    if event_type not in (2, 3, 4):
        return jnp.ones((len(vocab),), dtype=bool)
    size_values = np.asarray(vocab.ENCODING["size"][0], dtype=np.int64)
    allowed = valid_modify_size(
        jnp.asarray(size_values),
        event_type=jnp.asarray(event_type),
        size_ref=jnp.asarray(size_ref),
    )
    return _mask_for_values("size", size_values[np.asarray(allowed)], vocab)


def _mask_for_values(field: str, allowed_values: np.ndarray, vocab: Vocab) -> jnp.ndarray:
    values, token_ids = vocab.ENCODING[field]
    allowed = np.isin(np.asarray(values), np.asarray(allowed_values))
    mask = np.zeros(len(vocab), dtype=bool)
    mask[np.asarray(token_ids)[allowed]] = True
    return jnp.asarray(mask)
