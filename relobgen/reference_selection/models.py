"""Score-only heads for selecting a live resting-order reference."""

from __future__ import annotations

import operator
from typing import Any, Mapping

import jax
import jax.numpy as jnp
from flax import linen as nn

from relobgen.replayability.validity import SIZE_REFERENCE_CAP
from relobgen.tokenization import encoding as token_encoding


SCORE_REFERENCE_TOKEN_WIDTH = 8
_TIME_S_REFERENCE_TOKENS = 2
_TIME_NS_REFERENCE_TOKENS = 3


def encode_score_reference_tokens(
    absolute_price: Any,
    remaining_size: Any,
    time_s: Any,
    time_ns: Any,
    *,
    anchor_mid_price: Any,
    tick_size: int,
    encoding: Mapping[str, Any],
) -> jax.Array:
    """Encode candidate features for selection-head scoring only.

    The returned final axis is ``[price_ref(2), size_ref(1), time_s_ref(2),
    time_ns_ref(3)]``.  Its relative price uses the supplied pre-message
    anchor, which is intentionally distinct from the current-mid path used by
    later reference forcing and injection.
    """
    try:
        tick_size = operator.index(tick_size)
    except TypeError as exc:
        raise ValueError("tick_size must be a positive integer") from exc
    if tick_size <= 0:
        raise ValueError("tick_size must be a positive integer")

    absolute_price = jnp.asarray(absolute_price)
    anchor_mid_price = jnp.asarray(anchor_mid_price)
    if (
        anchor_mid_price.ndim > 0
        and anchor_mid_price.shape == absolute_price.shape[:-1]
    ):
        anchor_mid_price = anchor_mid_price[..., None]

    try:
        (
            absolute_price,
            remaining_size,
            time_s,
            time_ns,
            anchor_mid_price,
        ) = jnp.broadcast_arrays(
            absolute_price,
            jnp.asarray(remaining_size),
            jnp.asarray(time_s),
            jnp.asarray(time_ns),
            anchor_mid_price,
        )
    except ValueError as exc:
        raise ValueError(
            "score reference fields must have broadcast-compatible shapes"
        ) from exc

    relative_price = jnp.clip(
        (absolute_price - anchor_mid_price) // tick_size,
        -999,
        999,
    )
    capped_size = jnp.minimum(remaining_size, SIZE_REFERENCE_CAP)

    def split(
        values: jax.Array, token_count: int, *, with_sign: bool
    ) -> jax.Array:
        flat_values = values.reshape(-1)
        parts = jax.vmap(
            lambda value: token_encoding.split_field(
                value, token_count, 3, with_sign
            )
        )(flat_values)
        return parts.reshape(values.shape + (token_count + int(with_sign),))

    price_parts = split(relative_price, 1, with_sign=True)
    price_tokens = jnp.stack(
        (
            token_encoding.encode(price_parts[..., 0], *encoding["sign"]),
            token_encoding.encode(price_parts[..., 1], *encoding["price"]),
        ),
        axis=-1,
    )
    size_tokens = token_encoding.encode(capped_size, *encoding["size"])[..., None]
    time_s_tokens = token_encoding.encode(
        split(time_s, _TIME_S_REFERENCE_TOKENS, with_sign=False),
        *encoding["time"],
    )
    time_ns_tokens = token_encoding.encode(
        split(time_ns, _TIME_NS_REFERENCE_TOKENS, with_sign=False),
        *encoding["time"],
    )
    tokens = jnp.concatenate(
        (price_tokens, size_tokens, time_s_tokens, time_ns_tokens), axis=-1
    )
    if tokens.shape[-1] != SCORE_REFERENCE_TOKEN_WIDTH:
        raise AssertionError("score reference token layout must be exactly 8 tokens")
    return tokens.astype(jnp.int32)


def _validate_selection_dimensions(d_model: int, d_selection: int) -> None:
    if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model <= 0:
        raise ValueError("d_model must be a positive integer")
    if (
        not isinstance(d_selection, int)
        or isinstance(d_selection, bool)
        or d_selection <= 0
    ):
        raise ValueError("d_selection must be a positive integer")


class QueryHead(nn.Module):
    """Map pre-message state and mid displacement to one selection query."""

    d_model: int
    d_selection: int = 128

    @nn.compact
    def __call__(self, h_t: jax.Array, delta_mid_ticks: jax.Array) -> jax.Array:
        _validate_selection_dimensions(self.d_model, self.d_selection)
        h_t = jnp.asarray(h_t)
        if h_t.ndim != 2 or h_t.shape[-1] != self.d_model:
            raise ValueError(f"h_t must have shape [B, {self.d_model}]")

        delta_mid_ticks = jnp.asarray(delta_mid_ticks)
        if delta_mid_ticks.ndim == 1:
            delta_mid_ticks = delta_mid_ticks[:, None]
        elif delta_mid_ticks.ndim != 2 or delta_mid_ticks.shape[1] != 1:
            raise ValueError("delta_mid_ticks must have shape [B] or [B, 1]")
        if delta_mid_ticks.shape[0] != h_t.shape[0]:
            raise ValueError("h_t and delta_mid_ticks must share their batch size")

        dtype = jnp.result_type(h_t.dtype, jnp.float32)
        normalized_hidden = nn.LayerNorm(name="hidden_norm")(h_t.astype(dtype))
        mid_features = nn.gelu(
            nn.Dense(self.d_model, name="mid_projection")(
                delta_mid_ticks.astype(dtype)
            )
        )
        query = nn.Dense(self.d_selection, name="query_projection")(
            jnp.concatenate((normalized_hidden, mid_features), axis=-1)
        )
        return nn.LayerNorm(name="query_norm")(query)


class OrderHead(nn.Module):
    """Map already-projected eight-token reference candidates to keys."""

    d_model: int
    d_selection: int = 128

    @nn.compact
    def __call__(self, order_token_states: jax.Array) -> jax.Array:
        _validate_selection_dimensions(self.d_model, self.d_selection)
        order_token_states = jnp.asarray(order_token_states)
        if (
            order_token_states.ndim != 4
            or order_token_states.shape[-2] != SCORE_REFERENCE_TOKEN_WIDTH
            or order_token_states.shape[-1] != self.d_model
        ):
            raise ValueError(
                "order_token_states must have shape [B, C, 8, d_model]"
            )

        flattened = order_token_states.reshape(
            order_token_states.shape[:2]
            + (SCORE_REFERENCE_TOKEN_WIDTH * self.d_model,)
        )
        hidden = nn.gelu(
            nn.Dense(self.d_model, name="candidate_projection")(flattened)
        )
        key = nn.Dense(self.d_selection, name="key_projection")(hidden)
        return nn.LayerNorm(name="key_norm")(key)


class CandidateSelectionHead(nn.Module):
    """Score eligible reference candidates without sampling or normalization."""

    d_model: int
    d_selection: int = 128

    def setup(self) -> None:
        _validate_selection_dimensions(self.d_model, self.d_selection)
        self.query_head = QueryHead(
            self.d_model, self.d_selection, name="query_head"
        )
        self.order_head = OrderHead(
            self.d_model, self.d_selection, name="order_head"
        )

    def __call__(
        self,
        h_t: jax.Array,
        delta_mid_ticks: jax.Array,
        order_token_states: jax.Array,
        candidate_mask: jax.Array,
    ) -> jax.Array:
        order_token_states = jnp.asarray(order_token_states)
        candidate_mask = jnp.asarray(candidate_mask, dtype=bool)
        if candidate_mask.ndim != 2:
            raise ValueError("candidate_mask must have shape [B, C]")
        if (
            order_token_states.ndim != 4
            or candidate_mask.shape != order_token_states.shape[:2]
        ):
            raise ValueError("candidate_mask must match order_token_states [B, C]")

        keys = self.encode_order_keys(order_token_states)
        return self.score_cached_keys(h_t, delta_mid_ticks, keys, candidate_mask)

    def encode_order_keys(self, order_token_states: jax.Array) -> jax.Array:
        """Encode projected eight-token reference rows into final cache keys."""
        return self.order_head(order_token_states)

    def score_cached_keys(
        self,
        h_t: jax.Array,
        delta_mid_ticks: jax.Array,
        cached_keys: jax.Array,
        candidate_mask: jax.Array,
    ) -> jax.Array:
        """Score final cached keys and hard-mask ineligible candidates."""
        cached_keys = jnp.asarray(cached_keys)
        candidate_mask = jnp.asarray(candidate_mask, dtype=bool)
        if candidate_mask.ndim != 2:
            raise ValueError("candidate_mask must have shape [B, C]")
        if (
            cached_keys.ndim != 3
            or cached_keys.shape[-1] != self.d_selection
            or candidate_mask.shape != cached_keys.shape[:2]
        ):
            raise ValueError("candidate_mask must match cached_keys [B, C]")
        query = self.query_head(h_t, delta_mid_ticks)
        logits = jnp.einsum("bd,bcd->bc", query, cached_keys) / jnp.sqrt(
            jnp.asarray(
                self.d_selection, dtype=cached_keys.dtype
            )
        )
        return jnp.where(candidate_mask, logits, -jnp.inf)
