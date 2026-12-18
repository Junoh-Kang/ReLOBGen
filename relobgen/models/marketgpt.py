"""JAX/Flax port of the official MarketGPT decoder.

Ports ``equities/fast_model.py`` from aaron-wheeler/MarketGPT, pinned at
``third_party/MarketGPT``: pre-norm RMSNorm, interleaved RoPE, bias-free causal
multi-head attention, SwiGLU feed-forward, tied input/output embedding, and the
official initialization. Inputs are message tokens only; a sink token is
prepended so that the output at position ``i`` predicts input token ``i``.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn

from relobgen.tokenization.encoding import Vocab

SINK_TOKEN = Vocab.HIDDEN_TOK
ROPE_THETA = 10000.0
NORM_EPS = 1e-5
INIT_STD = 0.02
DEFAULT_QUERY_CHUNK_SIZE = 1024


def feed_forward_hidden_dim(d_model: int, multiple_of: int) -> int:
    """Return the official SwiGLU hidden width."""
    hidden_dim = int(2 * (4 * d_model) / 3)
    return multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)


def with_sink(tokens: jax.Array) -> jax.Array:
    """Prepend the sink token to a ``[batch, length]`` token array."""
    sink = jnp.full((tokens.shape[0], 1), SINK_TOKEN, dtype=tokens.dtype)
    return jnp.concatenate([sink, tokens], axis=1)


def rope_frequencies(head_dim: int, positions: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return RoPE cosine/sine tables ``[length, head_dim // 2]``."""
    exponents = jnp.arange(0, head_dim, 2)[: head_dim // 2].astype(jnp.float32) / head_dim
    frequencies = 1.0 / (ROPE_THETA**exponents)
    angles = jnp.outer(positions.astype(jnp.float32), frequencies)
    return jnp.cos(angles), jnp.sin(angles)


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Rotate interleaved (real, imaginary) pairs of ``[batch, length, heads, dim]``."""
    pairs = x.astype(jnp.float32).reshape(*x.shape[:-1], -1, 2)
    real, imaginary = pairs[..., 0], pairs[..., 1]
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    rotated = jnp.stack(
        [real * cos - imaginary * sin, real * sin + imaginary * cos],
        axis=-1,
    )
    return rotated.reshape(x.shape).astype(x.dtype)


def causal_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    q_positions: jax.Array,
    *,
    dropout_rate: float,
    dropout_rng: jax.Array | None,
    query_chunk_size: int,
) -> jax.Array:
    """Causal softmax attention, chunked over queries to bound score memory.

    ``q`` is ``[batch, q_len, heads, dim]`` and ``k``/``v`` are
    ``[batch, k_len, heads, dim]``. Key ``j`` is visible to a query at absolute
    position ``p`` iff ``j <= p``.
    """
    batch, q_len, heads, head_dim = q.shape
    key_positions = jnp.arange(k.shape[1])
    use_dropout = dropout_rng is not None and dropout_rate > 0.0

    def attend(q_chunk: jax.Array, positions: jax.Array, rng: jax.Array) -> jax.Array:
        scores = jnp.einsum("bqhd,bkhd->bhqk", q_chunk, k) / math.sqrt(head_dim)
        visible = positions[:, None] >= key_positions[None, :]
        scores = jnp.where(visible[None, None], scores.astype(jnp.float32), -jnp.inf)
        probabilities = jax.nn.softmax(scores, axis=-1).astype(q.dtype)
        if use_dropout:
            keep = jax.random.bernoulli(rng, 1.0 - dropout_rate, probabilities.shape)
            probabilities = jnp.where(keep, probabilities / (1.0 - dropout_rate), 0.0)
        return jnp.einsum("bhqk,bkhd->bqhd", probabilities, v)

    if q_len <= query_chunk_size:
        rng = dropout_rng if use_dropout else jax.random.PRNGKey(0)
        return attend(q, q_positions, rng)

    n_chunks = -(-q_len // query_chunk_size)
    padding = n_chunks * query_chunk_size - q_len
    q_padded = jnp.pad(q, ((0, 0), (0, padding), (0, 0), (0, 0)))
    positions_padded = jnp.pad(q_positions, (0, padding))
    q_chunks = q_padded.reshape(batch, n_chunks, query_chunk_size, heads, head_dim)
    q_chunks = q_chunks.transpose(1, 0, 2, 3, 4)
    position_chunks = positions_padded.reshape(n_chunks, query_chunk_size)
    rngs = jax.random.split(
        dropout_rng if use_dropout else jax.random.PRNGKey(0),
        n_chunks,
    )
    # Rematerialize each chunk so the backward pass of the map does not stack
    # every chunk's [batch, heads, chunk, k_len] scores at once.
    attend_chunk = jax.checkpoint(lambda args: attend(*args))
    outputs = jax.lax.map(attend_chunk, (q_chunks, position_chunks, rngs))
    outputs = outputs.transpose(1, 0, 2, 3, 4).reshape(
        batch, n_chunks * query_chunk_size, heads, head_dim
    )
    return outputs[:, :q_len]


class RMSNorm(nn.Module):
    dim: int
    eps: float = NORM_EPS

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        weight = self.param("weight", nn.initializers.ones, (self.dim,))
        x32 = x.astype(jnp.float32)
        normed = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + self.eps)
        return normed.astype(x.dtype) * weight


class Attention(nn.Module):
    d_model: int
    n_heads: int
    n_layers: int
    dropout: float
    training: bool
    query_chunk_size: int

    @nn.compact
    def __call__(self, x, positions, kv_cache=None, cache_index=None):
        batch, length, _ = x.shape
        head_dim = self.d_model // self.n_heads

        def projection(name: str, std: float) -> nn.Dense:
            return nn.Dense(
                self.d_model,
                use_bias=False,
                kernel_init=nn.initializers.normal(std),
                name=name,
            )

        shape = (batch, length, self.n_heads, head_dim)
        q = projection("wq", INIT_STD)(x).reshape(shape)
        k = projection("wk", INIT_STD)(x).reshape(shape)
        v = projection("wv", INIT_STD)(x).reshape(shape)
        cos, sin = rope_frequencies(head_dim, positions)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        new_cache = None
        if kv_cache is not None:
            key_cache, value_cache = kv_cache
            start = (0, cache_index, 0, 0)
            key_cache = jax.lax.dynamic_update_slice(key_cache, k.astype(key_cache.dtype), start)
            value_cache = jax.lax.dynamic_update_slice(
                value_cache, v.astype(value_cache.dtype), start
            )
            k, v = key_cache, value_cache
            new_cache = (key_cache, value_cache)

        use_dropout = self.training and self.dropout > 0.0
        output = causal_attention(
            q,
            k,
            v,
            positions,
            dropout_rate=self.dropout,
            dropout_rng=self.make_rng("dropout") if use_dropout else None,
            query_chunk_size=self.query_chunk_size,
        )
        output = output.reshape(batch, length, self.d_model)
        output = projection("wo", INIT_STD / math.sqrt(2 * self.n_layers))(output)
        output = nn.Dropout(self.dropout, deterministic=not self.training)(output)
        return output, new_cache


class FeedForward(nn.Module):
    d_model: int
    hidden_dim: int
    n_layers: int
    dropout: float
    training: bool

    @nn.compact
    def __call__(self, x):
        def projection(features: int, name: str, std: float) -> nn.Dense:
            return nn.Dense(
                features,
                use_bias=False,
                kernel_init=nn.initializers.normal(std),
                name=name,
            )

        gate = nn.silu(projection(self.hidden_dim, "w1", INIT_STD)(x))
        up = projection(
            self.hidden_dim, "w3", INIT_STD / math.sqrt(2 * self.n_layers)
        )(x)
        output = projection(self.d_model, "w2", INIT_STD)(gate * up)
        return nn.Dropout(self.dropout, deterministic=not self.training)(output)


class TransformerBlock(nn.Module):
    d_model: int
    n_heads: int
    n_layers: int
    hidden_dim: int
    dropout: float
    training: bool
    query_chunk_size: int

    @nn.compact
    def __call__(self, x, positions, kv_cache=None, cache_index=None):
        attention_output, new_cache = Attention(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout=self.dropout,
            training=self.training,
            query_chunk_size=self.query_chunk_size,
            name="attention",
        )(RMSNorm(self.d_model, name="attention_norm")(x), positions, kv_cache, cache_index)
        h = x + attention_output
        feed_forward_output = FeedForward(
            d_model=self.d_model,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
            dropout=self.dropout,
            training=self.training,
            name="feed_forward",
        )(RMSNorm(self.d_model, name="ffn_norm")(h))
        return h + feed_forward_output, new_cache


class MarketGPTModel(nn.Module):
    """Batched decoder over ``[batch, length]`` message tokens."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    ffn_multiple_of: int
    dropout: float = 0.0
    training: bool = True
    query_chunk_size: int = DEFAULT_QUERY_CHUNK_SIZE

    def setup(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")
        self.tok_embeddings = nn.Embed(
            self.vocab_size,
            self.d_model,
            embedding_init=nn.initializers.normal(INIT_STD),
        )
        self.embedding_dropout = nn.Dropout(self.dropout)
        block_cls = nn.remat(TransformerBlock) if self.training else TransformerBlock
        self.layers = [
            block_cls(
                d_model=self.d_model,
                n_heads=self.n_heads,
                n_layers=self.n_layers,
                hidden_dim=feed_forward_hidden_dim(self.d_model, self.ffn_multiple_of),
                dropout=self.dropout,
                training=self.training,
                query_chunk_size=self.query_chunk_size,
            )
            for _ in range(self.n_layers)
        ]
        self.norm = RMSNorm(self.d_model)

    def _hidden(self, tokens, positions, cache=None, cache_index=None):
        h = self.tok_embeddings(tokens)
        h = self.embedding_dropout(h, deterministic=not self.training)
        keys, values = [], []
        for index, layer in enumerate(self.layers):
            layer_cache = None if cache is None else (cache["key"][index], cache["value"][index])
            h, new_layer_cache = layer(h, positions, layer_cache, cache_index)
            if new_layer_cache is not None:
                keys.append(new_layer_cache[0])
                values.append(new_layer_cache[1])
        h = self.norm(h)
        if cache is None:
            return h, None
        return h, {"key": jnp.stack(keys), "value": jnp.stack(values)}

    def _log_probs(self, h: jax.Array) -> jax.Array:
        logits = self.tok_embeddings.attend(h)
        return jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)

    def __call__(self, x, integration_timesteps=None):
        """Return next-token log-probs ``[batch, length, vocab]`` aligned with ``x``."""
        del integration_timesteps
        inputs = with_sink(x)[:, :-1]
        h, _ = self._hidden(inputs, jnp.arange(inputs.shape[1]))
        return self._log_probs(h)

    def masked_position_log_probs(self, x, integration_timesteps=None):
        """Return log-probs ``[batch, vocab]`` for the first MASK token of each row.

        Tokens after the mask cannot affect the causal prediction, so this
        consumes the teacher-forced ``MSK``/``HID`` evaluation rows unchanged.
        """
        del integration_timesteps
        inputs = with_sink(x)[:, :-1]
        h, _ = self._hidden(inputs, jnp.arange(inputs.shape[1]))
        mask_index = jnp.argmax(x == Vocab.MASK_TOK, axis=-1)
        selected = jnp.take_along_axis(h, mask_index[:, None, None], axis=1)[:, 0]
        return self._log_probs(selected)

    def hidden_at(self, x, position):
        """Return the final hidden state ``[batch, d_model]`` that predicts ``x[:, position]``."""
        inputs = with_sink(x)[:, :-1]
        h, _ = self._hidden(inputs, jnp.arange(inputs.shape[1]))
        return h[:, position]

    def embed_tokens(self, token_ids):
        """Embed token IDs with the tied input/output embedding."""
        return self.tok_embeddings(token_ids)

    def prefill(self, context, cache):
        """Encode ``[sink] + context`` into ``cache``.

        Returns next-token log-probs, the hidden state that produced them, and
        the updated cache.
        """
        tokens = with_sink(context)
        h, cache = self._hidden(tokens, jnp.arange(tokens.shape[1]), cache, 0)
        return self._log_probs(h[:, -1]), h[:, -1], cache

    def decode_step(self, token, position, cache):
        """Append ``token`` at sink-prefixed ``position``; outputs follow ``prefill``."""
        positions = position + jnp.arange(1)
        h, cache = self._hidden(token[:, None], positions, cache, position)
        return self._log_probs(h[:, -1]), h[:, -1], cache


def init_kv_cache(model: MarketGPTModel, batch_size: int, max_length: int) -> dict[str, Any]:
    """Return an empty per-layer key/value cache for ``max_length`` positions."""
    head_dim = model.d_model // model.n_heads
    shape = (model.n_layers, batch_size, max_length, model.n_heads, head_dim)
    return {"key": jnp.zeros(shape, jnp.float32), "value": jnp.zeros(shape, jnp.float32)}


def count_parameters(params: Any) -> int:
    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))
