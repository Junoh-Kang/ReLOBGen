"""Token-level sampling utilities for one encoded LOBS5 message."""

from __future__ import annotations

from functools import partial
from typing import Any, Mapping, Optional

import jax
import jax.numpy as jnp
from jax.nn import one_hot

from relobgen.models.lob_seq_model import FullLobPredModel
from relobgen.models.marketgpt import MarketGPTModel, init_kv_cache
from relobgen.tokenization.encoding import Message_Tokenizer, Vocab


def add_times(
    a_s: jax.Array,
    a_ns: jax.Array,
    b_s: jax.Array,
    b_ns: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Add split second/nanosecond timestamps without int32 overflow."""
    nanoseconds = a_ns + b_ns
    extra_seconds = nanoseconds // 1_000_000_000
    return a_s + b_s + extra_seconds, nanoseconds % 1_000_000_000


@partial(jax.jit, static_argnums=(3, 4))
def predict_logits(
    model_input: tuple[jax.Array, jax.Array],
    integration_timesteps: tuple[jax.Array, jax.Array],
    train_state: Any,
    model: Any,
    batchnorm: bool,
) -> jax.Array:
    """Run the shared non-recurrent one-token model forward."""
    if batchnorm:
        return model.apply(
            {"params": train_state.params, "batch_stats": train_state.batch_stats},
            *model_input,
            *integration_timesteps,
        )
    return model.apply(
        {"params": train_state.params},
        *model_input,
        *integration_timesteps,
    )


@partial(jax.jit, static_argnums=(3, 4))
def predict_hidden(
    model_input: tuple[jax.Array, jax.Array],
    integration_timesteps: tuple[jax.Array, jax.Array],
    train_state: Any,
    model: Any,
    batchnorm: bool,
) -> jax.Array:
    """Return the model's decoder-preceding fused representation."""
    variables = {"params": train_state.params}
    if batchnorm:
        variables["batch_stats"] = train_state.batch_stats
    backbone = _unbatched_full_model(model)
    return jax.vmap(
        lambda message, book, message_times, book_times: backbone.apply(
            variables,
            message,
            book,
            message_times,
            book_times,
            method=backbone.encode_hidden,
        )
    )(*model_input, *integration_timesteps)


def project_message_tokens(
    token_ids: jax.Array,
    train_state: Any,
    model: Any,
    *,
    batchnorm: bool,
) -> jax.Array:
    """Project IDs with the backbone's own token embedding.

    S5 uses its TokenAwareDense input projection; MarketGPT uses its tied
    token embedding.
    """
    if isinstance(model, MarketGPTModel):
        return model.apply(
            {"params": train_state.params},
            token_ids,
            method=MarketGPTModel.embed_tokens,
        )
    variables = {"params": train_state.params}
    if batchnorm:
        variables["batch_stats"] = train_state.batch_stats
    backbone = _unbatched_full_model(model)
    return backbone.apply(
        variables,
        token_ids,
        method=backbone.project_message_tokens,
    )


def _unbatched_full_model(model: Any) -> FullLobPredModel:
    """Mirror the shared-parameter BatchFullLobPredModel for auxiliary methods."""
    try:
        return FullLobPredModel(
            ssm=model.ssm,
            d_output=model.d_output,
            d_model=model.d_model,
            d_book=model.d_book,
            n_message_layers=model.n_message_layers,
            n_fused_layers=model.n_fused_layers,
            n_book_pre_layers=model.n_book_pre_layers,
            n_book_post_layers=model.n_book_post_layers,
            activation=model.activation,
            dropout=model.dropout,
            training=model.training,
            mode=model.mode,
            prenorm=model.prenorm,
            batchnorm=model.batchnorm,
            bn_momentum=model.bn_momentum,
            step_rescale=model.step_rescale,
            message_vocab_size=model.message_vocab_size,
        )
    except AttributeError as exc:
        raise ValueError(
            "reference selection requires a BatchFullLobPredModel backbone"
        ) from exc


@partial(jax.jit, static_argnums=(3,))
def causal_lm_hidden(
    tokens: jax.Array,
    position: int,
    train_state: Any,
    model: MarketGPTModel,
) -> jax.Array:
    """Return MarketGPT hidden states ``[batch, d_model]`` that predict ``tokens[:, position]``."""
    return model.apply(
        {"params": train_state.params},
        tokens,
        position,
        method=MarketGPTModel.hidden_at,
    )


@partial(jax.jit, static_argnums=(1,))
def prefill_context(params: Any, model: MarketGPTModel, context: jax.Array):
    """Prefill ``[sink] + context`` with room for one more message."""
    cache = init_kv_cache(
        model,
        batch_size=1,
        max_length=context.shape[0] + 1 + Message_Tokenizer.MSG_LEN,
    )
    return model.apply(
        {"params": params},
        context[None],
        cache,
        method=MarketGPTModel.prefill,
    )


@partial(jax.jit, static_argnums=(1,), donate_argnums=(4,))
def decode_token(
    params: Any,
    model: MarketGPTModel,
    token: jax.Array,
    position: jax.Array,
    cache: Mapping[str, jax.Array],
):
    """Append one token at its sink-prefixed ``position``."""
    return model.apply(
        {"params": params},
        jnp.reshape(token, (1,)),
        position,
        cache,
        method=MarketGPTModel.decode_step,
    )


class MaskedForwardReader:
    """Read next-token outputs with one full masked forward per query (S5)."""

    def __init__(
        self,
        train_state: Any,
        model: Any,
        batchnorm: bool,
        book_context: jax.Array,
        vocab_size: int,
    ) -> None:
        self._train_state = train_state
        self._model = model
        self._batchnorm = batchnorm
        self._book_context = book_context
        self._vocab_size = vocab_size

    def _inputs(self, working_context: jax.Array):
        model_input = (
            one_hot(jnp.expand_dims(working_context, axis=0), self._vocab_size).astype(float),
            jnp.expand_dims(self._book_context, axis=0),
        )
        integration_timesteps = (
            jnp.ones((1, len(working_context))),
            jnp.ones((1, len(self._book_context))),
        )
        return model_input, integration_timesteps

    def log_probs(self, working_context: jax.Array, index: int) -> jax.Array:
        """Return ``[1, vocab]`` outputs for the masked token at ``index``."""
        del index
        return predict_logits(
            *self._inputs(working_context),
            self._train_state,
            self._model,
            self._batchnorm,
        )

    def hidden(self, working_context: jax.Array, index: int) -> jax.Array:
        """Return the ``[1, d_model]`` selection representation."""
        del index
        return predict_hidden(
            *self._inputs(working_context),
            self._train_state,
            self._model,
            self._batchnorm,
        )


class CausalLMReader:
    """Read MarketGPT next-token outputs from a KV cache.

    The cache is prefilled once with every context message before the sampled
    one. Each query appends the already-final tokens before ``index``, so the
    output equals a full causal forward over the current working context.
    """

    def __init__(
        self,
        train_state: Any,
        model: MarketGPTModel,
        working_context: jax.Array,
        last_start: int,
    ) -> None:
        self._params = train_state.params
        self._model = model
        self._log_probs, self._hidden, self._cache = prefill_context(
            self._params, model, working_context[:last_start]
        )
        self._next_index = last_start

    def _advance(self, working_context: jax.Array, index: int) -> None:
        if index < self._next_index:
            raise ValueError("causal reader cannot revisit consumed tokens")
        while self._next_index < index:
            # The sink occupies position 0, so context token i sits at i + 1.
            self._log_probs, self._hidden, self._cache = decode_token(
                self._params,
                self._model,
                working_context[self._next_index],
                jnp.asarray(self._next_index + 1),
                self._cache,
            )
            self._next_index += 1

    def log_probs(self, working_context: jax.Array, index: int) -> jax.Array:
        """Return ``[1, vocab]`` log-probs for ``working_context[index]``."""
        self._advance(working_context, index)
        return self._log_probs

    def hidden(self, working_context: jax.Array, index: int) -> jax.Array:
        """Return the ``[1, d_model]`` hidden state that predicts ``index``."""
        self._advance(working_context, index)
        return self._hidden


def next_token_reader(
    train_state: Any,
    model: Any,
    batchnorm: bool,
    working_context: jax.Array,
    book_context: jax.Array,
    *,
    last_start: int,
    vocab_size: int,
):
    """Return the next-token reader for the model family of ``model``."""
    if isinstance(model, MarketGPTModel):
        return CausalLMReader(train_state, model, working_context, last_start)
    return MaskedForwardReader(train_state, model, batchnorm, book_context, vocab_size)


def append_hidden_message(sequence: jax.Array) -> jax.Array:
    """Append one hidden message while preserving the encoded context length."""
    message_length = Message_Tokenizer.MSG_LEN
    return jnp.concatenate(
        [
            sequence[message_length:],
            jnp.full((message_length,), Vocab.HIDDEN_TOK),
        ]
    )


@jax.jit
def mask_last_message_token(
    sequence: jax.Array,
    token_position: int,
) -> tuple[jax.Array, jax.Array]:
    """Mask one token in the final message and return its previous value."""
    message_length = Message_Tokenizer.MSG_LEN
    index = jax.lax.cond(
        token_position >= 0,
        lambda position, length: position + length - message_length,
        lambda position, _length: position,
        token_position,
        sequence.shape[0],
    )
    return sequence.at[index].set(Vocab.MASK_TOK), sequence[index]


@jax.jit
def filter_valid_logits(logits: jax.Array, valid_mask: jax.Array) -> jax.Array:
    """Restrict logits to syntax-valid tokens and renormalize them."""
    if valid_mask.ndim == 1:
        valid_mask = jnp.expand_dims(valid_mask, axis=0)
    filtered = jnp.where(valid_mask, logits, -9999)
    return filtered - jnp.log(jnp.sum(jnp.exp(filtered), axis=-1, keepdims=True))


def _top_n_mask(logits: jax.Array, top_n: int) -> jax.Array:
    threshold = jnp.sort(logits, axis=-1)[..., -top_n]
    threshold = threshold.reshape((-1,) + (1,) * (logits.ndim - 1))
    return logits >= threshold


@partial(jax.jit, static_argnums=(1,))
@partial(jax.vmap, in_axes=(0, None, 0))
def _sample_top_tokens(
    logits: jax.Array,
    top_n: int,
    rng: jax.Array,
) -> jax.Array:
    vocabulary = jnp.arange(logits.shape[0]).reshape(logits.shape)
    probabilities = jnp.exp(logits)
    if 1 < top_n < logits.shape[-1]:
        probabilities = probabilities * _top_n_mask(logits, top_n)
    probabilities = probabilities / probabilities.sum(axis=-1, keepdims=True)
    return jax.random.choice(rng, vocabulary, p=probabilities)


@partial(jax.jit, static_argnums=(2, 4))
def fill_masked_tokens(
    sequence: jax.Array,
    logits: jax.Array,
    top_n: int = 1,
    rng: Optional[jax.Array] = None,
    mask_token: int = Vocab.MASK_TOK,
) -> jax.Array:
    """Fill masked positions using argmax or RNG-driven top-N sampling."""
    if top_n == 1:
        tokens = logits.argmax(axis=-1)
    else:
        if rng is None:
            raise ValueError("rng is required when top_n is greater than one")
        tokens = _sample_top_tokens(logits, top_n, rng)
    return jnp.where(sequence == mask_token, tokens, sequence)
