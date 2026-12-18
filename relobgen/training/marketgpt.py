"""MarketGPT baseline training: state, next-token targets, and pmapped steps.

The optimizer follows the official ``fast_train.py``/``configure_optimizers``:
AdamW with betas (0.9, 0.98), global gradient clipping at 1.0, and weight decay
only on parameters with ``ndim >= 2``. Learning rate, weight decay, and dropout
come from the training config. The optimizer keeps the shared
``regular``/``ssm``/``none`` group layout because the training loop updates
learning rates by group name; every MarketGPT parameter is ``regular``.
"""

from __future__ import annotations

from argparse import Namespace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import jax_utils
from flax.core import unfreeze
from flax.training import train_state

from relobgen.models.marketgpt import MarketGPTModel, count_parameters
from relobgen.tokenization.encoding import Message_Tokenizer

ADAM_BETAS = (0.9, 0.98)
GRAD_CLIP_NORM = 1.0


def next_token_targets(seq, rng, *, message_factorization):
    """Dataset mask function for the next-token objective: no masking."""
    del rng, message_factorization
    return seq, np.array(seq, copy=True)


def _decay_mask(params):
    return jax.tree_util.tree_map(lambda leaf: leaf.ndim >= 2, params)


def _marketgpt_adamw(learning_rate, weight_decay):
    return optax.chain(
        optax.clip_by_global_norm(GRAD_CLIP_NORM),
        optax.adamw(
            learning_rate,
            b1=ADAM_BETAS[0],
            b2=ADAM_BETAS[1],
            weight_decay=weight_decay,
            mask=_decay_mask,
        ),
    )


def init_marketgpt_train_state(args: Namespace, *, n_classes: int, rng: jax.Array):
    """Return the replicated train state and the model constructor."""
    model_cls = partial(
        MarketGPTModel,
        vocab_size=n_classes,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_multiple_of=args.ffn_multiple_of,
        dropout=args.p_dropout,
    )
    init_rng, dropout_rng = jax.random.split(rng)
    # Parameter shapes do not depend on the sequence length.
    dummy_tokens = jnp.full((1, Message_Tokenizer.MSG_LEN), 3, dtype=jnp.int32)
    variables = model_cls(training=True).init(
        {"params": init_rng, "dropout": dropout_rng},
        dummy_tokens,
    )
    params = unfreeze(variables["params"])
    lr = args.lr_factor * args.ssm_lr_base
    tx = optax.multi_transform(
        {
            "none": optax.inject_hyperparams(optax.sgd)(learning_rate=0.0),
            "ssm": optax.inject_hyperparams(optax.adam)(learning_rate=args.ssm_lr_base),
            "regular": optax.inject_hyperparams(_marketgpt_adamw)(
                learning_rate=lr,
                weight_decay=args.weight_decay,
            ),
        },
        lambda tree: jax.tree_util.tree_map(lambda _: "regular", tree),
    )
    print(f"[*] Trainable Parameters: {count_parameters(params)}")
    state = train_state.TrainState.create(
        apply_fn=model_cls(training=True).apply,
        params=params,
        tx=tx,
    )
    return jax_utils.replicate(state), model_cls


def next_token_nll(log_probs: jax.Array, labels: jax.Array) -> jax.Array:
    """Mean negative log-likelihood of ``labels`` under ``[..., vocab]`` log-probs."""
    picked = jnp.take_along_axis(log_probs, labels[..., None].astype(jnp.int32), axis=-1)
    return -jnp.mean(picked)


@partial(
    jax.pmap,
    axis_name="batch_devices",
    static_broadcasted_argnums=(5,),
    in_axes=(0, None, 0, 0, 0, None),
    out_axes=(0, 0),
)
def lm_train_step(state, rng, batch_inputs, batch_labels, batch_integration_timesteps, batchnorm):
    """All-position next-token step with the shared ``train_step`` signature."""
    del batch_integration_timesteps, batchnorm
    rng = jax.random.fold_in(rng, jax.lax.axis_index("batch_devices"))

    # One 500-message sequence has 11,000 positions. Accumulate gradients
    # before clipping and AdamW so only one sequence's activations are live.
    tokens, = batch_inputs
    labels = batch_labels.reshape(tokens.shape)
    batch_size = tokens.shape[0]

    def loss_fn(params, row, targets, key):
        log_probs = state.apply_fn({"params": params}, row[None], rngs={"dropout": key})
        return next_token_nll(log_probs, targets[None])

    def accumulate(total, example):
        loss, grad = jax.value_and_grad(loss_fn)(state.params, *example)
        return jax.tree_util.tree_map(jnp.add, total, grad), loss

    initial = jax.tree_util.tree_map(jnp.zeros_like, state.params)
    grads, losses = jax.lax.scan(
        accumulate, initial, (tokens, labels, jax.random.split(rng, batch_size))
    )
    grads = jax.tree_util.tree_map(lambda g: g / batch_size, grads)
    loss = jnp.mean(losses)
    loss = jax.lax.pmean(loss, axis_name="batch_devices")
    grads = jax.lax.pmean(grads, axis_name="batch_devices")
    return state.apply_gradients(grads=grads), loss


@partial(
    jax.pmap,
    axis_name="batch_devices",
    static_broadcasted_argnums=(4, 5),
    in_axes=(0, 0, 0, 0, None, None),
)
def lm_eval_step(batch_inputs, batch_labels, batch_integration_timesteps, state, apply_fn, batchnorm):
    """Masked-row evaluation with the shared ``eval_step`` signature."""
    del batch_integration_timesteps, batchnorm
    def predict(row):
        return apply_fn(
            {"params": state.params}, row[None], method=MarketGPTModel.masked_position_log_probs
        )[0]

    log_probs = jax.lax.map(predict, batch_inputs[0])
    labels = batch_labels.astype(jnp.int32).reshape(-1)
    losses = -jnp.take_along_axis(log_probs, labels[:, None], axis=-1)[:, 0]
    return losses, log_probs
