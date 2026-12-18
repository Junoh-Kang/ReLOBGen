"""Metric-only comparison of generated and observed rollout trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Dict, Mapping
import sys

import jax
import jax.numpy as jnp

from relobgen.inference.types import RolloutWindowResult

ORDER_ID_i = 0
EVENT_TYPE_i = 1
DIRECTION_i = 2
PRICE_ABS_i = 3
PRICE_i = 4
SIZE_i = 5
DTs_i = 6
DTns_i = 7
TIMEs_i = 8
TIMEns_i = 9
PRICE_REF_i = 10
SIZE_REF_i = 11
TIMEs_REF_i = 12
TIMEns_REF_i = 13

l2_state_n = 20


def mid_price_ret_squ_err(
        # gen_l2: jax.Array,
        # act_l2: jax.Array,
        gen_mid: jax.Array,
        act_mid: jax.Array,
        mid_t0: jax.Array,
    ) -> jax.Array:
    gen_ret = (gen_mid - mid_t0) / mid_t0
    act_ret = (act_mid - mid_t0) / mid_t0
    return jnp.square(gen_ret - act_ret)

def union_price_repr(a, b):
    # append prices from b not already contained in a to a
    p_not_in_a = jnp.setdiff1d(
        b[:, 0],
        a[:, 0],
        #assume_unique=True,
        size=b.shape[0],
        fill_value=-1,
    ).reshape(-1, 1)
    a = jnp.concatenate(
        [a,
            jnp.concatenate([p_not_in_a, jnp.zeros_like(p_not_in_a)], axis=1)],
        axis=0
    )
    k, v = jax.lax.sort_key_val(a[:, 0], a[:, 1])
    a = jnp.concatenate(
        (k.reshape(-1, 1), v.reshape(-1, 1)),
        axis=1
    )
    return a

def book_vol_comp(
        gen_l2: jax.Array,
        act_l2: jax.Array,
        n_price_levels: int,
    ):
    """
    """
    # step, (price, volume), level
    gen_l2 = gen_l2.reshape(-1, 2)#[:2 * n_price_levels]
    act_l2 = act_l2.reshape(-1, 2)#[:2 * n_price_levels]

    # take the union of n price levels for act and gen
    # --> used as cutoff for error calculation
    p_max_act = act_l2[: 2 * n_price_levels, 0].max()
    p_min_act = jnp.where(act_l2[:2 * n_price_levels, 0] != -1, act_l2[:2 * n_price_levels, 0], jnp.inf).min()
    p_max_gen = gen_l2[: 2 * n_price_levels, 0].max()
    p_min_gen = jnp.where(gen_l2[:2 * n_price_levels, 0] != -1, gen_l2[:2 * n_price_levels, 0], jnp.inf).min()
    p_max = jnp.max(jnp.array([p_max_act, p_max_gen]))
    p_min = jnp.min(jnp.array([p_min_act, p_min_gen]))
    # print(p_min, p_max)

    # turn ask volume negative
    gen_l2 = gen_l2.at[::2, 1].set(-gen_l2[::2, 1])
    act_l2 = act_l2.at[::2, 1].set(-act_l2[::2, 1])

    # sort by price
    gen_l2 = jnp.concatenate([gen_l2[-1: : -2], gen_l2[0: : 2]], axis=0)
    act_l2 = jnp.concatenate([act_l2[-1: : -2], act_l2[0: : 2]], axis=0)

    gen_l2_ = union_price_repr(gen_l2, act_l2)
    act_l2_ = union_price_repr(act_l2, gen_l2)

    p_sel_mask = (act_l2_[:, 0] >= p_min) & (act_l2_[:, 0] <= p_max)
    # print(p_sel_mask)
    vol_act = jnp.where(p_sel_mask, act_l2_[:, 1], 0)
    vol_gen = jnp.where(p_sel_mask, gen_l2_[:, 1], 0)
    n_levels = p_sel_mask.sum()

    return vol_gen, vol_act, n_levels

def book_loss_l1(
        gen_l2: jax.Array,
        act_l2: jax.Array,
        n_price_levels: int,
    ) -> jax.Array:
    """ Calculates mean L1 loss between generated and actual book states (level 2 volume representations).
        The loss is summed for the union of n_price_levels from both books and divided by the number of
        price levels in the union.
    """
    vol_gen, vol_act, n_levels = book_vol_comp(gen_l2, act_l2, n_price_levels)
    # sum of L1 losses, divided by number of price levels
    return jnp.abs(vol_act - vol_gen).sum() / (n_levels)

def book_loss_wass(
        gen_l2: jax.Array,
        act_l2: jax.Array,
        n_price_levels: int,
    ):
    """ Calculates mean Wasserstein distance between generated and actual book states (level 2 volume representations).
        The distance is calculated for the union of n_price_levels from both books.
    """
    def running_sum(carry, x):
        s = carry + x
        return s, s

    vol_gen, vol_act, n_levels = book_vol_comp(gen_l2, act_l2, n_price_levels)
    # normalize
    vol_gen = vol_gen / jnp.sum(jnp.abs(vol_gen))
    vol_act = vol_act / jnp.sum(jnp.abs(vol_act))
    # calculate wasserstein distance
    diff = vol_gen - vol_act
    _, ws_i = jax.lax.scan(running_sum, 0, diff)
    return jnp.sum(jnp.abs(ws_i))

book_loss_l1_batch = jax.vmap(book_loss_l1, in_axes=(0, None, None))

book_loss_wass_batch = jax.vmap(book_loss_wass, in_axes=(0, None, None))

def event_type_count(
        event_types_data: jax.Array,
    ) -> jax.Array:

    @partial(jax.vmap, in_axes=(None, 0))
    def _event_type_count(
            event_types_data: jax.Array,
            event_type: jax.Array
        ) -> jax.Array:
        return jnp.sum(event_types_data == event_type)

    types = jnp.arange(1, 5)
    return _event_type_count(event_types_data, types)

eval = sys.modules[__name__]

@dataclass(frozen=True)
class ReferenceTrajectory:
    """Observed messages and book states aligned with a generated rollout."""

    raw_messages: jax.Array
    l2_book_states: jax.Array
    initial_l2_book_state: jax.Array
    conditioning_raw_messages: jax.Array | None = None
    conditioning_l2_book_states: jax.Array | None = None


@dataclass(frozen=True)
class RolloutEvaluationResult:
    """Scientific comparison metrics for a prepared rollout result."""

    metrics: Mapping[str, jax.Array]


def _calculate_rollout_metrics_arrays(
        m_seq_raw_gen: jax.Array,
        m_seq_raw_eval: jax.Array,
        l2_book_states: jax.Array,
        l2_book_states_eval: jax.Array,
        l2_book_state_init: jax.Array,
        data_levels: int,
    ) -> Dict[str, jax.Array]:

    # arrival times
    delta_t_gen = m_seq_raw_gen[..., DTs_i].astype(jnp.float32) \
                + m_seq_raw_gen[..., DTns_i].astype(jnp.float32) / 1e9
    delta_t_gen = jnp.where(
        delta_t_gen > 0,
        delta_t_gen,
        1e-9
    )
    delta_t_eval = m_seq_raw_eval[..., DTs_i].astype(jnp.float32) \
                 + m_seq_raw_eval[..., DTns_i].astype(jnp.float32) / 1e9
    delta_t_eval = jnp.where(
        delta_t_eval > 0,
        delta_t_eval,
        1e-9
    )

    ## MID PRICE EVAL:
    # mid price at start of generation
    mid_t0 = l2_book_state_init[([0, 2],)].mean()

    if l2_book_states.ndim <= 2:
        l2_book_states = jnp.expand_dims(l2_book_states, axis=0)

    # mean mid-price over J iterations
    mid_gen = jnp.mean(
        (l2_book_states[..., 0] + l2_book_states[..., 2]) / 2.,
        axis=0
    )
    # filter out mid-prices where one side is empty
    mid_gen = jnp.where(
        ((l2_book_states[..., 0] < 0) | (l2_book_states[..., 2] < 0)).any(axis=0),
        jnp.nan,
        mid_gen
    )
    rets_gen = mid_gen / mid_t0 - 1

    mid_eval = (l2_book_states_eval[..., 0] + l2_book_states_eval[..., 2]) / 2.
    # filter our mid-prices where one side is empty
    mid_eval = jnp.where(
        (l2_book_states_eval[..., 0] < 0) | (l2_book_states_eval[..., 2] < 0),
        jnp.nan,
        mid_eval
    )
    rets_eval = mid_eval / mid_t0 - 1

    # shape: (n_eval_messages, )
    mid_ret_errs = eval.mid_price_ret_squ_err(
        mid_gen, mid_eval, mid_t0)
    # compare to squared error from const prediction
    mid_ret_errs_const = jnp.square(rets_eval)

    ## BOOK EVAL:
    # get loss sequence using J generations and 1 evaluation
    book_losses_l1 = eval.book_loss_l1_batch(l2_book_states, l2_book_states_eval, data_levels)
    book_losses_wass = eval.book_loss_wass_batch(l2_book_states, l2_book_states_eval, data_levels)
    # compare to loss between fixed book (at t0) and actual book
    # --> as if we were predicting with the most recent observation
    book_losses_l1_const = eval.book_loss_l1(
        jnp.tile(l2_book_state_init, (l2_book_states_eval.shape[0], 1)),
        l2_book_states_eval,
        data_levels
    )
    book_losses_wass_const = eval.book_loss_wass(
        jnp.tile(l2_book_state_init, (l2_book_states_eval.shape[0], 1)),
        l2_book_states_eval,
        data_levels
    )

    metrics = {
        'delta_t_gen': delta_t_gen,
        'delta_t_eval': delta_t_eval,
        'rets_gen': rets_gen,
        'rets_eval': rets_eval,
        'mid_ret_errs': mid_ret_errs,
        'mid_ret_errs_const': mid_ret_errs_const,
        'book_losses_l1': book_losses_l1,
        'book_losses_l1_const': book_losses_l1_const,
        'book_losses_wass': book_losses_wass,
        'book_losses_wass_const': book_losses_wass_const,
    }
    return metrics


def evaluate_rollouts(
    generated: RolloutWindowResult,
    reference: ReferenceTrajectory,
    *,
    data_levels: int,
    allow_incomplete: bool = False,
) -> RolloutEvaluationResult:
    """Compare prepared trajectories without generation, I/O, or mutation."""
    if generated.status != "complete" and not allow_incomplete:
        raise ValueError("incomplete rollout results are not evaluation-ready")
    if not generated.trajectories:
        raise ValueError("generated rollout result contains no trajectories")

    accepted_counts = [int(trajectory.l2_book_states.shape[0]) for trajectory in generated.trajectories]
    if not accepted_counts or min(accepted_counts) <= 0:
        raise ValueError("generated rollout result contains no accepted messages")
    comparison_rows = min(min(accepted_counts), int(reference.raw_messages.shape[0]))
    comparison_rows = min(comparison_rows, int(reference.l2_book_states.shape[0]))
    if comparison_rows <= 0:
        raise ValueError("generated and reference trajectories do not overlap")

    generated_raw = jnp.stack(
        [
            trajectory.generated_raw_messages[:comparison_rows]
            for trajectory in generated.trajectories
        ]
    )
    generated_l2 = jnp.stack(
        [trajectory.l2_book_states[:comparison_rows] for trajectory in generated.trajectories]
    )
    reference_raw = jnp.asarray(reference.raw_messages[:comparison_rows])
    reference_l2 = jnp.asarray(reference.l2_book_states[:comparison_rows])

    metrics = _calculate_rollout_metrics_arrays(
        generated_raw,
        reference_raw,
        generated_l2,
        reference_l2,
        jnp.asarray(reference.initial_l2_book_state),
        data_levels,
    )
    metrics.update(
        {
            "event_types_gen": jax.vmap(event_type_count)(generated_raw[..., EVENT_TYPE_i]),
            "event_types_eval": event_type_count(reference_raw[..., EVENT_TYPE_i]),
            "num_errors": jnp.asarray(
                [trajectory.rejected for trajectory in generated.trajectories]
            ),
            "raw_msgs_gen": generated_raw,
            "raw_msgs_eval": reference_raw,
            "l2_book_states": generated_l2,
            "l2_book_states_eval": reference_l2,
        }
    )
    return RolloutEvaluationResult(metrics=metrics)
