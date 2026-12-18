"""AlphaTrade message conversion helpers adapted from upstream LOBS5 inference."""

from __future__ import annotations

from typing import Union

import jax
import jax.numpy as jnp
import numpy as onp
import pandas as pd

from relobgen.data.book_representation import AbsoluteBook
from relobgen.inference.alphatrade.path import import_alphatrade_module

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
ALPHATRADE_INIT_ID = -9000


def _alphatrade_init_id() -> int:
    try:
        job = import_alphatrade_module("gymnax_exchange.jaxob.JaxOrderBookArrays")
        return int(job.INITID)
    except ModuleNotFoundError:
        return ALPHATRADE_INIT_ID


@jax.jit
def init_msgs_from_l2(book: Union[pd.Series, onp.ndarray]) -> jnp.ndarray:
    """Create AlphaTrade init messages from flattened L2 price/quantity state."""
    orderbookLevels = len(book) // 4
    data = jnp.array(book).reshape(int(orderbookLevels*2),2)
    newarr = jnp.zeros((int(orderbookLevels*2),8))
    initOB = newarr \
        .at[:,3].set(data[:,0]) \
        .at[:,2].set(data[:,1]) \
        .at[:,0].set(1) \
        .at[0:orderbookLevels*4:2,1].set(-1) \
        .at[1:orderbookLevels*4:2,1].set(1) \
        .at[:,4].set(0) \
        .at[:,5].set(_alphatrade_init_id()) \
        .at[:,6].set(34200) \
        .at[:,7].set(0).astype('int32')
    return initOB


def init_msgs_from_absolute_book(book: AbsoluteBook) -> jnp.ndarray:
    """Create synthetic AlphaTrade add messages from actual absolute levels."""
    asks = onp.asarray(book.asks, dtype=onp.int32)
    bids = onp.asarray(book.bids, dtype=onp.int32)
    for side_name, levels in (("asks", asks), ("bids", bids)):
        if levels.ndim != 2 or levels.shape[1:] != (2,):
            raise ValueError(f"AbsoluteBook.{side_name} must have shape (levels, 2)")
        if onp.any(levels[:, 1] <= 0):
            raise ValueError(f"AbsoluteBook.{side_name} quantities must be positive")

    messages = onp.zeros((len(asks) + len(bids), 8), dtype=onp.int32)
    messages[:, 0] = 1
    messages[:, 4] = 0
    messages[:, 5] = _alphatrade_init_id()
    messages[:, 6] = 34200
    ask_end = len(asks)
    messages[:ask_end, 1] = -1
    messages[:ask_end, 2:4] = asks[:, 1::-1]
    messages[ask_end:, 1] = 1
    messages[ask_end:, 2:4] = bids[:, 1::-1]
    return jnp.asarray(messages)


def init_msgs_from_resting_orders(resting_orders: onp.ndarray) -> jnp.ndarray:
    """Convert one resting-order snapshot to AlphaTrade add messages."""
    orders = onp.asarray(resting_orders)
    if orders.ndim != 2 or orders.shape[1:] != (6,):
        raise ValueError("resting_orders must have shape (N, 6)")
    if not onp.issubdtype(orders.dtype, onp.integer):
        raise ValueError("resting_orders must use an integer dtype")
    int32 = onp.iinfo(onp.int32)
    if onp.any(orders < int32.min) or onp.any(orders > int32.max):
        raise ValueError("resting_orders values must fit in int32")
    if len(orders):
        if not onp.isin(orders[:, 1], (-1, 1)).all():
            raise ValueError("resting-order sides must be -1 or 1")
        if onp.any(orders[:, 3] <= 0):
            raise ValueError("resting-order remaining sizes must be positive")

    messages = onp.zeros((len(orders), 8), dtype=onp.int32)
    messages[:, 0] = 1
    messages[:, 1] = orders[:, 1]
    messages[:, 2] = orders[:, 3]
    messages[:, 3] = orders[:, 2]
    messages[:, 5] = orders[:, 0]
    messages[:, 6:] = orders[:, 4:]
    return jnp.asarray(messages)


def df_msgs_to_jnp(m_df: pd.DataFrame) -> jnp.ndarray:
    """"""
    m_df = m_df.copy()
    cols = ['Time', 'Type', 'OrderID', 'Quantity', 'Price', 'Side']
    if m_df.shape[1] == 7:
        cols += ["TradeID"]
    m_df.columns = cols
    m_df['TradeID'] = 0  #  TODO: should be TraderID for multi-agent support
    col_order=['Type','Side','Quantity','Price','TradeID','OrderID','Time']
    m_df = m_df[col_order]
    m_df = m_df[(m_df['Type'] != 6) & (m_df['Type'] != 7) & (m_df['Type'] != 5)]
    time = m_df["Time"].astype('string').str.split('.',expand=True)
    m_df[["TimeWhole","TimeDec"]] = time.astype('int32')
    m_df = m_df.drop("Time", axis=1)
    mJNP = jnp.array(m_df)
    return mJNP


def msg_to_jnp(
        m_raw: jax.Array,
    ) -> jax.Array:
    """ Select only the relevant columns from the raw messages
        and rearrange for simulator.
    """
    m = m_raw.copy()

    return jnp.array([
        m[EVENT_TYPE_i],
        (m[DIRECTION_i] * 2) - 1,
        m[SIZE_i],
        m[PRICE_ABS_i],
        0, # TradeID
        m[ORDER_ID_i],
        m[TIMEs_i],
        m[TIMEns_i],
    ])


msgs_to_jnp = jax.jit(jax.vmap(msg_to_jnp))


raw_msg_to_alphatrade = msg_to_jnp
raw_msgs_to_alphatrade = msgs_to_jnp
