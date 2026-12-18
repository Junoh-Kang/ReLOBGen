from typing import Any, Dict, Mapping, Tuple
import jax
import jax.numpy as jnp
from functools import partial

from relobgen.tokenization.encoding_numpy import (
    HIDDEN_VAL,
    MASK_VAL,
    NA_VAL,
    Message_Tokenizer,
    Vocab,
)
from relobgen.tokenization.message_schema import (
    FIELD_SPECS,
    RAW_MESSAGE_INDEX,
    RAW_MESSAGE_LENGTH,
    external_field_slice,
)


@jax.jit
def encode(ar, ks, vs):
    """ replace values in ar with values in vs at indices in ks 
        (mapping from vs to ks)
    """
    encoded = vs[jnp.searchsorted(ks, ar)]
    encoded = jnp.where(ar == MASK_VAL, 0, encoded)
    encoded = jnp.where(ar == HIDDEN_VAL, 1, encoded)
    return jnp.where(ar == NA_VAL, 2, encoded)

@jax.jit
def decode(ar, ks, vs):
    return encode(ar, vs, ks)

@jax.jit
def is_special_val(x):
    return jnp.isin(x, jnp.array([MASK_VAL, HIDDEN_VAL, NA_VAL])).any()

def expand_special_val(x, n_tokens):
    return jnp.tile(x, (n_tokens,))

@partial(jax.jit, static_argnums=(1,2,3))
def split_int(x, n_tokens, tok_len, prepend_sign_token=False):

    if prepend_sign_token:
        sign = jnp.sign(x)
        # only allow pos or neg sign, counting zero as negative (-0)
        sign = jnp.where(sign == 0, -1, sign)
    
    x = jnp.abs(x)
    base = 10
    n_digits = n_tokens * tok_len
    div_exp = jnp.flip(
        jnp.arange(0, n_digits, tok_len))
    splits = (x // (base ** div_exp)) % (10**tok_len)
    if prepend_sign_token:
        splits = jnp.hstack([sign, splits])
    return splits

@partial(jax.jit, static_argnums=(1,))
def combine_int(x, tok_len, sign=1):
    base = 10
    n_digits = jnp.expand_dims(x, axis=0).shape[-1] * tok_len
    exp = jnp.flip(
        jnp.arange(0, n_digits, tok_len))
    return sign * jnp.sum(x * (base ** exp), axis=-1)

@partial(jax.jit, static_argnums=(1,2,3))
def split_field(x, n_tokens, tok_len, prepend_sign_token=False):
    total_tokens = n_tokens + int(prepend_sign_token)
    return jax.lax.cond(
        is_special_val(x),
        lambda arg: expand_special_val(arg, total_tokens),
        lambda arg: split_int(arg, n_tokens, tok_len, prepend_sign_token),
        x)

@partial(jax.jit, static_argnums=(1,))
def combine_field(
        x: jax.Array,
        tok_len: int,
        sign: jax.Array = jnp.array(1)
    ):
    parts = jnp.concatenate((sign.flatten(), x.flatten()))
    return jax.lax.cond(
        is_special_val(parts),
        lambda values: jnp.where(
            jnp.all(values == values[0]), values[0], NA_VAL
        ),
        lambda arg: combine_int(arg, tok_len, sign),
        x,
    )

# event_type	direction	price	size	delta_t	time_s	time_ns	price_ref	size_ref	time_s_ref	time_ns_ref
@jax.jit
def encode_msg(
        msg: jax.Array,
        encoding: Dict[str, Tuple[jax.Array, jax.Array]],
    ) -> jax.Array:
    def signed_price(field: str) -> jax.Array:
        parts = split_field(msg[RAW_MESSAGE_INDEX[field]], 1, 3, True)
        return jnp.hstack(
            [
                encode(parts[0], *encoding["sign"]),
                encode(parts[1], *encoding["price"]),
            ]
        )

    def time_field(field: str, width: int) -> jax.Array:
        value = msg[RAW_MESSAGE_INDEX[field]]
        parts = jnp.atleast_1d(value) if width == 1 else split_field(value, width, 3)
        return jnp.atleast_1d(encode(parts, *encoding["time"]))

    chunks = {
        "event_type": jnp.atleast_1d(
            encode(msg[RAW_MESSAGE_INDEX["event_type"]], *encoding["event_type"])
        ),
        "direction": jnp.atleast_1d(
            encode(msg[RAW_MESSAGE_INDEX["direction"]], *encoding["direction"])
        ),
        "price": signed_price("price"),
        "size": jnp.atleast_1d(
            encode(msg[RAW_MESSAGE_INDEX["size"]], *encoding["size"])
        ),
        "delta_t_s": time_field("delta_t_s", 1),
        "delta_t_ns": time_field("delta_t_ns", 3),
        "time_s": time_field("time_s", 2),
        "time_ns": time_field("time_ns", 3),
        "price_ref": signed_price("price_ref"),
        "size_ref": jnp.atleast_1d(
            encode(msg[RAW_MESSAGE_INDEX["size_ref"]], *encoding["size"])
        ),
        "time_s_ref": time_field("time_s_ref", 2),
        "time_ns_ref": time_field("time_ns_ref", 3),
    }
    return jnp.hstack([chunks[field.name] for field in FIELD_SPECS])


def encode_message(message: Any, encoding: Mapping[str, Any]) -> jax.Array:
    """Encode a field-name-based semantic message into external token order."""
    try:
        raw_message = message.to_raw_array()
    except AttributeError as exc:
        raise TypeError("message must provide to_raw_array()") from exc
    return encode_msg(raw_message, encoding)

encode_msgs = jax.jit(jax.vmap(encode_msg, in_axes=(0, None)))

@jax.jit
def decode_msg(msg_enc, encoding):
    def tokens(field: str) -> jax.Array:
        return msg_enc[external_field_slice(field)]

    def signed_price(field: str) -> jax.Array:
        field_tokens = tokens(field)
        sign = decode(field_tokens[0], *encoding["sign"])
        magnitude = decode(field_tokens[1:], *encoding["price"])
        return combine_field(magnitude, 3, sign)

    def time_field(field: str) -> jax.Array:
        values = decode(tokens(field), *encoding["time"])
        if external_field_slice(field).stop - external_field_slice(field).start == 1:
            return values[0]
        return combine_field(values, 3)

    values = {
        "event_type": decode(tokens("event_type")[0], *encoding["event_type"]),
        "direction": decode(tokens("direction")[0], *encoding["direction"]),
        "price": signed_price("price"),
        "size": decode(tokens("size")[0], *encoding["size"]),
        "delta_t_s": time_field("delta_t_s"),
        "delta_t_ns": time_field("delta_t_ns"),
        "time_s": time_field("time_s"),
        "time_ns": time_field("time_ns"),
        "price_ref": signed_price("price_ref"),
        "size_ref": decode(tokens("size_ref")[0], *encoding["size"]),
        "time_s_ref": time_field("time_s_ref"),
        "time_ns_ref": time_field("time_ns_ref"),
    }
    raw = jnp.full((RAW_MESSAGE_LENGTH,), NA_VAL, dtype=jnp.int32)
    for field in FIELD_SPECS:
        raw = raw.at[field.raw_index].set(values[field.name])
    return raw

@jax.jit
def decode_time(time_toks, encoding):
    if time_toks.shape[0] == 0:
        return NA_VAL, NA_VAL
    time = decode(time_toks, *encoding['time'])
    # delta_t and time given
    if time.shape[0] == 9:
        delta_t_s = time[0]
        delta_t_ns = combine_field(time[1:4], 3)
        time_s = combine_field(time[4:6], 3) #+ 34200
        time_ns = combine_field(time[6:], 3)

        return delta_t_s, delta_t_ns, time_s, time_ns
    # only time given
    elif time.shape[0] == 5:
        # convert time_s to seconds after midnight
        time_s = combine_field(time[:2], 3) #+ 34200
        time_ns = combine_field(time[2:], 3)

        return time_s, time_ns
