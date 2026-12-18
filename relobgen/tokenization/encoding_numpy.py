from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np

from relobgen.tokenization.message_schema import (
    EXTERNAL_MESSAGE_LENGTH,
    FIELD_NAMES,
    FIELD_SPECS,
    FIELD_WIDTHS,
    NEW_MESSAGE_FIELD_NAMES,
    NEW_MESSAGE_TOKEN_LENGTH,
    RAW_MESSAGE_INDEX,
)
from relobgen.tokenization.message_factorization import to_model_order


NA_VAL = -9999
HIDDEN_VAL = -20000
MASK_VAL = -10000


class Vocab:
    MASK_TOK = 0
    HIDDEN_TOK = 1
    NA_TOK = 2

    def __init__(self) -> None:
        self.counter = 3
        self.ENCODING = {}

        self._add_field("time", range(1000))
        self._add_field("event_type", range(1, 5))
        self._add_field("size", range(10000))
        self._add_field("price", range(1000))
        self._add_field("sign", [-1, 1])
        self._add_field("direction", [0, 1])

    def __len__(self):
        return self.counter

    def _add_field(self, name, values):
        enc = [
            (MASK_VAL, Vocab.MASK_TOK),
            (HIDDEN_VAL, Vocab.HIDDEN_TOK),
            (NA_VAL, Vocab.NA_TOK),
        ]
        enc += [(val, self.counter + i) for i, val in enumerate(values)]
        self.counter += len(enc) - 3
        enc = tuple(zip(*enc))
        self.ENCODING[name] = (
            np.array(enc[0], dtype=np.int32),
            np.array(enc[1], dtype=np.int32),
        )


class Message_Tokenizer:
    FIELDS = FIELD_NAMES
    N_NEW_FIELDS = len(NEW_MESSAGE_FIELD_NAMES)
    N_REF_FIELDS = len(FIELDS) - N_NEW_FIELDS
    FIELD_I = {field: i for i, field in enumerate(FIELDS)}
    TOK_LENS = np.array(FIELD_WIDTHS)
    TOK_DELIM = np.cumsum(TOK_LENS[:-1])
    MSG_LEN = EXTERNAL_MESSAGE_LENGTH
    NEW_MSG_LEN = NEW_MESSAGE_TOKEN_LENGTH


def encode_np(ar, ks, vs):
    encoded = vs[np.searchsorted(ks, ar)]
    encoded = np.where(ar == MASK_VAL, Vocab.MASK_TOK, encoded)
    encoded = np.where(ar == HIDDEN_VAL, Vocab.HIDDEN_TOK, encoded)
    return np.where(ar == NA_VAL, Vocab.NA_TOK, encoded)


def split_int_np(x, n_tokens, tok_len, prepend_sign_token=False):
    x = np.asarray(x)
    if prepend_sign_token:
        sign = np.sign(x)
        sign = np.where(sign == 0, -1, sign)

    x = np.abs(x)
    base = 10
    n_digits = n_tokens * tok_len
    div_exp = np.flip(np.arange(0, n_digits, tok_len))
    splits = (x[..., None] // (base ** div_exp)) % (10**tok_len)
    if prepend_sign_token:
        splits = np.concatenate([sign[..., None], splits], axis=-1)
    return splits


def split_field_np(x, n_tokens, tok_len, prepend_sign_token=False):
    total_tokens = n_tokens + int(prepend_sign_token)
    x = np.asarray(x)
    splits = split_int_np(x, n_tokens, tok_len, prepend_sign_token)
    special = np.isin(x, np.array([MASK_VAL, HIDDEN_VAL, NA_VAL]))
    if np.any(special):
        splits = np.where(special[..., None], x[..., None], splits)
    if x.ndim == 0:
        return splits.reshape(total_tokens)
    return splits


def encode_msg_np(msg, encoding: Dict[str, Tuple[np.ndarray, np.ndarray]]):
    return encode_msgs_np(np.asarray(msg)[None, :], encoding)[0]


def encode_msgs_np(messages, encoding):
    np_encoding = {
        key: (np.asarray(ks), np.asarray(vs))
        for key, (ks, vs) in encoding.items()
    }
    messages = np.asarray(messages)
    if messages.ndim == 1:
        messages = messages[None, :]

    def scalar(field: str, codec: str) -> np.ndarray:
        values = messages[:, RAW_MESSAGE_INDEX[field]]
        return encode_np(values, *np_encoding[codec])[:, None]

    def signed_price(field: str) -> np.ndarray:
        parts = split_field_np(messages[:, RAW_MESSAGE_INDEX[field]], 1, 3, True)
        return np.stack(
            [
                encode_np(parts[:, 0], *np_encoding["sign"]),
                encode_np(parts[:, 1], *np_encoding["price"]),
            ],
            axis=-1,
        )

    def time_field(field: str, width: int) -> np.ndarray:
        values = messages[:, RAW_MESSAGE_INDEX[field]]
        parts = values[:, None] if width == 1 else split_field_np(values, width, 3)
        return encode_np(parts, *np_encoding["time"])

    chunks = {
        "event_type": scalar("event_type", "event_type"),
        "direction": scalar("direction", "direction"),
        "price": signed_price("price"),
        "size": scalar("size", "size"),
        "delta_t_s": time_field("delta_t_s", 1),
        "delta_t_ns": time_field("delta_t_ns", 3),
        "time_s": time_field("time_s", 2),
        "time_ns": time_field("time_ns", 3),
        "price_ref": signed_price("price_ref"),
        "size_ref": scalar("size_ref", "size"),
        "time_s_ref": time_field("time_s_ref", 2),
        "time_ns_ref": time_field("time_ns_ref", 3),
    }
    return np.concatenate(
        [chunks[field.name] for field in FIELD_SPECS], axis=-1
    ).astype(np.int32)


def _project_processed_messages(messages) -> np.ndarray:
    """Project add price references to the fixed model-facing representation."""
    values = np.asarray(messages)
    add_rows = values[..., RAW_MESSAGE_INDEX["event_type"]] == 1
    if not np.any(add_rows):
        return values
    projected = np.array(values, copy=True)
    projected[..., RAW_MESSAGE_INDEX["price_ref"]] = np.where(
        add_rows,
        NA_VAL,
        projected[..., RAW_MESSAGE_INDEX["price_ref"]],
    )
    return projected


def encode_processed_messages(
    messages: np.ndarray,
    encoding: Mapping[str, object],
    token_config,
) -> np.ndarray:
    """Encode validated persisted rows into configured model-native tokens."""
    external_tokens = encode_msgs_np(_project_processed_messages(messages), encoding)
    return to_model_order(external_tokens, token_config.factorization)
