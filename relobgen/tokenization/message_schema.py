"""Canonical semantic fields and token layout for one LOBS5 message."""

from __future__ import annotations

from dataclasses import dataclass


RAW_MESSAGE_FIELD_NAMES = (
    "order_id",
    "event_type",
    "direction",
    "absolute_price",
    "price",
    "size",
    "delta_t_s",
    "delta_t_ns",
    "time_s",
    "time_ns",
    "price_ref",
    "size_ref",
    "time_s_ref",
    "time_ns_ref",
)
RAW_MESSAGE_INDEX = {
    name: index for index, name in enumerate(RAW_MESSAGE_FIELD_NAMES)
}
RAW_MESSAGE_LENGTH = len(RAW_MESSAGE_FIELD_NAMES)


@dataclass(frozen=True)
class MessageFieldSpec:
    """One semantic field and the vocabulary codec for each of its tokens."""

    name: str
    raw_index: int
    token_codecs: tuple[str, ...]
    is_reference: bool = False

    @property
    def width(self) -> int:
        return len(self.token_codecs)


FIELD_SPECS = (
    MessageFieldSpec("event_type", RAW_MESSAGE_INDEX["event_type"], ("event_type",)),
    MessageFieldSpec("direction", RAW_MESSAGE_INDEX["direction"], ("direction",)),
    MessageFieldSpec("price", RAW_MESSAGE_INDEX["price"], ("sign", "price")),
    MessageFieldSpec("size", RAW_MESSAGE_INDEX["size"], ("size",)),
    MessageFieldSpec("delta_t_s", RAW_MESSAGE_INDEX["delta_t_s"], ("time",)),
    MessageFieldSpec(
        "delta_t_ns", RAW_MESSAGE_INDEX["delta_t_ns"], ("time", "time", "time")
    ),
    MessageFieldSpec("time_s", RAW_MESSAGE_INDEX["time_s"], ("time", "time")),
    MessageFieldSpec(
        "time_ns", RAW_MESSAGE_INDEX["time_ns"], ("time", "time", "time")
    ),
    MessageFieldSpec(
        "price_ref",
        RAW_MESSAGE_INDEX["price_ref"],
        ("sign", "price"),
        is_reference=True,
    ),
    MessageFieldSpec(
        "size_ref", RAW_MESSAGE_INDEX["size_ref"], ("size",), is_reference=True
    ),
    MessageFieldSpec(
        "time_s_ref",
        RAW_MESSAGE_INDEX["time_s_ref"],
        ("time", "time"),
        is_reference=True,
    ),
    MessageFieldSpec(
        "time_ns_ref",
        RAW_MESSAGE_INDEX["time_ns_ref"],
        ("time", "time", "time"),
        is_reference=True,
    ),
)

FIELD_BY_NAME = {field.name: field for field in FIELD_SPECS}
FIELD_NAMES = tuple(field.name for field in FIELD_SPECS)
FIELD_WIDTHS = tuple(field.width for field in FIELD_SPECS)
REFERENCE_FIELD_NAMES = tuple(field.name for field in FIELD_SPECS if field.is_reference)
NEW_MESSAGE_FIELD_NAMES = tuple(field.name for field in FIELD_SPECS if not field.is_reference)

_EXTERNAL_FIELD_SLICES: dict[str, slice] = {}
_start = 0
for _field in FIELD_SPECS:
    _stop = _start + _field.width
    _EXTERNAL_FIELD_SLICES[_field.name] = slice(_start, _stop)
    _start = _stop

EXTERNAL_MESSAGE_LENGTH = _start
NEW_MESSAGE_TOKEN_LENGTH = sum(
    field.width for field in FIELD_SPECS if not field.is_reference
)


def external_field_slice(name: str) -> slice:
    """Return a semantic field's slice in the external 22-token layout."""
    try:
        return _EXTERNAL_FIELD_SLICES[name]
    except KeyError as exc:
        choices = ", ".join(FIELD_NAMES)
        raise ValueError(f"unknown message field {name!r}; expected one of: {choices}") from exc
