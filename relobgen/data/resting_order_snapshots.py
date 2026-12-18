"""Storage and indexed access for sparse resting-order snapshots."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np


RESTING_ORDER_COLUMNS = (
    "order_id",
    "side",
    "absolute_price",
    "uncapped_remaining_size",
    "original_add_time_s",
    "original_add_time_ns",
)
_NPZ_KEYS = frozenset({"offsets", "orders", "depth", "stride"})


class RestingOrderSnapshots:
    """Read sparse snapshots through their aligned processed-book indices."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as archive:
            keys = frozenset(archive.files)
            if keys != _NPZ_KEYS:
                raise ValueError(
                    "resting-order snapshot archive must contain exactly "
                    f"{sorted(_NPZ_KEYS)}, got {sorted(keys)}"
                )
            offsets = archive["offsets"]
            orders = archive["orders"]
            depth = archive["depth"]
            stride = archive["stride"]

        self.offsets, self.orders, self.depth, self.stride = (
            _validate_snapshot_arrays(offsets, orders, depth, stride)
        )

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, book_index: int) -> np.ndarray:
        if isinstance(book_index, (bool, np.bool_)) or not isinstance(
            book_index,
            (int, np.integer),
        ):
            raise TypeError("book_index must be an integer")
        book_index = int(book_index)
        if book_index < 0:
            raise IndexError("book_index must be non-negative")
        if book_index % self.stride != 0:
            raise IndexError(
                f"book_index {book_index} is not stored at stride {self.stride}"
            )
        snapshot_index = book_index // self.stride
        if snapshot_index >= len(self):
            raise IndexError(f"book_index {book_index} is outside the stored snapshots")
        start = int(self.offsets[snapshot_index])
        end = int(self.offsets[snapshot_index + 1])
        return self.orders[start:end]


def save_resting_order_snapshots(
    path: str | Path,
    *,
    offsets: np.ndarray,
    orders: np.ndarray,
    depth: int,
    stride: int,
) -> None:
    """Validate and atomically write one uncompressed snapshot archive."""
    depth_value = _positive_int32_scalar(depth, "depth")
    stride_value = _positive_int32_scalar(stride, "stride")
    offsets, orders, depth, stride = _validate_snapshot_arrays(
        offsets,
        orders,
        depth_value,
        stride_value,
    )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp.npz",
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
    try:
        np.savez(
            temporary_path,
            offsets=offsets,
            orders=orders,
            depth=np.asarray(depth, dtype=np.int32),
            stride=np.asarray(stride, dtype=np.int32),
        )
        temporary_path.chmod(0o644)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _validate_snapshot_arrays(
    offsets: np.ndarray,
    orders: np.ndarray,
    depth: np.ndarray,
    stride: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    offsets = np.asarray(offsets)
    orders = np.asarray(orders)
    depth = np.asarray(depth)
    stride = np.asarray(stride)

    if offsets.dtype != np.int64 or offsets.ndim != 1 or len(offsets) == 0:
        raise ValueError("offsets must be a non-empty int64 vector")
    if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("offsets must start at zero and be nondecreasing")
    if orders.dtype != np.int32 or orders.ndim != 2 or orders.shape[1:] != (6,):
        raise ValueError("orders must have shape (N, 6) and dtype int32")
    if offsets[-1] != len(orders):
        raise ValueError("the final offset must equal the number of orders")
    if len(orders):
        if not np.isin(orders[:, 1], (-1, 1)).all():
            raise ValueError("resting-order sides must be -1 or 1")
        if np.any(orders[:, 3] <= 0):
            raise ValueError("resting-order remaining sizes must be positive")
    if depth.dtype != np.int32 or depth.ndim != 0 or int(depth) <= 0:
        raise ValueError("depth must be a positive int32 scalar")
    if stride.dtype != np.int32 or stride.ndim != 0 or int(stride) <= 0:
        raise ValueError("stride must be a positive int32 scalar")
    return offsets, orders, int(depth), int(stride)


def _positive_int32_scalar(value: int, name: str) -> np.ndarray:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise ValueError(f"{name} must be a positive int32 scalar")
    value = int(value)
    if value <= 0 or value > np.iinfo(np.int32).max:
        raise ValueError(f"{name} must be a positive int32 scalar")
    return np.asarray(value, dtype=np.int32)
