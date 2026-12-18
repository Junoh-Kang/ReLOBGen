"""AlphaTrade import boundary for first-party inference modules."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ALPHATRADE_ROOT = REPO_ROOT / "third_party" / "AlphaTrade"
EXPECTED_ALPHATRADE_COMMIT = "ec2c953e88c55b3193388c0c62c3ab5ed56fbb08"


class _LazyAlphaTradeModule:
    def __init__(self, module_name: str) -> None:
        self.module_name = module_name

    def __getattr__(self, name: str):
        return getattr(import_alphatrade_module(self.module_name), name)


orderbook_arrays = _LazyAlphaTradeModule(
    "gymnax_exchange.jaxob.JaxOrderBookArrays"
)


def prepare_alphatrade_path() -> Path:
    """Add an AlphaTrade checkout to import path and validate gymnax_exchange."""
    root_path = Path(DEFAULT_ALPHATRADE_ROOT).expanduser()
    if not root_path.exists():
        raise ModuleNotFoundError(f"gymnax_exchange not importable from missing AlphaTrade root: {root_path}")
    if not (root_path / "gymnax_exchange").exists():
        raise ModuleNotFoundError(f"gymnax_exchange not importable from AlphaTrade root: {root_path}")

    root_str = str(root_path)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    importlib.invalidate_caches()

    try:
        importlib.import_module("gymnax_exchange.jaxob.jorderbook")
        importlib.import_module("gymnax_exchange.jaxob.JaxOrderBookArrays")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"gymnax_exchange not importable from AlphaTrade root: {root_path}"
        ) from exc
    return root_path


def import_alphatrade_module(module_name: str):
    prepare_alphatrade_path()
    return importlib.import_module(module_name)
