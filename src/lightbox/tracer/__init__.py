from __future__ import annotations

from typing import Any

from .astwrap import BlockNotFoundError, TraceBlock, build_trace_block
from .cache import CacheController, CacheEntry, CacheResult
from .grad import GradContext, grad

__all__ = [
    "BlockNotFoundError",
    "TraceBlock",
    "build_trace_block",
    "CacheController",
    "CacheEntry",
    "CacheResult",
    "GradContext",
    "grad",
    "Tracer",
]


def __getattr__(name: str) -> Any:
    if name == "Tracer":
        from .base import Tracer

        return Tracer
    raise AttributeError(f"module {__name__} has no attribute {name}")


def __dir__() -> list[str]:
    return sorted(__all__)
