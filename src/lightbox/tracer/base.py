from __future__ import annotations

from types import TracebackType
from typing import Any, Iterable, Optional, Type

import torch

from ..lens import Lens
from .events import EventBus


class Tracer:
    def __init__(self, target: torch.nn.Module | Lens, *args, **kwargs):
        if isinstance(target, Lens):
            self._lens = target
            self._owns_lens = False
        else:
            self._lens = Lens(target)
            self._owns_lens = True
        self._args = args
        self._kwargs = kwargs
        self._event_bus = EventBus(self._ensure_run)
        self._ran = False
        self._running = False
        self._result: Any = None
        self._cache_controller = None
        self._closed = False

    def __enter__(self) -> "Tracer":
        if self._closed:
            raise RuntimeError("tracer closed")
        self._event_bus.activate()
        return self

    def __exit__(self, exc_type: Optional[Type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]) -> bool:
        try:
            if exc_type is None:
                self._ensure_run()
        finally:
            self.close()
        return False

    @property
    def lens(self) -> Lens:
        return self._lens

    @property
    def ran(self) -> bool:
        return self._ran

    @property
    def result(self) -> Any:
        if not self._ran:
            self._ensure_run()
        return self._result

    def run(self) -> Any:
        self._ensure_run()
        return self._result

    def _ensure_run(self) -> None:
        if self._ran or self._running:
            return
        if self._closed:
            raise RuntimeError("tracer closed")
        self._running = True
        try:
            result = self._lens.module(*self._args, **self._kwargs)
        finally:
            self._running = False
        self._result = result
        self._ran = True

    def cache(self, modules: Optional[Iterable[str | Lens]] = None, include_inputs: bool = False, include_output: bool = True, device: torch.device | str | None = None):
        if self._cache_controller is None:
            from .cache import CacheController

            self._cache_controller = CacheController(self)
        return self._cache_controller.collect(modules, include_inputs=include_inputs, include_output=include_output, device=device)

    def event_bus(self) -> EventBus:
        return self._event_bus

    def interleaver(self) -> EventBus:
        return self._event_bus

    def call_args(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return self._args, dict(self._kwargs)

    def close(self) -> None:
        if self._closed:
            return
        self._event_bus.deactivate()
        if self._owns_lens:
            self._lens.close()
        self._closed = True
