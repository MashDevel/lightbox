from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import torch

from .proxy import _Proxy
from ..utils import _clone_like


class GradSlot:
    def __init__(self, tensor: torch.Tensor | None = None):
        self._transforms: list[Callable[[torch.Tensor], torch.Tensor]] = []
        self._ready = False
        self._value: torch.Tensor | None = None
        self._original: torch.Tensor | None = None
        self._handle = None
        self._tensor = tensor

    def schedule(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        if self._ready and self._value is not None:
            result = fn(self._value)
            if isinstance(self._value, torch.Tensor) and isinstance(result, torch.Tensor):
                self._value.copy_(result)
                if self._tensor is not None and self._tensor.grad is not None:
                    self._tensor.grad.copy_(self._value)
            else:
                self._value = result
            return
        self._transforms.append(fn)

    def apply(self, grad: torch.Tensor) -> torch.Tensor:
        self._original = grad
        result = grad
        for fn in self._transforms:
            result = fn(result)
        self._value = result
        self._ready = True
        self.cleanup()
        return result

    def require(self) -> torch.Tensor:
        if not self._ready or self._value is None:
            raise RuntimeError("gradient not available")
        return self._value

    def original(self) -> torch.Tensor:
        if self._original is None:
            raise RuntimeError("gradient not available")
        return self._original

    @property
    def ready(self) -> bool:
        return self._ready

    def bind(self, handle) -> None:
        self._handle = handle

    def cleanup(self) -> None:
        if self._handle is not None:
            handle = self._handle
            self._handle = None
            handle.remove()


class GradValue(_Proxy):
    def __init__(self, slot: GradSlot):
        self._slot = slot

    def set(self, value: torch.Tensor) -> None:
        self._slot.schedule(lambda _: value)

    def __setitem__(self, key, value) -> None:
        def mutate(current: torch.Tensor) -> torch.Tensor:
            target = _clone_like(current)
            target[key] = value
            return target

        self._slot.schedule(mutate)

    def _require(self) -> torch.Tensor:
        return self._slot.require()

    @property
    def data(self) -> torch.Tensor:
        return self._require()


@dataclass
class GradContext:
    value: GradValue
    slot: GradSlot

    @property
    def ready(self) -> bool:
        return self.slot.ready

    @property
    def grad(self) -> torch.Tensor:
        return self.slot.require()

    @property
    def original(self) -> torch.Tensor:
        return self.slot.original()


@contextmanager
def grad(tensor: torch.Tensor) -> GradContext:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("grad() expects a torch.Tensor")
    slot = GradSlot(tensor)

    def hook(grad_value: torch.Tensor) -> torch.Tensor:
        return slot.apply(grad_value)

    handle = tensor.register_hook(hook)
    slot.bind(handle)
    try:
        yield GradContext(value=GradValue(slot), slot=slot)
    finally:
        slot.cleanup()
