from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .proxy import _Proxy


class SavedValue(_Proxy):
    def __init__(self, ensure_runtime: Callable[[], None]):
        self._ensure_runtime = ensure_runtime
        self._ready = False
        self._value: Any = None

    def bind(self, value: Any) -> None:
        self._value = value
        self._ready = True

    def _require(self) -> Any:
        if not self._ready:
            self._ensure_runtime()
        if not self._ready:
            raise RuntimeError("value not available")
        return self._value

    @property
    def value(self) -> Any:
        return self._require()

    def __repr__(self) -> str:
        if self._ready:
            return repr(self._value)
        return "<SavedValue pending>"


@dataclass
class EventPlan:
    saves: List[SavedValue] = field(default_factory=list)
    transforms: List[Callable[[Any], Any]] = field(default_factory=list)


class EventStream:
    def __init__(self, ensure_runtime: Callable[[], None]):
        self._ensure_runtime = ensure_runtime
        self._cursor = 0
        self._events: Dict[int, EventPlan] = {}
        self._resolved: Dict[int, Any] = {}
        self._latest_index: Optional[int] = None

    def _index(self, offset: int) -> int:
        idx = self._cursor + offset
        if idx < 0:
            raise IndexError("offset before first event")
        return idx

    def _plan(self, idx: int) -> EventPlan:
        return self._events.setdefault(idx, EventPlan())

    def save(self, offset: int = 0) -> SavedValue:
        idx = self._index(offset)
        saved = SavedValue(self._ensure_runtime)
        if idx in self._resolved:
            saved.bind(self._resolved[idx])
            return saved
        self._plan(idx).saves.append(saved)
        return saved

    def transform(self, fn: Callable[[Any], Any], offset: int = 0) -> None:
        idx = self._index(offset)
        if idx in self._resolved:
            raise RuntimeError("event already resolved")
        self._plan(idx).transforms.append(fn)

    def resolve(self, value: Any) -> Any:
        idx = self._cursor
        plan = self._events.pop(idx, None)
        result = value
        if plan:
            for fn in plan.transforms:
                result = fn(result)
        self._resolved[idx] = result
        self._latest_index = idx
        if plan:
            for saved in plan.saves:
                saved.bind(result)
        self._cursor += 1
        return result

    def last(self) -> Any:
        if self._latest_index is None:
            self._ensure_runtime()
        if self._latest_index is None:
            raise RuntimeError("no events recorded")
        return self._resolved[self._latest_index]


class EventBus:
    def __init__(self, ensure_runtime: Callable[[], None]):
        self._ensure_runtime = ensure_runtime
        self._streams: Dict[str, EventStream] = {}
        self._token = None

    def activate(self):
        self._token = _ACTIVE.set(self)
        return self

    def deactivate(self):
        if self._token is not None:
            _ACTIVE.reset(self._token)
            self._token = None

    def stream(self, key: str) -> EventStream:
        stream = self._streams.get(key)
        if stream is None:
            stream = EventStream(self._ensure_runtime)
            self._streams[key] = stream
        return stream

    def handle(self, key: str) -> "EventHandle":
        return EventHandle(self, key)

    def ensure_runtime(self) -> None:
        self._ensure_runtime()


class EventHandle:
    def __init__(self, event_bus: EventBus, key: str):
        self._event_bus = event_bus
        self._key = key

    def save(self, offset: int = 0) -> SavedValue:
        return self._event_bus.stream(self._key).save(offset)

    def transform(self, fn: Callable[[Any], Any], offset: int = 0) -> None:
        self._event_bus.stream(self._key).transform(fn, offset)

    def swap(self, value: Any, offset: int = 0) -> None:
        self.transform(lambda _: value, offset)

    def resolve(self, value: Any) -> Any:
        return self._event_bus.stream(self._key).resolve(value)

    def last(self) -> Any:
        return self._event_bus.stream(self._key).last()

    def ensure(self) -> None:
        self._event_bus.ensure_runtime()


_ACTIVE: contextvars.ContextVar[Optional[EventBus]] = contextvars.ContextVar("lightbox_event_bus", default=None)


def current_event_bus() -> Optional[EventBus]:
    return _ACTIVE.get()


@contextlib.contextmanager
def use_event_bus(event_bus: EventBus):
    token = _ACTIVE.set(event_bus)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
