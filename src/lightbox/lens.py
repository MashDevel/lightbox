from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, Mapping, Optional

import torch

from .tracer.events import EventHandle, SavedValue, current_event_bus
from .tracer.utils import walk_modules
from .utils import _clone_like


@dataclass(frozen=True)
class FunctionInputs:
    args: tuple[Any, ...] = field(default_factory=tuple)
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))

    @classmethod
    def from_value(cls, value: Any) -> "FunctionInputs":
        if isinstance(value, cls):
            return value
        if isinstance(value, tuple):
            if len(value) == 2 and isinstance(value[1], dict):
                args, kwargs = value
            else:
                args, kwargs = value, {}
        elif isinstance(value, dict):
            args, kwargs = (), value
        else:
            args, kwargs = (value,), {}
        return cls(args, kwargs)

    def materialize(self) -> tuple[tuple[Any, ...], Dict[str, Any]]:
        return self.args, dict(self.kwargs)

    def _first_key(self) -> int | str:
        if self.args:
            return 0
        if self.kwargs:
            return next(iter(self.kwargs))
        raise IndexError("no inputs")

    def first(self) -> Any:
        key = self._first_key()
        if isinstance(key, int):
            return self.args[key]
        return self.kwargs[key]

    def set_first(self, value: Any) -> "FunctionInputs":
        return self.assign(self._first_key(), value)

    def assign(self, key: Any, value: Any) -> "FunctionInputs":
        if isinstance(key, int):
            args = list(self.args)
            if key >= len(args):
                raise IndexError("input index out of range")
            args[key] = value
            return FunctionInputs(tuple(args), self.kwargs)
        if isinstance(key, str):
            if key not in self.kwargs:
                raise KeyError(key)
            updated = dict(self.kwargs)
            updated[key] = value
            return FunctionInputs(self.args, updated)
        raise TypeError("invalid key for FunctionInputs")

    def replace(self, *, args: Iterable[Any] | None = None, kwargs: Mapping[str, Any] | None = None) -> "FunctionInputs":
        new_args = tuple(self.args) if args is None else tuple(args)
        new_kwargs = dict(self.kwargs) if kwargs is None else dict(kwargs)
        return FunctionInputs(new_args, new_kwargs)

    def __iter__(self):
        return iter((self.args, dict(self.kwargs)))

    def __repr__(self) -> str:
        return f"FunctionInputs(args={self.args}, kwargs={dict(self.kwargs)})"


class LensPortal:
    def __init__(self, lens: "Lens", kind: str):
        self._lens = lens
        self._kind = kind

    def _event_handle(self) -> Optional[EventHandle]:
        event_bus = current_event_bus()
        if event_bus is None:
            return None
        return event_bus.handle(self._lens.event_key(self._kind))

    def _prepare(self, value: Any) -> Any:
        if self._kind == "inputs":
            return FunctionInputs.from_value(value)
        return value

    def _wrap(self, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def wrapped(current: Any) -> Any:
            payload = self._prepare(current)
            result = fn(payload)
            if result is None:
                return payload
            return self._prepare(result)

        return wrapped

    def save(self, offset: int = 0) -> SavedValue:
        handle = self._event_handle()
        if handle is None:
            saved = SavedValue(lambda: None)
            current = self._lens._last_value(self._kind)
            if current is None:
                raise RuntimeError("no recorded value")
            saved.bind(current)
            return saved
        return handle.save(offset)

    def swap(self, value: Any, offset: int = 0) -> None:
        handle = self._event_handle()
        payload = self._prepare(value)
        if handle is None:
            raise RuntimeError("swaps require active tracer")
        handle.swap(payload, offset)

    def transform(self, fn: Callable[[Any], Any], offset: int = 0) -> None:
        handle = self._event_handle()
        if handle is None:
            raise RuntimeError("transforms require active tracer")
        handle.transform(self._wrap(fn), offset)

    @property
    def first(self) -> Any:
        if self._kind != "inputs":
            raise AttributeError("first is only available for input portal")
        data = FunctionInputs.from_value(self.value)
        return data.first()

    def set_first(self, value: Any, offset: int = 0) -> None:
        if self._kind != "inputs":
            raise AttributeError("set_first is only available for input portal")

        def mutate(data: FunctionInputs) -> FunctionInputs:
            return data.set_first(value)

        self.transform(mutate, offset)

    def assign(self, key: Any, value: Any, offset: int = 0) -> None:
        if self._kind != "inputs":
            raise AttributeError("assign is only available for input portal")

        def mutate(data: FunctionInputs) -> FunctionInputs:
            return data.assign(key, value)

        self.transform(mutate, offset)

    def __setitem__(self, key: Any, value: Any) -> None:
        if self._kind == "inputs":
            self.assign(key, value)
        else:
            def mutate(current: Any) -> Any:
                target = _clone_like(current)
                if isinstance(target, tuple):
                    sequence = list(target)
                    sequence[key] = value
                    if hasattr(target, "_fields"):
                        return type(target)(*sequence)
                    try:
                        return type(target)(sequence)
                    except TypeError:
                        return tuple(sequence)
                target[key] = value
                return target

            self.transform(mutate)

    @property
    def value(self) -> Any:
        handle = self._event_handle()
        if handle is None:
            current = self._lens._last_value(self._kind)
            if current is None:
                raise RuntimeError("no recorded value")
            return current
        return handle.last()

class Lens:
    def __init__(self, module: torch.nn.Module, name: str | None = None, parent: Optional["Lens"] = None, root: Optional["Lens"] = None, lazy: Optional[bool] = None):
        self._module = module
        self._name = name or module.__class__.__name__.lower()
        self._parent = parent
        self._path = self._compute_path(name, parent)
        self._root = root or self
        if parent is None:
            self._lazy = bool(lazy)
        else:
            self._lazy = parent._lazy if lazy is None else bool(lazy)
        self._children: Dict[str, Lens] = {}
        self._pending_children: Dict[str, torch.nn.Module] = {}
        self._last_inputs: Optional[FunctionInputs] = None
        self._last_output: Any = None
        self._inputs_portal = LensPortal(self, "inputs")
        self._output_portal = LensPortal(self, "output")
        self._pre_handle = self._module.register_forward_pre_hook(self._run_pre_hook, with_kwargs=True)
        self._post_handle = self._module.register_forward_hook(self._run_post_hook, with_kwargs=True)
        self._closed = False
        self._build_children()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for child in self._children.values():
            child.close()
        if self._pre_handle is not None:
            self._pre_handle.remove()
            self._pre_handle = None
        if self._post_handle is not None:
            self._post_handle.remove()
            self._post_handle = None

    def __enter__(self) -> "Lens":
        if self._closed:
            raise RuntimeError("lens closed")
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def _compute_path(self, name: Optional[str], parent: Optional["Lens"]) -> str:
        if not name or parent is None:
            return name or ""
        if not parent._path:
            return name
        return f"{parent._path}.{name}"

    def _can_bind_attr(self, name: str) -> bool:
        return (
            isinstance(name, str)
            and name.isidentifier()
            and not hasattr(Lens, name)
            and name not in self.__dict__
        )

    def _build_children(self) -> None:
        for child_name, child_module in self._module.named_children():
            if self._lazy:
                self._pending_children[child_name] = child_module
                continue
            child = Lens(child_module, child_name, self, self._root)
            self._children[child_name] = child
            if self._can_bind_attr(child_name):
                setattr(self, child_name, child)

    def _materialize_child(self, name: str) -> "Lens":
        module = self._pending_children.pop(name)
        child = Lens(module, name, self, self._root)
        self._children[name] = child
        if self._can_bind_attr(name):
            setattr(self, name, child)
        return child

    def __getitem__(self, key: Any) -> "Lens":
        key_str = str(key)
        if key_str in self._children:
            return self._children[key_str]
        if self._lazy and key_str in self._pending_children:
            return self._materialize_child(key_str)
        raise KeyError(key)

    def __getattr__(self, name: str) -> Any:
        if self._lazy and name in self._pending_children:
            return self._materialize_child(name)
        raise AttributeError(name)

    def __dir__(self) -> list[str]:
        entries = set(super().__dir__())
        entries.update(name for name in self.__dict__ if isinstance(name, str) and name.isidentifier())
        entries.update(
            name
            for name in self._children
            if isinstance(name, str) and name.isidentifier() and not hasattr(Lens, name)
        )
        if self._lazy:
            entries.update(
                name
                for name in self._pending_children
                if isinstance(name, str) and name.isidentifier() and not hasattr(Lens, name)
            )
        return sorted(entries)

    def __repr__(self) -> str:
        return f"Lens(path='{self._path}' module={self._module.__class__.__name__})"

    @property
    def module(self) -> torch.nn.Module:
        return self._module

    @property
    def path(self) -> str:
        return self._path or self._name

    @property
    def inputs(self) -> LensPortal:
        return self._inputs_portal

    @inputs.setter
    def inputs(self, value: Any) -> None:
        self._inputs_portal.swap(value)

    @property
    def output(self) -> LensPortal:
        return self._output_portal

    @output.setter
    def output(self, value: Any) -> None:
        self._output_portal.swap(value)

    @property
    def source(self) -> str:
        try:
            return inspect.getsource(self._module.forward)
        except OSError:
            return ""

    def event_key(self, kind: str) -> str:
        if self._path:
            return f"{self._path}.{kind}"
        return kind

    def _last_value(self, kind: str) -> Any:
        if kind == "inputs":
            return self._last_inputs
        if kind == "output":
            return self._last_output
        raise KeyError(kind)

    def _run_pre_hook(self, module: torch.nn.Module, args, kwargs):
        payload = FunctionInputs(args, kwargs)
        self._last_inputs = payload
        event_bus = current_event_bus()
        if event_bus is None:
            return None
        handle = event_bus.handle(self.event_key("inputs"))
        result = handle.resolve(payload)
        data = FunctionInputs.from_value(result)
        self._last_inputs = data
        return data.materialize()

    def _run_post_hook(self, module: torch.nn.Module, args, kwargs, output):
        self._last_output = output
        event_bus = current_event_bus()
        if event_bus is None:
            return output
        handle = event_bus.handle(self.event_key("output"))
        result = handle.resolve(output)
        self._last_output = result
        return result

    def walk(self):
        for path, module in walk_modules(self._module):
            yield path, module
