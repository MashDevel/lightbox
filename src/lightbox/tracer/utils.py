from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable

_SENTINEL = object()


def apply(module, fn: Callable[[object], None]) -> None:
    fn(module)
    for child in module.children() if hasattr(module, "children") else []:
        apply(child, fn)


@contextlib.contextmanager
def patch(obj: object, name: str, value: object):
    original = getattr(obj, name, _SENTINEL)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if original is _SENTINEL:
            delattr(obj, name)
        else:
            setattr(obj, name, original)


def walk_modules(root) -> Iterable[tuple[str, object]]:
    stack = [(root, "")]
    while stack:
        module, prefix = stack.pop()
        yield prefix.rstrip("."), module
        for name, child in reversed(list(module.named_children())):
            stack.append((child, f"{prefix}{name}."))


def ensure_tuple(value):
    if isinstance(value, tuple):
        return value
    return (value,)


def ensure_dict(kwargs):
    if kwargs is None:
        return {}
    return dict(kwargs)
