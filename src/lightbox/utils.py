from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .lens import FunctionInputs

__all__ = ["to_device", "resolve_path", "move_to_device"]


def _clone_like(value: Any) -> Any:
    if hasattr(value, "clone") and callable(getattr(value, "clone")):
        try:
            return value.clone()
        except TypeError:
            pass
    if isinstance(value, tuple):
        return tuple(_clone_like(v) for v in value)
    if isinstance(value, list):
        return [_clone_like(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _clone_like(v) for k, v in value.items()}
    return value


def to_device(batch: Mapping[str, torch.Tensor], device: torch.device | str) -> dict[str, torch.Tensor]:
    converted = move_to_device(batch, device)
    if not isinstance(converted, Mapping):
        raise TypeError("to_device requires a mapping input")
    return dict(converted)


def resolve_path(lens, path: str):
    def _is_index(segment: str) -> bool:
        if not segment:
            return False
        head = segment[0]
        if head in {"+", "-"}:
            return len(segment) > 1 and segment[1:].isdigit()
        return segment.isdigit()

    node = lens
    for part in path.split("."):
        if not part:
            continue
        if _is_index(part):
            index = int(part, 10)
            try:
                node = node[index]
            except (KeyError, IndexError, TypeError) as exc:
                raise KeyError(part) from exc
        else:
            children = getattr(node, "_children", None)
            if isinstance(children, Mapping) and part in children:
                node = children[part]
                continue
            pending = getattr(node, "_pending_children", None)
            can_materialize = hasattr(node, "_materialize_child")
            if (
                getattr(node, "_lazy", False)
                and isinstance(pending, Mapping)
                and part in pending
                and can_materialize
            ):
                node = node._materialize_child(part)
                continue
            try:
                node = getattr(node, part)
            except AttributeError as exc:
                raise AttributeError(part) from exc
    return node


def move_to_device(value: Any, device: torch.device | str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    try:
        from .lens import FunctionInputs as _FunctionInputs
    except ImportError:
        _FunctionInputs = None
    if _FunctionInputs is not None and isinstance(value, _FunctionInputs):
        converted_args = tuple(move_to_device(arg, device) for arg in value.args)
        converted_kwargs = {key: move_to_device(item, device) for key, item in value.kwargs.items()}
        return _FunctionInputs(converted_args, converted_kwargs)
    if isinstance(value, Mapping):
        try:
            return type(value)((key, move_to_device(item, device)) for key, item in value.items())
        except TypeError:
            return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        converted = [move_to_device(item, device) for item in value]
        if isinstance(value, tuple):
            if hasattr(value, "_fields"):
                return type(value)(*converted)
            try:
                return type(value)(converted)
            except TypeError:
                return tuple(converted)
        return type(value)(converted) if not isinstance(value, list) else converted
    return value
