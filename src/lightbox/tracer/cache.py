from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

from .events import SavedValue
from ..utils import move_to_device, resolve_path

if TYPE_CHECKING:
    from ..lens import Lens


class CacheEntry:
    def __init__(self, path: str, inputs: List[SavedValue], outputs: List[SavedValue]):
        self._path = path
        self._inputs = inputs
        self._outputs = outputs

    @property
    def path(self) -> str:
        return self._path

    @property
    def inputs(self) -> Any:
        values = [saved.value for saved in self._inputs]
        if not values:
            return None
        if len(values) == 1:
            return values[0]
        return values

    @property
    def outputs(self) -> Any:
        values = [saved.value for saved in self._outputs]
        if not values:
            return None
        if len(values) == 1:
            return values[0]
        return values

    @property
    def input(self) -> Any:
        return self.inputs

    @property
    def output(self) -> Any:
        return self.outputs

    def raw_inputs(self) -> List[SavedValue]:
        return list(self._inputs)

    def raw_outputs(self) -> List[SavedValue]:
        return list(self._outputs)

    def to(self, device: Any) -> "CacheEntry":
        converted_inputs = self._convert(self._inputs, device)
        converted_outputs = self._convert(self._outputs, device)
        return CacheEntry(path=self._path, inputs=converted_inputs, outputs=converted_outputs)

    def _convert(self, values: List[SavedValue], device: Any) -> List[SavedValue]:
        converted: List[SavedValue] = []
        for saved in values:
            material = move_to_device(saved.value, device)
            holder = SavedValue(lambda: None)
            holder.bind(material)
            converted.append(holder)
        return converted


class CacheResult:
    def __init__(self, entries: Dict[str, CacheEntry]):
        self._entries = entries

    def __getitem__(self, key: str) -> CacheEntry:
        return self._entries[key]

    def __iter__(self):
        return iter(self._entries)

    def keys(self):
        return self._entries.keys()

    def items(self):
        return self._entries.items()

    def values(self):
        return self._entries.values()

    def to_dict(self) -> Dict[str, CacheEntry]:
        return dict(self._entries)

    def to(self, device: Any) -> "CacheResult":
        entries = {path: entry.to(device) for path, entry in self._entries.items()}
        return CacheResult(entries)


class CacheController:
    def __init__(self, tracer):
        self._tracer = tracer

    def collect(self, modules: Optional[Iterable[str | Lens]] = None, include_inputs: bool = False, include_output: bool = True, device: Any = None) -> CacheResult:
        targets = list(self._resolve_targets(modules))
        saved_inputs: Dict[str, list] = {}
        saved_outputs: Dict[str, list] = {}
        for lens in targets:
            path = lens.path
            if include_inputs:
                saved_inputs.setdefault(path, []).append(lens.inputs.save())
            if include_output:
                saved_outputs.setdefault(path, []).append(lens.output.save())
        entries: Dict[str, CacheEntry] = {}
        for path in set(saved_inputs) | set(saved_outputs):
            inputs = saved_inputs.get(path, [])
            outputs = saved_outputs.get(path, [])
            entries[path] = CacheEntry(path=path, inputs=inputs, outputs=outputs)
        result = CacheResult(entries)
        if device is not None:
            return result.to(device)
        return result

    def _resolve_targets(self, modules: Optional[Iterable[str | Lens]]) -> Iterable[Lens]:
        from ..lens import Lens
        if modules is None:
            yield self._tracer.lens
            return
        for item in modules:
            if isinstance(item, Lens):
                yield item
                continue
            if isinstance(item, str):
                yield self._resolve_path(item)
                continue
            raise TypeError("cache modules must be Lens or path string")

    def _resolve_path(self, path: str) -> Lens:
        return resolve_path(self._tracer.lens, path)
