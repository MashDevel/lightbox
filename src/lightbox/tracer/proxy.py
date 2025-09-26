from __future__ import annotations

from typing import Any, Callable, Iterable


class _Proxy:
    def _require(self) -> Any:
        raise NotImplementedError

    def __repr__(self) -> str:
        return repr(self._require())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._require(), name)

    def __getitem__(self, key: Any) -> Any:
        return self._require()[key]

    def __iter__(self) -> Iterable[Any]:
        return iter(self._require())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._require()(*args, **kwargs)

    def __bool__(self) -> bool:
        return bool(self._require())

    def __torch_function__(self, func: Callable[..., Any], types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        kwargs = kwargs or {}
        resolved = self._require()
        replaced_args = tuple(resolved if arg is self else arg for arg in args)
        replaced_kwargs = {k: (resolved if v is self else v) for k, v in kwargs.items()}
        return func(*replaced_args, **replaced_kwargs)
