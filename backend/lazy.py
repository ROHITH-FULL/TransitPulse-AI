"""
TransitPulse AI - Lazy Proxy Utility
Transparently defers heavy module imports, machine learning frameworks, and singleton
service initializations until first attribute access or method invocation.
Conserves memory on constrained cloud deployment tiers (Render 512 MB).
"""

from typing import Callable, Any


class LazyProxy:
    """Transparent proxy that defers target object instantiation until first access."""

    __slots__ = ("_loader", "_instance")

    def __init__(self, loader: Callable[[], Any]):
        object.__setattr__(self, "_loader", loader)
        object.__setattr__(self, "_instance", None)

    def _get_target(self) -> Any:
        inst = object.__getattribute__(self, "_instance")
        if inst is None:
            loader = object.__getattribute__(self, "_loader")
            inst = loader()
            object.__setattr__(self, "_instance", inst)
        return inst

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_target(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._get_target(), name, value)

    def __call__(self, *args, **kwargs) -> Any:
        return self._get_target()(*args, **kwargs)

    def __getitem__(self, item: Any) -> Any:
        return self._get_target()[item]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._get_target()[key] = value

    def __iter__(self):
        return iter(self._get_target())

    def __len__(self) -> int:
        return len(self._get_target())

    def __repr__(self) -> str:
        inst = object.__getattribute__(self, "_instance")
        if inst is None:
            return "<LazyProxy (unloaded)>"
        return repr(inst)

    def __dir__(self):
        return dir(self._get_target())
