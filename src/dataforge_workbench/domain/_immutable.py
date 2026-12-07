from collections.abc import Mapping
from typing import Any


def _immutable(*args: Any, **kwargs: Any) -> None:
    raise TypeError("canonical domain values are immutable")


class FrozenDict(dict):
    __slots__ = ("_locked",)

    def __init__(self, source: Any = (), /, **kwargs: Any) -> None:
        if getattr(self, "_locked", False):
            _immutable()
        dict.__init__(self, ((key, freeze_json(value)) for key, value in dict(source, **kwargs).items()))
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_locked", False):
            _immutable()
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        _immutable()

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable


class FrozenList(list):
    __slots__ = ("_locked",)

    def __init__(self, values: Any = ()) -> None:
        if getattr(self, "_locked", False):
            _immutable()
        list.__init__(self, (freeze_json(value) for value in values))
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_locked", False):
            _immutable()
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        _immutable()

    __setitem__ = _immutable
    __delitem__ = _immutable
    append = _immutable
    clear = _immutable
    extend = _immutable
    insert = _immutable
    pop = _immutable
    remove = _immutable
    reverse = _immutable
    sort = _immutable
    __iadd__ = _immutable
    __imul__ = _immutable


def freeze_json(value: Any) -> Any:
    if isinstance(value, (FrozenDict, FrozenList)):
        return value
    if isinstance(value, Mapping):
        return FrozenDict(value)
    if isinstance(value, list):
        return FrozenList(value)
    if isinstance(value, tuple):
        return tuple(freeze_json(item) for item in value)
    return value
