"""Public, dependency-free contracts for explicitly registered model formats."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class FormatRef:
    namespace: str
    name: str
    version: str

    def __post_init__(self) -> None:
        for part in (self.namespace, self.name):
            if not isinstance(part, str) or not re.fullmatch("[a-z][a-z0-9_-]{0,63}", part):
                raise ValueError("invalid format namespace or name")
        if not isinstance(self.version, str) or not re.fullmatch(
            r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", self.version
        ):
            raise ValueError("expected major.minor.patch")

    @classmethod
    def parse(cls, value: str) -> FormatRef:
        identity, _, version = value.partition("@")
        namespace, _, name = identity.partition(".")
        return cls(namespace, name, version)

    def __str__(self) -> str:
        return f"{self.namespace}.{self.name}@{self.version}"


@dataclass(frozen=True, slots=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    logical_size: int
    byte_order: Literal["little", "big"] = "little"
    alias: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.dtype or self.byte_order not in ("little", "big"):
            raise ValueError("invalid tensor descriptor")
        if self.alias is not None and (not self.alias or self.alias == self.name):
            raise ValueError("invalid tensor alias")
        if not isinstance(self.shape, tuple) or any(
            type(n) is not int or n < 0 for n in (*self.shape, self.logical_size)
        ):
            raise ValueError("expected nonnegative dimensions and byte size")


class Reader(Protocol):
    def inspect(self) -> Mapping[str, object]: ...
    def iter_tensors(self) -> Iterator[TensorInfo]: ...
    def read_range(self, name: str, offset: int, length: int) -> bytes:
        """Read exactly length logical bytes or raise on invalid range."""
        ...


class Writer(Protocol):
    def begin(self, metadata: Mapping[str, object]) -> None: ...
    def append(self, tensor: TensorInfo, offset: int, data: bytes) -> None: ...
    def finalize(self) -> None: ...
    def abort(self) -> None: ...


@dataclass(frozen=True, slots=True)
class FormatAdapter:
    ref: FormatRef
    magic: bytes
    reader: Callable[[Path], Reader] | None = None
    writer: Callable[[Path], Writer] | None = None
    random_access: bool = False
    codecs: tuple[str, ...] = ()
    runtimes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.magic, bytes) or not self.magic:
            raise ValueError("nonempty binary magic required")
        if self.reader is None and (self.writer is None or self.random_access):
            raise ValueError("missing reader or writer")
        for factory in (self.reader, self.writer):
            if factory is not None and not callable(factory):
                raise TypeError("adapter factory must be callable")
