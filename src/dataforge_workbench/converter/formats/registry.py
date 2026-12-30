"""Process-local registration. Detection only compares bytes, never runs adapters."""

from .api import FormatAdapter, FormatRef


class FormatRegistry:
    def __init__(self) -> None:
        self._entries: dict[FormatRef, FormatAdapter] = {}

    def register(self, adapter: FormatAdapter) -> None:
        if adapter.ref in self._entries:
            raise ValueError(f"FORMAT_DUPLICATE: {adapter.ref}")
        self._entries[adapter.ref] = adapter

    def resolve(self, ref: FormatRef | str) -> FormatAdapter:
        key = FormatRef.parse(ref) if isinstance(ref, str) else ref
        if key in self._entries:
            return self._entries[key]
        known = any(
            (r.namespace, r.name) == (key.namespace, key.name) for r in self._entries
        )
        code = "VERSION_UNSUPPORTED" if known else "FORMAT_UNKNOWN"
        raise LookupError(f"{code}: {key}")

    def detect(self, prefix: bytes) -> FormatAdapter:
        """Pass at least max_magic_bytes bytes, or all bytes for a shorter file."""
        matches = [
            item for item in self._entries.values()
            if item.reader is not None and prefix.startswith(item.magic)
        ]
        if not matches:
            raise LookupError("FORMAT_UNKNOWN")
        if len(matches) > 1:
            raise LookupError("FORMAT_AMBIGUOUS")
        return matches[0]

    @property
    def max_magic_bytes(self) -> int:
        return max((len(a.magic) for a in self._entries.values()), default=0)
