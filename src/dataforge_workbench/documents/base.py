from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .config import DocumentParseConfig
from .models import DocumentParseResult


class DocumentParserBackend(Protocol):
    @property
    def backend_id(self) -> str: ...

    @property
    def runtime_fingerprint(self) -> str | None: ...

    @property
    def supported_types(self) -> frozenset[str]: ...

    def is_available(self, *, document_type: str | None = None) -> bool: ...

    def parse(
        self,
        document_path: Path,
        *,
        document_type: str,
        config: DocumentParseConfig,
    ) -> DocumentParseResult: ...
