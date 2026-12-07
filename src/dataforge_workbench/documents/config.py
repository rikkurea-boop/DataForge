from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BackendPolicy = Literal["docling", "unstructured", "docling_then_unstructured"]


@dataclass(frozen=True)
class DocumentParseConfig:
    backend_policy: BackendPolicy = "docling_then_unstructured"
    ocr: Literal[False] = False

    def __post_init__(self) -> None:
        if self.backend_policy not in {
            "docling",
            "unstructured",
            "docling_then_unstructured",
        }:
            raise ValueError("unsupported document backend policy")
        if self.ocr is not False:
            raise ValueError("M5 OCR is disabled")


@dataclass(frozen=True)
class DocumentSegmentConfig:
    soft_text_chars: int = 2000
    hard_text_chars: int = 4000

    def __post_init__(self) -> None:
        if not 0 < self.soft_text_chars <= self.hard_text_chars:
            raise ValueError("segment budgets must satisfy 0 < soft <= hard")
