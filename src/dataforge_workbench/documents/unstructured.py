from __future__ import annotations

import hashlib
import importlib.util
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from ._common import _pdf_image_evidence, canonical_json, normalize_text, table_content
from .config import DocumentParseConfig
from .errors import (
    BackendOCRRequired,
    BackendOutputFailure,
    BackendParseFailure,
    BackendUnavailable,
)
from .models import DocumentParseResult, DocumentParseSummary, ParsedDocumentBlock


class UnstructuredBackend:
    backend_id = "unstructured"
    supported_types = frozenset({"pdf", "docx", "pptx"})

    @property
    def runtime_fingerprint(self) -> str | None:
        if importlib.util.find_spec("unstructured") is None:
            return None
        try:
            version = importlib_metadata.version("unstructured")
        except importlib_metadata.PackageNotFoundError:
            return None
        payload = {
            "backend_id": self.backend_id,
            "unstructured_version": version,
            "adapter_contract": "m5-unstructured-v1",
        }
        return f"unstructured-runtime:sha256:{hashlib.sha256(canonical_json(payload).encode()).hexdigest()}"

    def is_available(self, *, document_type: str | None = None) -> bool:
        return (
            document_type is None or document_type in self.supported_types
        ) and importlib.util.find_spec("unstructured") is not None

    def parse(
        self, document_path: Path, *, document_type: str, config: DocumentParseConfig
    ) -> DocumentParseResult:
        if document_type not in self.supported_types or config.ocr is not False:
            raise BackendUnavailable("Unstructured runtime is unavailable")
        if not self.is_available(document_type=document_type):
            raise BackendUnavailable("Unstructured package is unavailable")
        try:
            from unstructured.partition.auto import partition
        except ImportError as exc:
            raise BackendUnavailable("Unstructured package is unavailable") from exc
        kwargs: dict[str, Any] = {"filename": str(document_path)}
        if document_type == "pdf":
            kwargs.update(
                strategy="fast",
                skip_infer_table_types=["pdf", "jpg", "png", "heic"],
                pdf_infer_table_structure=False,
                extract_images_in_pdf=False,
                extract_image_block_types=[],
                hi_res_model_name=None,
            )
        try:
            elements = partition(**kwargs)
            def block_stream():
                for element in elements:
                    block = self._block(element, document_type)
                    if block.content or block.block_type == "table":
                        yield block

            count = sum(1 for _ in block_stream())
            if (
                not count
                and document_type == "pdf"
                and (_explicit_ocr_required(elements) or _pdf_image_evidence(document_path))
            ):
                raise BackendOCRRequired("Unstructured reports OCR is required")
            return DocumentParseResult(
                block_stream(), DocumentParseSummary(textual_block_count=count)
            )
        except (BackendUnavailable, BackendOutputFailure, BackendOCRRequired):
            raise
        except Exception as exc:
            raise BackendParseFailure("Unstructured partition failed") from exc

    def _block(self, element: object, document_type: str) -> ParsedDocumentBlock:
        text = getattr(element, "text", None)
        if not isinstance(text, str):
            raise BackendOutputFailure("Unstructured element text is invalid")
        category = str(getattr(element, "category", type(element).__name__)).casefold()
        mapping = {
            "title": "heading",
            "header": "heading",
            "narrativetext": "paragraph",
            "listitem": "list_item",
            "table": "table",
            "figurecaption": "caption",
            "codesnippet": "code",
            "code": "code",
        }
        block_type = mapping.get(category, "text")
        metadata = getattr(element, "metadata", None)
        page = _int_metadata(metadata, "page_number")
        if document_type == "docx":
            page = None
        slide = page if document_type == "pptx" else None
        level = _int_metadata(metadata, "category_depth")
        section = _metadata_section(metadata)
        content = normalize_text(text)
        if block_type == "table":
            content = table_content([[content]])
        return ParsedDocumentBlock(
            content=content,
            block_type=block_type,
            page_number=page if document_type == "pdf" else None,
            page_end=page if document_type == "pdf" else None,
            slide_number=slide,
            section_path=section,
            heading_level=level + 1 if level is not None else None,
        )


def _int_metadata(metadata: object, name: str) -> int | None:
    value = getattr(metadata, name, None) if metadata is not None else None
    return value if isinstance(value, int) and value >= 0 else None


def _metadata_section(metadata: object) -> tuple[str, ...]:
    value = getattr(metadata, "section", None) if metadata is not None else None
    if isinstance(value, str) and value.strip():
        return (normalize_text(value),)
    return ()


def _explicit_ocr_required(elements: object) -> bool:
    for element in elements if isinstance(elements, (list, tuple)) else ():
        category = str(getattr(element, "category", "")).casefold()
        if (
            "image" in category
            or "ocr" in category
            or bool(getattr(element, "ocr_required", False))
        ):
            return True
    return False
