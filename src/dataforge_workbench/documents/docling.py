from __future__ import annotations

import hashlib
import importlib.util
import os
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from ._common import _pdf_image_evidence, canonical_json, normalize_text, safe_extensions, table_content
from .config import DocumentParseConfig
from .errors import (
    BackendOCRRequired,
    BackendOutputFailure,
    BackendParseFailure,
    BackendStructureFailure,
    BackendUnavailable,
)
from .models import DocumentParseResult, DocumentParseSummary, ParsedDocumentBlock


@dataclass
class _BlockScan:
    max_page: int | None = None
    slides: list[int] | None = None
    image_evidence: bool = False
    textual_block_count: int = 0

    def __post_init__(self) -> None:
        if self.slides is None:
            self.slides = []


def fingerprint_artifact_tree(root: Path | str | None) -> str | None:
    if root is None:
        return None
    path = Path(root)
    if not path.is_dir() or path.is_symlink():
        return None
    manifest: list[dict[str, Any]] = []
    try:
        entries = []
        for item in path.rglob("*"):
            relative = unicodedata.normalize("NFC", item.relative_to(path).as_posix())
            entries.append((relative, item))
        entries.sort(key=lambda item: item[0])
        for relative, entry in entries:
            if entry.is_symlink():
                return None
            if entry.is_file():
                digest = hashlib.sha256()
                with entry.open("rb") as stream:
                    while True:
                        chunk = stream.read(1024 * 1024)
                        if not chunk:
                            break
                        digest.update(chunk)
                manifest.append(
                    {
                        "relative_path": relative,
                        "size_bytes": entry.stat().st_size,
                        "sha256": digest.hexdigest(),
                    }
                )
        if not manifest:
            return None
    except OSError:
        return None
    digest = hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()
    return f"docling-assets:sha256:{digest}"


class DoclingBackend:
    backend_id = "docling"
    supported_types = frozenset({"pdf", "docx", "pptx"})

    def __init__(self, artifacts_path: Path | str | None = None):
        configured = artifacts_path or os.environ.get("DOCLING_ARTIFACTS_PATH")
        self.artifacts_path = Path(configured) if configured else None

    @property
    def artifacts_fingerprint(self) -> str | None:
        return fingerprint_artifact_tree(self.artifacts_path)

    @property
    def runtime_fingerprint(self) -> str | None:
        if (
            importlib.util.find_spec("docling") is None
            or self.artifacts_fingerprint is None
        ):
            return None
        try:
            values = {
                "backend_id": self.backend_id,
                "docling_version": importlib_metadata.version("docling"),
                "docling_core_version": _package_version("docling-core"),
                "adapter_contract": "m5-docling-v1",
            }
        except importlib_metadata.PackageNotFoundError:
            return None
        return f"docling-runtime:sha256:{hashlib.sha256(canonical_json(values).encode()).hexdigest()}"

    def is_available(self, *, document_type: str | None = None) -> bool:
        if document_type is not None and document_type not in self.supported_types:
            return False
        return (
            importlib.util.find_spec("docling") is not None
            and self.artifacts_fingerprint is not None
        )

    def parse(
        self, document_path: Path, *, document_type: str, config: DocumentParseConfig
    ) -> DocumentParseResult:
        if document_type not in self.supported_types:
            raise BackendUnavailable("unsupported Docling type")
        if config.ocr is not False or not self.is_available(
            document_type=document_type
        ):
            raise BackendUnavailable("Docling local runtime is unavailable")
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import (
                DocumentConverter,
                PdfFormatOption,
                PowerpointFormatOption,
                WordFormatOption,
            )
        except ImportError as exc:
            raise BackendUnavailable("Docling runtime is unavailable") from exc

        try:
            common = PdfPipelineOptions(
                artifacts_path=self.artifacts_path,
                enable_remote_services=False,
                do_ocr=False,
                do_table_structure=True,
                generate_page_images=False,
                generate_picture_images=False,
            )
            format_options: dict[Any, Any] = {
                InputFormat.DOCX: WordFormatOption(pipeline_options=common),
                InputFormat.PPTX: PowerpointFormatOption(pipeline_options=common),
            }
            format_options[InputFormat.PDF] = PdfFormatOption(pipeline_options=common)
            converter = DocumentConverter(
                allowed_formats=[InputFormat[document_type.upper()]],
                format_options=format_options,
            )
            result = converter.convert(str(document_path))
            document = getattr(result, "document", None)
            if document is None:
                raise BackendOutputFailure("Docling returned no document")
            blocks, summary = self._blocks(
                document,
                document_type,
                pdf_image_evidence=_pdf_image_evidence(document_path),
            )
            if summary.ocr_required:
                raise BackendOCRRequired("Docling requires OCR")
            return DocumentParseResult(blocks, summary)
        except (
            BackendUnavailable,
            BackendOutputFailure,
            BackendStructureFailure,
            BackendOCRRequired,
        ):
            raise
        except Exception as exc:
            raise BackendParseFailure("Docling parse failed") from exc

    def _blocks(
        self,
        document: object,
        document_type: str,
        *,
        pdf_image_evidence: bool = False,
    ) -> tuple[Iterator[ParsedDocumentBlock], DocumentParseSummary]:
        scan = _BlockScan(image_evidence=pdf_image_evidence)
        try:
            for _ in self._mapped_blocks(document, document_type, scan):
                pass
        except (BackendOutputFailure, BackendStructureFailure):
            raise
        except Exception as exc:
            raise BackendOutputFailure("Docling output mapping failed") from exc
        pages = getattr(document, "pages", {})
        summary = DocumentParseSummary(
            page_count=scan.max_page,
            slide_count=max(scan.slides) if scan.slides else None,
            textual_block_count=scan.textual_block_count,
            ocr_required=bool(getattr(document, "ocr_required", False))
            or (
                document_type == "pdf"
                and scan.image_evidence
                and not scan.textual_block_count
                and (pdf_image_evidence or bool(pages) or scan.max_page is not None)
            ),
        )
        return self._mapped_blocks(
            document,
            document_type,
            _BlockScan(image_evidence=pdf_image_evidence),
        ), summary

    def _mapped_blocks(
        self,
        document: object,
        document_type: str,
        scan: _BlockScan,
    ) -> Iterator[ParsedDocumentBlock]:
        stack: list[str] = []
        try:
            items = document.iterate_items()  # type: ignore[attr-defined]
        except AttributeError as exc:
            raise BackendOutputFailure(
                "Docling document traversal unavailable"
            ) from exc
        try:
            for item, _level in items:
                content = getattr(item, "text", None)
                label = _label(item)
                page_number, page_end = _page_span(item)
                if page_number is not None:
                    scan.max_page = max(
                        scan.max_page or page_number, page_end or page_number
                    )
                if document_type == "pdf" and label in {"picture", "figure", "image"}:
                    scan.image_evidence = True
                if label in {
                    "picture",
                    "figure",
                    "image",
                    "formula",
                } and not isinstance(content, str):
                    continue
                if not isinstance(content, str):
                    content = _export_item_text(item)
                content = normalize_text(content or "")
                if not content and label != "table":
                    continue
                block_type = _map_label(label)
                slide_number = page_number if document_type == "pptx" else None
                if document_type == "docx" or document_type == "pptx":
                    page_number = page_end = None
                if slide_number is not None:
                    scan.slides.append(slide_number)
                level = _heading_level(item)
                if block_type == "heading" and level is not None:
                    del stack[level - 1 :]
                    stack.append(content)
                section_path = tuple(stack)
                if block_type == "table":
                    content = _table_from_item(item, content)
                scan.textual_block_count += 1
                yield ParsedDocumentBlock(
                    content=content,
                    block_type=block_type,
                    page_number=page_number,
                    page_end=page_end,
                    slide_number=slide_number,
                    section_path=section_path,
                    heading_level=level,
                    extensions=safe_extensions(_item_extensions(item)),
                )
        except (BackendOutputFailure, BackendStructureFailure):
            raise
        except Exception as exc:
            raise BackendOutputFailure("Docling output mapping failed") from exc
        if document_type == "pptx" and scan.textual_block_count and not scan.slides:
            raise BackendUnavailable("Docling PPTX slide provenance is unavailable")


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _label(item: object) -> str:
    value = getattr(item, "label", "text")
    return str(getattr(value, "value", value)).casefold().replace(" ", "_")


def _map_label(label: str) -> str:
    if label in {"title", "section_header", "heading"}:
        return "heading"
    if label in {"list_item", "listitem"}:
        return "list_item"
    if label in {"table"}:
        return "table"
    if label in {"caption", "figure_caption"}:
        return "caption"
    if label in {"code", "code_block"}:
        return "code"
    if label in {"paragraph", "text", "formula"}:
        return "paragraph" if label == "paragraph" else "text"
    return "text"


def _export_item_text(item: object) -> str:
    for name in ("export_to_text", "export_to_markdown"):
        method = getattr(item, name, None)
        if callable(method):
            value = method()
            if isinstance(value, str):
                return value
    return ""


def _heading_level(item: object) -> int | None:
    for name in ("heading_level", "level"):
        value = getattr(item, name, None)
        if isinstance(value, int) and value >= 1:
            return value
    return None


def _page_span(item: object) -> tuple[int | None, int | None]:
    provenance = getattr(item, "prov", None) or getattr(item, "provenance", None)
    if provenance is None:
        return None, None
    values = provenance if isinstance(provenance, (list, tuple)) else (provenance,)
    pages: list[int] = []
    for value in values:
        page = getattr(value, "page_no", None)
        if isinstance(page, int) and page >= 1:
            pages.append(page)
    if not pages:
        return None, None
    if pages != sorted(pages):
        raise BackendStructureFailure("Docling page evidence is not monotonic")
    return min(pages), max(pages)


def _table_from_item(item: object, fallback: str) -> str:
    for name in ("export_to_dataframe", "to_dataframe"):
        method = getattr(item, name, None)
        if callable(method):
            try:
                frame = method()
                values = frame.fillna("").astype(str).values.tolist()
                return table_content(values)
            except (AttributeError, OSError, TypeError, ValueError):
                continue
    return table_content([[fallback]])


def _item_extensions(item: object) -> dict[str, Any]:
    value = getattr(item, "self_ref", None)
    return {"backend_ref": str(value)} if value is not None else {}
