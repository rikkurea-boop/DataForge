from __future__ import annotations

import codecs
import re
from collections.abc import Iterator
from pathlib import Path

from ._common import normalize_text
from .config import DocumentParseConfig
from .errors import BackendParseFailure, BackendStructureFailure
from .models import DocumentParseResult, DocumentParseSummary, ParsedDocumentBlock


class PlainTextBackend:
    backend_id = "plaintext"
    supported_types = frozenset({"txt", "markdown"})

    @property
    def runtime_fingerprint(self) -> str:
        from hashlib import sha256

        from ._common import canonical_json

        payload = {
            "backend_id": self.backend_id,
            "adapter_contract": "m5-plaintext-v1",
            "encoding_policy": "bom-or-utf8-v1",
            "markdown_policy": "m5-markdown-v1",
        }
        return f"plaintext-runtime:sha256:{sha256(canonical_json(payload).encode()).hexdigest()}"

    def is_available(self, *, document_type: str | None = None) -> bool:
        return document_type is None or document_type in self.supported_types

    def parse(
        self, document_path: Path, *, document_type: str, config: DocumentParseConfig
    ) -> DocumentParseResult:
        del config
        if document_type not in self.supported_types:
            raise BackendParseFailure("unsupported plaintext type")
        try:
            def block_stream() -> Iterator[ParsedDocumentBlock]:
                lines = _iter_decoded_lines(document_path)
                yield from (
                    self._markdown(lines)
                    if document_type == "markdown"
                    else self._txt(lines)
                )

            count = sum(1 for _ in block_stream())
        except (OSError, UnicodeError) as exc:
            raise BackendParseFailure("plaintext decode failed") from exc
        except Exception as exc:
            raise BackendStructureFailure("plaintext structure failed") from exc
        return DocumentParseResult(
            block_stream(), DocumentParseSummary(textual_block_count=count)
        )

    def _txt(self, lines: Iterator[str]) -> Iterator[ParsedDocumentBlock]:
        paragraph: list[str] = []

        def flush() -> ParsedDocumentBlock | None:
            if not paragraph:
                return None
            content = normalize_text("\n".join(paragraph))
            paragraph.clear()
            if not content:
                return None
            return ParsedDocumentBlock(content=content, block_type="paragraph")

        for line in lines:
            if line.strip():
                paragraph.append(line)
            else:
                block = flush()
                if block is not None:
                    yield block
        block = flush()
        if block is not None:
            yield block

    def _markdown(self, lines: Iterator[str]) -> Iterator[ParsedDocumentBlock]:
        stack: list[str] = []
        paragraph: list[str] = []
        code_lines: list[str] = []
        fence: str | None = None
        language = ""

        def flush_paragraph() -> ParsedDocumentBlock | None:
            if paragraph:
                content = normalize_text("\n".join(paragraph))
                paragraph.clear()
                if content:
                    return ParsedDocumentBlock(
                        content=content,
                        block_type="paragraph",
                        section_path=tuple(stack),
                    )
            return None

        for line in lines:
            stripped = line.strip()
            if fence is not None:
                if stripped.startswith(fence):
                    content = normalize_text("\n".join(code_lines))
                    if content:
                        extensions = (
                            {"language_hint": normalize_text(language)}
                            if language
                            else {}
                        )
                        yield ParsedDocumentBlock(
                            content=content,
                            block_type="code",
                            section_path=tuple(stack),
                            extensions=extensions,
                        )
                    code_lines.clear()
                    fence = None
                    language = ""
                else:
                    code_lines.append(line)
                continue
            if stripped.startswith(("```", "~~~")):
                block = flush_paragraph()
                if block is not None:
                    yield block
                fence = stripped[:3]
                language = stripped[3:].strip()
                continue
            heading = _atx_heading(stripped)
            if heading is not None:
                block = flush_paragraph()
                if block is not None:
                    yield block
                level, content = heading
                content = normalize_text(content)
                if content:
                    path = list(stack[: level - 1])
                    path.append(content)
                    stack = path
                    yield ParsedDocumentBlock(
                        content=content,
                        block_type="heading",
                        heading_level=level,
                        section_path=tuple(stack),
                    )
                continue
            list_item = _list_item(stripped)
            if list_item is not None:
                block = flush_paragraph()
                if block is not None:
                    yield block
                content = normalize_text(list_item)
                if content:
                    yield ParsedDocumentBlock(
                        content=content,
                        block_type="list_item",
                        section_path=tuple(stack),
                    )
                continue
            if not stripped:
                block = flush_paragraph()
                if block is not None:
                    yield block
            else:
                paragraph.append(line)
        if fence is not None:
            raise BackendStructureFailure("unterminated code fence")
        block = flush_paragraph()
        if block is not None:
            yield block


def _iter_decoded_lines(document_path: Path) -> Iterator[str]:
    with document_path.open("rb") as stream:
        prefix = stream.read(3)
        if prefix.startswith(b"\xef\xbb\xbf"):
            encoding = "utf-8-sig"
        elif prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
            encoding = "utf-16"
        else:
            encoding = "utf-8"
        stream.seek(0)
        decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
        pending = ""
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            pending += decoder.decode(chunk, final=False)
            start = 0
            for match in re.finditer(r"\r\n|[\r\n]", pending):
                if match.group() == "\r" and match.end() == len(pending):
                    break
                yield pending[start:match.start()]
                start = match.end()
            pending = pending[start:]
        pending += decoder.decode(b"", final=True)
        if pending.endswith("\r"):
            yield pending[:-1]
            pending = ""
        if pending:
            yield pending


def _atx_heading(line: str) -> tuple[int, str] | None:
    if not line.startswith("#"):
        return None
    count = len(line) - len(line.lstrip("#"))
    if 1 <= count <= 6 and len(line) > count and line[count] == " ":
        return count, line[count + 1 :]
    return None


def _list_item(line: str) -> str | None:
    if len(line) >= 2 and line[0] in "-*+" and line[1].isspace():
        return line[2:]
    index = 0
    while index < len(line) and line[index].isdigit():
        index += 1
    if (
        index
        and index + 1 < len(line)
        and line[index] in ".)"
        and line[index + 1].isspace()
    ):
        return line[index + 2 :]
    return None
