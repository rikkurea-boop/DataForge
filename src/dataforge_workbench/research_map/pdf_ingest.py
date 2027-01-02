"""Bounded digital PDF fallback. Text extraction cannot certify equations."""

import re
import zlib
from hashlib import sha256
from pathlib import Path

from .evidence import MathAnchor

_HINT = "Install DataForge Documents pack (docling) or let connected MCP Agent inspect the PDF."
_ESCAPES = {ord(k): ord(v) for k, v in zip("nrtbf", "\n\r\t\b\f", strict=True)}
_TOKEN = re.compile(
    rb"%[^\r\n]*|\(|<[a-fA-F0-9\s]*>|\[|\]|\b(?:BT|ET|Tj|TJ)\b|[^\s()[\]<>%]+|[<>]"
)
_NON_TEXT_STREAM_HEADER = re.compile(
    rb"/Subtype\s*/(?:Image|Type1C|CIDFontType0C|OpenType|XML)\b"
    rb"|/Type\s*/(?:XRef|ObjStm|Metadata|EmbeddedFile|FontDescriptor)\b"
    rb"|/Length[123]\b"
)
_BT_OP = re.compile(rb"\bBT\b")
_BINARY_FONT_PREFIXES = (b"%!PS-AdobeFont", b"OTTO", b"\x00\x01\x00\x00")
_CTRL_RUN = re.compile(r"[^\S\r\n]*[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]+[^\S\r\n]*")
_INLINE_SPACES = re.compile(r"[^\S\r\n]{2,}")


def _literal(data, pos):
    out = bytearray()
    depth = 1
    while pos < len(data):
        ch = data[pos]
        pos += 1
        if ch == 92 and pos < len(data):
            ch = data[pos]
            pos += 1
            if ch in (10, 13):
                if ch == 13 and data[pos : pos + 1] == b"\n":
                    pos += 1
                continue
            if 48 <= ch <= 55:
                start = pos - 1
                while pos < min(len(data), start + 3) and 48 <= data[pos] <= 55:
                    pos += 1
                ch = int(data[start:pos], 8) % 256
            else:
                ch = _ESCAPES.get(ch, ch)
        elif ch == 40:
            depth += 1
        elif ch == 41:
            depth -= 1
            if not depth:
                return bytes(out), pos
        out.append(ch)
    raise ValueError("Incomplete PDF string")


def _decode(raw):
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be")
    try:
        return raw.decode()
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _text(data):
    pos = 0
    block = None
    array = None
    operand = None
    while match := _TOKEN.search(data, pos):
        token = match[0]
        pos = match.end()
        if token.startswith(b"%"):
            continue
        if token == b"(" or (token.startswith(b"<") and len(token) > 1):
            if token == b"(":
                raw, pos = _literal(data, pos)
            else:
                digits = b"".join(token[1:-1].split())
                raw = bytes.fromhex((digits + b"0" * (len(digits) % 2)).decode())
            if block is not None:
                if array is not None:
                    array.append(_decode(raw))
                else:
                    operand = _decode(raw)
            continue
        if token == b"BT":
            block = []
            array = None
        elif block is not None:
            if token == b"ET":
                yield from block
                block = None
            elif token == b"[":
                array = []
            elif token == b"]" and array is not None:
                operand = "".join(array)
                array = None
                continue
            elif token in (b"Tj", b"TJ") and operand:
                block.append(operand)
            elif array is not None:
                try:
                    if (
                        float(token) <= -120.0
                        and array
                        and not array[-1].endswith((" ", "\t", "\n"))
                    ):
                        array.append(" ")
                except ValueError:
                    pass
                continue
        operand = None


def _streams(raw, remaining):
    start = 0
    for match in re.finditer(rb"\bstream[ \t]*(?:\r\n?|\n)", raw):
        if match.start() < start:
            continue
        end = raw.find(b"endstream", match.end())
        if end < 0:
            return
        header = raw[max(start, match.start() - 65536) : match.start()].rsplit(
            b"endobj", 1
        )[-1]
        start = end + 9
        if _NON_TEXT_STREAM_HEADER.search(header):
            continue
        chunk = raw[match.end() : end]
        if remaining <= 0:
            raise ValueError("PDF stream budget exceeded")
        if b"/FlateDecode" in header:
            inflater = zlib.decompressobj()
            chunk = inflater.decompress(chunk, remaining)
            if not inflater.eof:
                raise ValueError("Truncated or oversized PDF stream")
        elif b"/Filter" in header:
            continue
        remaining -= len(chunk)
        if remaining < 0:
            raise ValueError("PDF stream budget exceeded")
        if chunk.startswith(_BINARY_FONT_PREFIXES) or not _BT_OP.search(chunk):
            continue
        yield from _text(chunk)


def _readable(text):
    return (
        "\ufffd" not in text
        and any(c.isalnum() for c in text)
        and all(c.isprintable() or c.isspace() for c in text)
    )


def _clean_stdlib_text(text: str) -> str:
    if not text or "\ufffd" in text or not any(c.isalnum() for c in text):
        return ""
    non_printable = sum(1 for c in text if not (c.isprintable() or c.isspace()))
    if non_printable == 0:
        return text
    if non_printable / len(text) > 0.05:
        return ""
    cleaned = _CTRL_RUN.sub(" ", text)
    cleaned = "\n".join(_INLINE_SPACES.sub(" ", line).strip() for line in cleaned.splitlines()).strip()
    return cleaned if _readable(cleaned) else ""


def _document_pack(path):
    from ..documents.config import DocumentParseConfig
    from ..documents.docling import DoclingBackend
    from ..documents.unstructured import UnstructuredBackend

    for name, backend in (
        ("docling", DoclingBackend),
        ("unstructured", UnstructuredBackend),
    ):
        try:
            parser = backend()
            if not parser.is_available(document_type="pdf"):
                continue
            result = parser.parse(
                path, document_type="pdf", config=DocumentParseConfig(ocr=False)
            )
            blocks = list(result.blocks)
            text = "\n".join(b.content for b in blocks).strip()
            if _readable(text):
                return (
                    name,
                    text,
                    [b.content for b in blocks if b.block_type == "table"],
                    [
                        {
                            "page": b.page_number,
                            "page_end": b.page_end,
                            "block_type": b.block_type,
                        }
                        for b in blocks
                    ],
                )
        except (ImportError, OSError, RuntimeError, ValueError, TypeError):
            continue
    return None


def extract_pdf_offline(
    path: Path,
    *,
    max_bytes: int = 100 * 1024 * 1024,
    max_decompressed_bytes: int = 32 * 1024 * 1024,
) -> dict:
    path = Path(path)
    if (
        path.is_symlink()
        or ".secrets" in path.resolve().as_posix().lower().split("/")
        or not path.is_file()
        or path.stat().st_size > max_bytes
    ):
        raise ValueError("Expected regular PDF within size limit")
    with path.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("PDF too large")
    digest = sha256(raw).hexdigest()
    status = "needs_document_pack_or_agent"
    hint = _HINT
    unreadable_reason = None
    name, text, tables, pages = "stdlib_pdf", "", [], []
    if re.search(rb"/Encrypt\b", raw):
        status = "encrypted_pdf"
        unreadable_reason = "encrypted_pdf"
        hint = "Provide an unencrypted PDF."
    elif not raw.startswith(b"%PDF-"):
        unreadable_reason = "invalid_or_corrupt_pdf"
    else:
        parsed = _document_pack(path)
        if parsed:
            name, text, tables, pages = parsed
        else:
            try:
                candidate = "\n".join(_streams(raw, max_decompressed_bytes)).strip()
                cleaned = _clean_stdlib_text(candidate)
                if cleaned and _readable(cleaned):
                    text = cleaned
            except (ValueError, zlib.error):
                unreadable_reason = "corrupt_pdf_stream"
        if not text and unreadable_reason is None:
            unreadable_reason = (
                "scanned_or_image_only_pdf"
                if re.search(rb"/Subtype\s*/Image\b", raw)
                else "empty_or_unreadable_pdf"
            )
    fidelity = "text_only" if text else "source_missing"
    anchors = []
    if text:
        status, hint, unreadable_reason = "extracted", "", None
        # One conservative review marker for the document and one per table.
        anchors = [
            MathAnchor(
                f"pdf-{i}",
                "table" if i else "equation",
                normalized_text=value,
                math_fidelity=fidelity,
                unparsed_manual=True,
                reason="pdf_extraction_may_lose_math_or_charts",
            )
            for i, value in enumerate([text, *tables])
        ]
    return {
        "raw_source_sha256": digest,
        "extracted_text": text,
        "extracted_text_sha256": sha256(text.encode()).hexdigest(),
        "extraction_status": status,
        "unreadable_reason": unreadable_reason,
        "extractor": name,
        "math_fidelity": fidelity,
        "math_anchors": anchors,
        "hint": hint,
        "tables": tables,
        "page_spans": pages,
    }
