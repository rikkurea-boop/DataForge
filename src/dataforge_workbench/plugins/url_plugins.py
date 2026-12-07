from __future__ import annotations

import hashlib
import html.parser
import os
import stat
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

from .models import PluginError
from .registry import application_support_dir
from .url import classify_url
from .url_transport import PublicHttpClient

_MAX_SOURCE_BYTES = 32 * 1024 * 1024
_MAX_EXTRACTED_BYTES = 32 * 1024 * 1024
_STAGING_ROOT = application_support_dir() / "plugins" / "staging"
_ALLOWED_CONTENT_TYPES = {
    "text/plain", "text/markdown", "text/x-markdown", "text/html",
    "application/octet-stream",
}


class _ReadableHtml(html.parser.HTMLParser):
    _DROP = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "button"})
    _BLOCK = frozenset({"address", "article", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption", "figure", "h1", "h2", "h3", "h4", "h5", "h6", "li", "main", "ol", "p", "pre", "section", "table", "td", "th", "tr", "ul"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._drop_depth = 0
        self._active: str | None = None
        self._pieces: list[str] = []
        self.title = ""
        self.headings: list[str] = []
        self.blocks: list[str] = []

    def handle_starttag(self, tag: str, _attrs) -> None:
        if self._drop_depth:
            if tag in self._DROP:
                self._drop_depth += 1
            return
        if tag in self._DROP:
            self._flush()
            self._drop_depth = 1
            return
        if tag in self._BLOCK or tag == "title":
            self._flush()
            self._active = tag

    def handle_endtag(self, tag: str) -> None:
        if self._drop_depth:
            if tag in self._DROP:
                self._drop_depth -= 1
            return
        if tag in self._BLOCK or tag == "title":
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._drop_depth:
            return
        if self._active is None:
            self._active = "p"
        self._pieces.append(data)

    def close(self) -> None:
        super().close()
        self._flush()

    def _flush(self) -> None:
        text = " ".join("".join(self._pieces).split())
        tag = self._active
        self._pieces.clear()
        self._active = None
        if not text or tag is None:
            return
        if tag == "title":
            if not self.title:
                self.title = text
            return
        if tag.startswith("h") and len(tag) == 2 and tag[1].isdigit():
            self.headings.append(text)
            self.blocks.append(f"{'#' * int(tag[1])} {text}")
        elif tag == "li":
            self.blocks.append(f"- {text}")
        else:
            self.blocks.append(text)


def direct_url_operation(operation: str, payload: dict[str, object]) -> dict[str, object]:
    return _operation("dataforge-plugin-direct-url", operation, payload)


def web_content_operation(operation: str, payload: dict[str, object]) -> dict[str, object]:
    return _operation("dataforge-plugin-web-content", operation, payload)


def _operation(plugin_id: str, operation: str, payload: dict[str, object]) -> dict[str, object]:
    url = payload.get("url")
    if not isinstance(url, str):
        raise PluginError("protocol_invalid")
    url_class, canonical = classify_url(url)
    expected_class = "DIRECT_FILE" if plugin_id.endswith("direct-url") else "WEB_PAGE"
    if url_class != expected_class:
        raise PluginError("url_unsupported")
    client = PublicHttpClient()
    if operation == "inspect_source":
        metadata = client.inspect(canonical)
        suffix = Path(urlsplit(canonical).path).suffix.lower()
        _validate_representation(url_class, suffix, str(metadata["content_type"]))
        try:
            response_size = int(metadata["content_length"] or 0)
        except (TypeError, ValueError):
            raise PluginError("operation_failed") from None
        if response_size < 0 or response_size > _MAX_SOURCE_BYTES:
            raise PluginError("operation_failed")
        return {
            **metadata,
            "url_class": url_class,
            "logical_suffix": ".txt" if suffix == ".txt" else ".md",
            "selected_plugin": plugin_id,
        }
    if operation == "acquire":
        staging_path = _private_path(payload.get("staging_path"))
        result = client.acquire(canonical, staging_path, max_bytes=_MAX_SOURCE_BYTES)
        suffix = Path(urlsplit(canonical).path).suffix.lower()
        _validate_representation(url_class, suffix, str(result["content_type"]))
        return {
            **result,
            "url_class": url_class,
            "logical_suffix": ".txt" if suffix == ".txt" else ".md",
        }
    if operation == "extract":
        source_path = _private_path(payload.get("source_path"))
        output_path = _private_path(payload.get("output_path"))
        content_type = payload.get("content_type")
        if not isinstance(content_type, str):
            raise PluginError("protocol_invalid")
        suffix = Path(urlsplit(canonical).path).suffix.lower()
        _validate_representation(url_class, suffix, content_type)
        return _extract(source_path, output_path, url_class, suffix, content_type)
    raise PluginError("protocol_invalid")


def _private_path(value: object) -> Path:
    if not isinstance(value, str) or not value or len(value) > 4096 or "\x00" in value:
        raise PluginError("protocol_invalid")
    path = Path(value)
    if not path.is_absolute() or path.is_symlink() or _STAGING_ROOT.is_symlink():
        raise PluginError("permission_denied")
    try:
        root = _STAGING_ROOT.resolve()
        resolved = path.resolve()
    except OSError:
        raise PluginError("permission_denied") from None
    if root not in resolved.parents:
        raise PluginError("permission_denied")
    return path


def _validate_representation(url_class: str, suffix: str, content_type: str) -> None:
    if content_type not in _ALLOWED_CONTENT_TYPES:
        raise PluginError("url_unsupported")
    if url_class == "WEB_PAGE" and content_type != "text/html":
        raise PluginError("url_unsupported")
    if url_class == "DIRECT_FILE" and suffix not in {".txt", ".md", ".markdown", ".html", ".htm"}:
        raise PluginError("url_unsupported")
    if suffix in {".html", ".htm"} and content_type != "text/html":
        raise PluginError("url_unsupported")
    if suffix in {".txt", ".md", ".markdown"} and content_type == "text/html":
        raise PluginError("url_unsupported")


def _extract(
    source: Path, output: Path, url_class: str, suffix: str, content_type: str
) -> dict[str, object]:
    try:
        info = source.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_SOURCE_BYTES:
            raise PluginError("operation_failed")
        with source.open("rb") as stream:
            raw = stream.read(_MAX_SOURCE_BYTES + 1)
        if len(raw) != info.st_size or len(raw) > _MAX_SOURCE_BYTES:
            raise PluginError("operation_failed")
        text = raw.decode("utf-8-sig", errors="strict")
    except PluginError:
        raise
    except (OSError, UnicodeDecodeError):
        raise PluginError("operation_failed") from None

    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    title = ""
    headings: list[str] = []
    if content_type == "text/html" or suffix in {".html", ".htm"}:
        parser = _ReadableHtml()
        try:
            parser.feed(text)
            parser.close()
        except (ValueError, AssertionError):
            raise PluginError("operation_failed") from None
        title = parser.title
        headings = parser.headings
        blocks = parser.blocks
        body = "\n\n".join(blocks)
        if title and not body.startswith("# " + title):
            body = "# " + title + ("\n\n" + body if body else "")
    else:
        body = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    if not body:
        raise PluginError("operation_failed")
    encoded = (body + "\n").encode("utf-8")
    if len(encoded) > _MAX_EXTRACTED_BYTES:
        raise PluginError("operation_failed")
    created = False
    try:
        with output.open("xb") as stream:
            created = True
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError:
        if created:
            output.unlink(missing_ok=True)
        raise PluginError("operation_failed") from None
    return {
        "title": title,
        "headings": headings,
        "block_count": len(parser.blocks) if content_type == "text/html" else len([line for line in body.splitlines() if line.strip()]),
        "content_sha256": f"sha256:{hashlib.sha256(encoded).hexdigest()}",
        "size_bytes": len(encoded),
        "logical_suffix": ".md" if url_class == "WEB_PAGE" or content_type == "text/html" else suffix,
    }
