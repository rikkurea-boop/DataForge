from __future__ import annotations

import ipaddress
from urllib.parse import unquote, urlsplit, urlunsplit

from .models import PluginError

_MAX_URL_CHARS = 4096
_DIRECT_SUFFIXES = {".txt", ".md", ".markdown", ".html", ".htm"}
_FEED_SUFFIXES = {".xml", ".rss", ".atom"}
_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth",
        "authorization",
        "credential",
        "jwt",
        "key",
        "password",
        "se",
        "secret",
        "session",
        "sig",
        "signature",
        "sv",
        "token",
    }
)
_SENSITIVE_QUERY_PREFIXES = ("x-amz-", "x-goog-")


def is_sensitive_query_param(name: str) -> bool:
    """Return True if a query parameter name commonly carries credentials or signatures."""
    normalized = unquote(name).casefold()
    return normalized in _SENSITIVE_QUERY_KEYS or normalized.startswith(_SENSITIVE_QUERY_PREFIXES)


def has_sensitive_query_params(query: str) -> bool:
    """Return True if a URL query string contains any sensitive parameter."""
    return any(
        is_sensitive_query_param(pair.partition("=")[0])
        for pair in query.split("&")
        if pair
    )


def sanitize_provenance_url(value: str) -> str:
    """Strip userinfo, query strings, and fragments before persisting a URL."""
    if not isinstance(value, str):
        return ""
    stripped = value.strip()
    if not stripped:
        return ""
    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return ""
    if not parsed.scheme or not parsed.netloc:
        return ""
    if parsed.username is not None or parsed.password is not None:
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        authority = f"{host}:{port}" if port is not None else host
    else:
        authority = parsed.netloc
    return urlunsplit((parsed.scheme.lower(), authority, parsed.path or "/", "", ""))


def canonicalize_url(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_URL_CHARS:
        raise PluginError("url_unsupported")
    value = value.strip()
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        raise PluginError("url_unsupported") from None
    if (
        scheme not in {"http", "https"}
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or any(ord(char) < 32 for char in value)
        or "\\" in parsed.netloc
    ):
        raise PluginError("url_unsupported")
    if has_sensitive_query_params(parsed.query):
        raise PluginError("url_unsupported")
    try:
        normalized_host = host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        raise PluginError("url_unsupported") from None
    if not normalized_host or normalized_host.endswith("."):
        raise PluginError("url_unsupported")
    try:
        address = ipaddress.ip_address(normalized_host.strip("[]"))
    except ValueError:
        address = None
    if address is not None and (not address.is_global or getattr(address, "is_site_local", False)):
        raise PluginError("url_unsupported")
    if port is not None and not 1 <= port <= 65535:
        raise PluginError("url_unsupported")
    if port == (443 if scheme == "https" else 80):
        port = None
    if ":" in normalized_host:
        authority_host = f"[{normalized_host}]"
    else:
        authority_host = normalized_host
    authority = authority_host if port is None else f"{authority_host}:{port}"
    path = parsed.path or "/"
    return urlunsplit((scheme, authority, path, parsed.query, ""))


def classify_url(value: str) -> tuple[str, str]:
    canonical = canonicalize_url(value)
    parsed = urlsplit(canonical)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = unquote(parsed.path).lower()
    if host == "youtube.com" or host.endswith(".youtube.com") or host == "youtu.be":
        return "MEDIA_PLATFORM", canonical
    if host in {"github.com", "gitlab.com", "bitbucket.org"}:
        return "REPOSITORY / DOCUMENTATION", canonical
    suffix = next((item for item in _FEED_SUFFIXES if path.endswith(item)), "")
    if suffix or path.rstrip("/").endswith(("/feed", "/rss", "/atom")):
        return "FEED / COLLECTION", canonical
    if path.endswith(tuple(_DIRECT_SUFFIXES)):
        return "DIRECT_FILE", canonical
    return "WEB_PAGE", canonical
