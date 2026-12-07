from __future__ import annotations

import hashlib
import http.client
import ipaddress
import multiprocessing
import os
import socket
import ssl
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from .models import PluginError
from .url import canonicalize_url, sanitize_provenance_url

_IO_TIMEOUT_SECONDS = 30.0
_GET_DEADLINE_SECONDS = 900.0
_MAX_REDIRECTS = 5
_MAX_DNS_ADDRESSES = 32
_CHUNK_BYTES = 64 * 1024
_MAX_BODY_BYTES = 32 * 1024 * 1024


class PublicHTTPSHandler(urllib.request.HTTPSHandler):
    """Use the public-URL client's DNS pinning for every urllib HTTPS hop."""

    def https_open(self, request):
        def connection(authority, timeout=30, **_kwargs):
            parsed = urlsplit("https://" + authority)
            host, port = parsed.hostname, parsed.port or 443
            deadline = time.monotonic() + float(timeout)
            client = PublicHttpClient()
            addresses = client._addresses(host, port, deadline)
            for address in addresses:
                try:
                    return client._connect(host, port, "https", address, deadline)
                except (OSError, TimeoutError, ssl.SSLError):
                    continue
            raise PluginError("operation_failed")

        # A proxy could resolve the hostname again and bypass the pinned address.
        if request.has_proxy():
            raise PluginError("url_unsupported")
        return self.do_open(connection, request)


class PublicHttpClient:
    """Bounded direct-IP HTTP client for explicitly requested public URL imports."""

    def __init__(
        self,
        *,
        resolver: Callable[[str, int], list[str]] | None = None,
        private_test_hosts: set[str] | None = None,
    ) -> None:
        self._resolver = resolver
        self._private_test_hosts = frozenset(private_test_hosts or ())

    def inspect(self, url: str) -> dict[str, object]:
        response, connection, final_url = self._request(
            url, "HEAD", time.monotonic() + _IO_TIMEOUT_SECONDS, max_bytes=None
        )
        try:
            return self._metadata(response, final_url)
        finally:
            response.close()
            connection.close()

    def acquire(
        self, url: str, output: str | Path, *, max_bytes: int = _MAX_BODY_BYTES
    ) -> dict[str, object]:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 1 <= max_bytes <= _MAX_BODY_BYTES:
            raise PluginError("operation_failed")
        destination = Path(output)
        deadline = time.monotonic() + _GET_DEADLINE_SECONDS
        response, connection, final_url = self._request(
            url, "GET", deadline, max_bytes=max_bytes
        )
        created = False
        completed = False
        digest = hashlib.sha256()
        size = 0
        try:
            declared_size = _content_length(response)
            if declared_size is not None and declared_size > max_bytes:
                raise PluginError("operation_failed")
            with destination.open("xb") as stream:
                created = True
                while True:
                    self._set_timeout(connection, deadline)
                    chunk = response.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_bytes:
                        raise PluginError("operation_failed")
                    digest.update(chunk)
                    stream.write(chunk)
                if declared_size is not None and size != declared_size:
                    raise PluginError("operation_failed")
                stream.flush()
                os.fsync(stream.fileno())
            completed = True
            return {
                **self._metadata(response, final_url),
                "size_bytes": size,
                "content_sha256": f"sha256:{digest.hexdigest()}",
            }
        except (OSError, http.client.HTTPException, TimeoutError, ssl.SSLError):
            raise PluginError("operation_failed") from None
        finally:
            response.close()
            connection.close()
            if created and not completed:
                destination.unlink(missing_ok=True)

    def _request(self, url, method, deadline, *, max_bytes):
        current = canonicalize_url(url)
        original_scheme = urlsplit(current).scheme
        for redirect_count in range(_MAX_REDIRECTS + 1):
            parsed = urlsplit(current)
            host = parsed.hostname
            if host is None:
                raise PluginError("url_unsupported")
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            candidates = self._addresses(host, port, deadline)
            connection = None
            for address in candidates:
                try:
                    connection = self._connect(host, port, parsed.scheme, address, deadline)
                    break
                except (OSError, TimeoutError, ssl.SSLError):
                    continue
            if connection is None:
                raise PluginError("operation_failed")
            response = None
            try:
                target = parsed.path or "/"
                if parsed.query:
                    target += "?" + parsed.query
                self._set_timeout(connection, deadline)
                connection.request(
                    method,
                    target,
                    headers={
                        "Accept": "text/plain, text/markdown, text/html;q=0.9, */*;q=0.1",
                        "Accept-Encoding": "identity",
                        "Connection": "close",
                        "User-Agent": "DataForge/0.6.1",
                    },
                )
                self._set_timeout(connection, deadline)
                response = connection.getresponse()
                if response.status in {301, 302, 303, 307, 308}:
                    location = response.getheader("Location")
                    if not location or redirect_count >= _MAX_REDIRECTS:
                        raise PluginError("operation_failed")
                    redirected = canonicalize_url(urljoin(current, location))
                    if original_scheme == "https" and urlsplit(redirected).scheme != "https":
                        raise PluginError("url_unsupported")
                    response.close()
                    connection.close()
                    current = redirected
                    continue
                if response.status != 200:
                    raise PluginError("operation_failed")
                if method == "GET" and max_bytes is not None:
                    declared_size = _content_length(response)
                    if declared_size is not None and declared_size > max_bytes:
                        raise PluginError("operation_failed")
                return response, connection, current
            except PluginError:
                if response is not None:
                    response.close()
                connection.close()
                raise
            except (OSError, ValueError, http.client.HTTPException, TimeoutError, ssl.SSLError):
                if response is not None:
                    response.close()
                connection.close()
                raise PluginError("operation_failed") from None
        raise PluginError("operation_failed")

    def _addresses(self, host: str, port: int, deadline: float) -> tuple[str, ...]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PluginError("timeout")
        try:
            addresses = (
                self._resolver(host, port)
                if self._resolver is not None
                else _resolve_bounded(host, port, min(_IO_TIMEOUT_SECONDS, remaining))
            )
        except PluginError:
            raise
        except Exception:  # noqa: BLE001 - injected resolvers are untrusted; fail closed.
            raise PluginError("operation_failed") from None
        if not isinstance(addresses, (list, tuple)) or not addresses or len(addresses) > _MAX_DNS_ADDRESSES:
            raise PluginError("operation_failed")
        normalized: list[str] = []
        for raw in addresses:
            try:
                address = ipaddress.ip_address(raw)
            except (TypeError, ValueError):
                raise PluginError("operation_failed") from None
            if (not address.is_global or getattr(address, "is_site_local", False)) and not (
                host in self._private_test_hosts and address.is_loopback
            ):
                raise PluginError("url_unsupported")
            text = str(address)
            if text not in normalized:
                normalized.append(text)
        return tuple(normalized)

    def _connect(self, host: str, port: int, scheme: str, address: str, deadline: float):
        ip = ipaddress.ip_address(address)
        family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            sock.settimeout(min(_IO_TIMEOUT_SECONDS, remaining))
            endpoint = (address, port, 0, 0) if family == socket.AF_INET6 else (address, port)
            sock.connect(endpoint)
            peer = ipaddress.ip_address(sock.getpeername()[0])
            if peer != ip:
                raise PluginError("url_unsupported")
            if scheme == "https":
                sock.settimeout(min(_IO_TIMEOUT_SECONDS, max(0.001, deadline - time.monotonic())))
                sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
            connection = (
                http.client.HTTPSConnection(host, port, timeout=_IO_TIMEOUT_SECONDS)
                if scheme == "https"
                else http.client.HTTPConnection(host, port, timeout=_IO_TIMEOUT_SECONDS)
            )
            connection.sock = sock
            return connection
        except Exception:
            sock.close()
            raise

    @staticmethod
    def _set_timeout(connection, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PluginError("timeout")
        if connection.sock is not None:
            connection.sock.settimeout(min(_IO_TIMEOUT_SECONDS, remaining))

    @staticmethod
    def _metadata(response: http.client.HTTPResponse, final_url: str) -> dict[str, object]:
        return {
            "status": response.status,
            "final_url": sanitize_provenance_url(final_url),
            "content_type": (response.getheader("Content-Type") or "").split(";", 1)[0].strip().lower(),
            "content_length": response.getheader("Content-Length") or "",
            "etag": response.getheader("ETag") or "",
            "last_modified": response.getheader("Last-Modified") or "",
        }


def _resolve_worker(connection, host: str, port: int) -> None:
    try:
        values = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        addresses = []
        for value in values:
            if value[0] not in {socket.AF_INET, socket.AF_INET6}:
                continue
            address = str(ipaddress.ip_address(value[4][0]))
            if address not in addresses:
                addresses.append(address)
                if len(addresses) > _MAX_DNS_ADDRESSES:
                    connection.send((False, ()))
                    return
        connection.send((True, addresses))
    except Exception:  # noqa: BLE001 - DNS worker reports only a bounded failure sentinel.
        try:
            connection.send((False, ()))
        except (BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


def _content_length(response: http.client.HTTPResponse) -> int | None:
    raw = response.getheader("Content-Length")
    if raw is None:
        return None
    if not raw.isascii() or not raw.isdecimal():
        raise PluginError("operation_failed")
    try:
        value = int(raw)
    except ValueError:
        raise PluginError("operation_failed") from None
    if value < 0:
        raise PluginError("operation_failed")
    return value


def _resolve_bounded(host: str, port: int, timeout: float) -> tuple[str, ...]:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_resolve_worker, args=(sender, host, port), daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(timeout):
            process.terminate()
            process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=1.0)
            raise PluginError("timeout")
        success, addresses = receiver.recv()
        process.join(timeout=1.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        if not success:
            raise PluginError("operation_failed")
        return tuple(addresses)
    except (EOFError, OSError):
        raise PluginError("operation_failed") from None
    finally:
        receiver.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
