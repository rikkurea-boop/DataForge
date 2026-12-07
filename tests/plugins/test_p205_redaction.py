from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.diagnostics.redaction import redact_evidence, redact_json
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.plugins.url import canonicalize_url, sanitize_provenance_url
from dataforge_workbench.plugins.url_transport import PublicHttpClient
from dataforge_workbench.tools import ToolsService


class _QueryFixtureResponse:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._chunks = [body]
        self._headers = {
            "Content-Type": "text/plain; charset=utf-8",
            "Content-Length": str(len(body)),
        }

    def getheader(self, name: str) -> str | None:
        return self._headers.get(name)

    def read(self, _size: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""

    def close(self) -> None:
        return


class _QueryFixtureTransport:
    requests: ClassVar[list[str]] = []

    def __init__(self) -> None:
        self.sock = None

    def request(self, _method: str, target: str, *, headers: dict[str, str]) -> None:
        del headers
        self.requests.append(target)

    def getresponse(self) -> _QueryFixtureResponse:
        return _QueryFixtureResponse(b"ok\n")

    def close(self) -> None:
        return


def test_sanitize_provenance_url_strips_query_fragment_and_userinfo() -> None:
    assert (
        sanitize_provenance_url("https://user:pass@example.org/path/doc.txt?q=1#top")
        == "https://example.org/path/doc.txt"
    )
    assert (
        sanitize_provenance_url("HTTPS://Example.ORG/path?page=2")
        == "https://Example.ORG/path"
    )
    assert sanitize_provenance_url("") == ""


def test_public_http_client_strips_query_from_persisted_final_url(
    tmp_path: Path, monkeypatch
) -> None:
    _QueryFixtureTransport.requests = []
    monkeypatch.setattr(
        PublicHttpClient,
        "_connect",
        lambda *_args, **_kwargs: _QueryFixtureTransport(),
    )
    client = PublicHttpClient(
        resolver=lambda _host, _port: ["127.0.0.1"],
        private_test_hosts={"example.test"},
    )
    inspected = client.inspect("http://example.test:8080/docs?page=2#section")
    assert inspected["final_url"] == "http://example.test:8080/docs"
    acquired = client.acquire(
        "http://example.test:8080/docs?page=2#section",
        tmp_path / "out.txt",
        max_bytes=1024,
    )
    assert acquired["final_url"] == "http://example.test:8080/docs"
    assert _QueryFixtureTransport.requests == ["/docs?page=2", "/docs?page=2"]


@pytest.mark.parametrize(
    "url",
    [
        "https://bucket.s3.amazonaws.com/item.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=deadbeef",
        "https://storage.googleapis.com/bucket/item.txt?X-Goog-Signature=deadbeef",
        "https://acct.blob.core.windows.net/c/b?sv=2021-06-08&se=2026-01-01&sig=deadbeef",
        "https://example.org/item.txt?jwt=header.payload.sig",
    ],
)
def test_canonicalize_url_blocks_cloud_signed_urls(url: str) -> None:
    with pytest.raises(PluginError):
        canonicalize_url(url)


def test_redaction_and_tools_reject_secrets_cover_provider_tokens(tmp_path: Path) -> None:
    redacted, _ = redact_evidence(
        {
            "auth": "Basic dXNlcjpwYXNz",
            "url": "https://example.org/file?X-Amz-Security-Token=secret#frag",
            "key": "sk-proj-1234567890",
            "hf": "hf_1234567890",
            "gh": "ghp_1234567890 gho_1234567890",
        }
    )
    assert redacted["auth"] == "Basic <redacted>"
    assert redacted["url"] == "https://example.org/file"
    assert redacted["key"] == "<redacted>"
    assert redacted["hf"] == "<redacted>"
    assert redacted["gh"] == "<redacted> <redacted>"
    assert redact_json("Bearer my-token") == "Bearer <redacted>"

    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    tools = ToolsService(workspace)
    rejected = tools.invoke(
        "status",
        {
            "schema_version": "dataforge.tools.v1",
            "target_type": "job",
            "target_id": "job:x",
            "extra": "hf_secret12345",
        },
    )
    assert rejected["ok"] is False
    assert rejected["diagnostics"]["findings"][0]["code"] == "DF601"
