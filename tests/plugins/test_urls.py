from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.artifacts.record_ndjson import iter_record_ndjson
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.multiworker.service import MultiworkerService
from dataforge_workbench.plugins import url_plugins, url_transport
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.plugins.url import canonicalize_url, classify_url
from dataforge_workbench.plugins.url_transport import PublicHttpClient
from dataforge_workbench.sources import SourceIngestionService
from dataforge_workbench.state import SQLiteSourceStateRepository


class FixtureResponse:
    def __init__(
        self,
        status: int,
        headers: dict[str, str],
        *,
        chunks: list[bytes] | None = None,
        fail_after_chunks: bool = False,
    ) -> None:
        self.status = status
        self.headers = headers
        self.chunks = list(chunks or [])
        self.fail_after_chunks = fail_after_chunks

    def getheader(self, name: str) -> str | None:
        return self.headers.get(name)

    def read(self, _size: int) -> bytes:
        if self.chunks:
            return self.chunks.pop(0)
        if self.fail_after_chunks:
            self.fail_after_chunks = False
            raise ConnectionResetError("fixture interrupted response")
        return b""

    def close(self) -> None:
        return


class FixtureTransport:
    body = b"# fixture\nhello\n"
    html = b"<html><head><title>Example page</title></head><body><h1>Lesson</h1><p>Read this.</p><script>secret</script></body></html>"
    requests: ClassVar[list[tuple[str, str, dict[str, str]]]] = []
    connects: ClassVar[list[tuple[str, int, str]]] = []

    def __init__(self) -> None:
        self.target = ""
        self.response: FixtureResponse | None = None
        self.sock = None

    def request(self, method: str, target: str, headers: dict[str, str]) -> None:
        self.target = target
        type(self).requests.append((method, target, dict(headers)))

    def getresponse(self) -> FixtureResponse:
        if self.target == "/redirect":
            self.response = FixtureResponse(
                302, {"Location": "http://private.test/target.txt"}
            )
        elif self.target == "/truncated":
            self.response = FixtureResponse(
                200,
                {
                    "Content-Type": "text/plain; charset=utf-8",
                    "Content-Length": "100",
                },
                chunks=[b"partial"],
                fail_after_chunks=True,
            )
        else:
            body, content_type = (
                (self.html, "text/html; charset=utf-8")
                if self.target == "/article"
                else (self.body, "text/plain; charset=utf-8")
            )
            self.response = FixtureResponse(
                200,
                {
                    "Content-Type": content_type,
                    "Content-Length": str(len(body)),
                },
                chunks=[body],
            )
        return self.response

    def close(self) -> None:
        if self.response is not None:
            self.response.close()


@pytest.fixture
def http_fixture_url(monkeypatch) -> str:
    # ponytail: sandbox bind may be denied; run host socket smoke where it is allowed.
    FixtureTransport.requests = []
    FixtureTransport.connects = []

    def connect(_client, host, port, _scheme, address, _deadline):
        FixtureTransport.connects.append((host, port, address))
        return FixtureTransport()

    monkeypatch.setattr(PublicHttpClient, "_connect", connect)
    return "http://example.test:8080"


def _test_resolver(_host: str, _port: int) -> list[str]:
    return ["127.0.0.1"]


def test_url_classification_and_canonicalization() -> None:
    assert classify_url("https://example.org/files/A%20B.txt")[0] == "DIRECT_FILE"
    assert classify_url("https://example.org/article")[0] == "WEB_PAGE"
    assert classify_url("https://youtube.com/watch?v=1")[0] == "MEDIA_PLATFORM"
    assert classify_url("https://example.org/feed.xml")[0] == "FEED / COLLECTION"
    assert classify_url("https://github.com/org/repo")[0] == "REPOSITORY / DOCUMENTATION"
    assert canonicalize_url(" HTTPS://Example.ORG/a#part ") == "https://example.org/a"
    assert canonicalize_url("https://example.org/a?q=hello") == "https://example.org/a?q=hello"


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/private.txt",
        "https://user:password@example.org/a.txt",
        "https://example.org/a?access_token=secret",
        "https://bucket.s3.amazonaws.com/a.txt?X-Amz-Signature=deadbeef",
        "https://storage.googleapis.com/b/a.txt?X-Goog-Credential=cred",
        "https://acct.blob.core.windows.net/c/a.txt?sv=2021-06-08&se=2026-01-01",
        "https://example.org/a?jwt=header.payload.sig",
        "https://127.0.0.1/private.txt",
    ],
    ids=[
        "file-scheme",
        "userinfo",
        "credential-query",
        "aws-signed-url",
        "gcs-signed-url",
        "azure-sas-url",
        "jwt-query",
        "loopback-ip",
    ],
)
def test_unsafe_or_ambiguous_urls_fail_closed(url: str) -> None:
    with pytest.raises(PluginError):
        canonicalize_url(url)


def test_private_loopback_seam_is_python_only_and_body_is_bounded(
    http_fixture_url: str, tmp_path: Path
) -> None:
    client = PublicHttpClient(
        resolver=_test_resolver,
        private_test_hosts={"example.test"},
    )
    output = tmp_path / "download.txt"
    inspected = client.inspect(f"{http_fixture_url}/file.txt")
    fetched = client.acquire(f"{http_fixture_url}/file.txt", output, max_bytes=1024)

    assert inspected["content_type"] == "text/plain"
    assert fetched["size_bytes"] == len(FixtureTransport.body)
    assert output.read_bytes() == FixtureTransport.body
    assert FixtureTransport.connects == [
        ("example.test", 8080, "127.0.0.1"),
        ("example.test", 8080, "127.0.0.1"),
    ]
    assert [method for method, _target, _headers in FixtureTransport.requests] == [
        "HEAD",
        "GET",
    ]

    with pytest.raises(PluginError):
        client.acquire(
            f"{http_fixture_url}/file.txt",
            tmp_path / "too-small.txt",
            max_bytes=2,
        )
    assert not (tmp_path / "too-small.txt").exists()


def test_default_transport_rejects_loopback_before_request(http_fixture_url) -> None:
    client = PublicHttpClient(resolver=_test_resolver)
    with pytest.raises(PluginError):
        client.inspect(f"{http_fixture_url}/file.txt")
    assert FixtureTransport.connects == []
    assert FixtureTransport.requests == []


def test_every_dns_candidate_must_be_public_before_any_request(http_fixture_url) -> None:
    client = PublicHttpClient(
        resolver=lambda _host, _port: ["127.0.0.1", "10.0.0.1"],
        private_test_hosts={"example.test"},
    )

    with pytest.raises(PluginError):
        client.inspect(f"{http_fixture_url}/file.txt")
    assert FixtureTransport.connects == []
    assert FixtureTransport.requests == []


def test_mismatched_peer_is_rejected_before_request_bytes(monkeypatch) -> None:
    class WrongPeerSocket:
        def __init__(self) -> None:
            self.endpoint = None
            self.sent_bytes = 0
            self.closed = False

        def settimeout(self, _timeout: float) -> None:
            return

        def connect(self, endpoint) -> None:
            self.endpoint = endpoint

        def getpeername(self) -> tuple[str, int]:
            return "93.184.216.35", 80

        def sendall(self, data: bytes) -> None:
            self.sent_bytes += len(data)

        def close(self) -> None:
            self.closed = True

    fake_socket = WrongPeerSocket()
    monkeypatch.setattr(url_transport.socket, "socket", lambda *_args: fake_socket)
    client = PublicHttpClient()
    monkeypatch.setattr(
        client, "_addresses", lambda *_args: ("93.184.216.34",)
    )

    with pytest.raises(PluginError):
        client.inspect("http://example.org/file.txt")

    assert fake_socket.endpoint == ("93.184.216.34", 80)
    assert fake_socket.closed
    assert fake_socket.sent_bytes == 0


def test_redirect_to_private_host_is_rejected_before_followup_request(
    http_fixture_url,
) -> None:
    client = PublicHttpClient(
        resolver=_test_resolver,
        private_test_hosts={"example.test"},
    )

    with pytest.raises(PluginError):
        client.inspect(f"{http_fixture_url}/redirect")
    assert [(method, target) for method, target, _headers in FixtureTransport.requests] == [
        ("HEAD", "/redirect")
    ]
    assert len(FixtureTransport.connects) == 1


def test_interrupted_download_removes_partial_staging_file(
    http_fixture_url, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("dataforge_workbench.plugins.url_transport._IO_TIMEOUT_SECONDS", 0.2)
    client = PublicHttpClient(
        resolver=_test_resolver,
        private_test_hosts={"example.test"},
    )
    output = tmp_path / "partial.txt"

    with pytest.raises(PluginError):
        client.acquire(f"{http_fixture_url}/truncated", output, max_bytes=1024)
    assert not output.exists()


@pytest.mark.parametrize(
    ("path", "plugin_id", "logical_suffix", "expected"),
    [
        (
            "/file.txt",
            "dataforge-plugin-direct-url",
            ".txt",
            b"# fixture\nhello\n",
        ),
        (
            "/article",
            "dataforge-plugin-web-content",
            ".md",
            b"# Example page\n\n# Lesson\n\nRead this.\n",
        ),
    ],
    ids=["direct-text-file", "public-web-page"],
)
def test_builtin_url_import_publishes_canonical_m3_source(
    http_fixture_url,
    monkeypatch,
    tmp_path: Path,
    path: str,
    plugin_id: str,
    logical_suffix: str,
    expected: bytes,
) -> None:
    url = f"{http_fixture_url}{path}"
    staging = tmp_path / "support" / "plugins" / "staging"
    staging.mkdir(parents=True)
    monkeypatch.setattr(url_plugins, "_STAGING_ROOT", staging)
    monkeypatch.setattr(
        url_plugins,
        "PublicHttpClient",
        lambda: PublicHttpClient(
            resolver=_test_resolver,
            private_test_hosts={"example.test"},
        ),
    )
    operation = (
        url_plugins.direct_url_operation
        if plugin_id.endswith("direct-url")
        else url_plugins.web_content_operation
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    initialized = init_workspace(workspace)
    store = LocalArtifactStore(Path(initialized["artifact_root"]), create=False)
    state_path = Path(initialized["state_db"])

    with SQLiteSourceStateRepository(state_path) as state:
        service = SourceIngestionService(state=state, store=store)
        inspected = service.inspect_plugin_source(
            source_locator=url,
            plugin_id=plugin_id,
            inspect=lambda locked_url: operation(
                "inspect_source", {"url": locked_url}
            ),
        )
        assert inspected["logical_suffix"] == logical_suffix
        result = service.ingest_plugin_source(
            source_locator=url,
            plugin_id=plugin_id,
            plugin_version="1.0.0",
            plugin_source="builtin",
            plugin_revision="builtin:1.0.0",
            logical_suffix=logical_suffix,
            staging_root=staging,
            probe=lambda: operation("inspect_source", {"url": url}),
            acquire=lambda destination: operation(
                "acquire", {"url": url, "staging_path": str(destination)}
            ),
            extract=lambda source, destination, acquired: operation(
                "extract",
                {
                    "url": url,
                    "source_path": str(source),
                    "output_path": str(destination),
                    "content_type": acquired["content_type"],
                },
            ),
        )
        assert result.materialized.asset.kind == "plugin"
        assert result.materialized.asset.source_locator == url
        assert result.materialized.asset.metadata["logical_suffix"] == logical_suffix
        assert result.materialized.asset.provenance["plugin_id"] == plugin_id
        assert result.materialized.asset.provenance["operation"] == "extract"
        assert [row["name"] for row in state.migration_rows() if row["version"] == 5] == ["0005_multiworker"]
        with store.open(result.materialized.artifact) as stream:
            assert stream.read() == expected

    with MultiworkerService(workspace, owner_instance_id="url-import-test") as worker:
        submitted = worker.submit_source_profiles(
            [result.materialization_id], profile="text"
        )
        completed = worker.run_available(submitted["job_id"], max_tasks=1)
        assert completed["job_state"] == "COMPLETE"
        task = worker.repository.list_tasks(submitted["job_id"])[0]
        run_id = worker.repository.get_task_status(
            submitted["job_id"], task["task_id"]
        )["run_id"]

    with SQLiteSourceStateRepository(state_path) as state:
        record_refs = [
            ref
            for execution in state.list_stage_executions(run_id)
            for ref in state.get_stage_outputs(execution.stage_execution_id)
            if state.get_artifact_record(ref.artifact_id).artifact.schema_id
            == "dataforge.record.ndjson"
        ]
        assert record_refs
        with store.open(record_refs[0]) as stream:
            records = list(iter_record_ndjson(stream))
        assert records
        assert any(
            "hello" in record.content or "Read this." in record.content
            for record in records
        )


@pytest.mark.parametrize("html,expected", [
    ("<p>inter<strong>nation</strong>al</p>", "international"),
    ("<p><b>Hello</b> <em>world</em>!</p>", "Hello world!"),
    ("<p>こんにちは<span>世界</span>。</p>", "こんにちは世界。"),
    ("<p>Hello <b>world</b>, <a href='#'>friend</a>.</p>", "Hello world, friend."),
    ("<p>one\n <span>two</span>\t three</p>", "one two three"),
])
def test_html_inline_boundaries_follow_original_text(html, expected):
    from dataforge_workbench.plugins.url_plugins import _ReadableHtml

    parser = _ReadableHtml()
    # Network chunks can split a word in exactly the same way as inline tags.
    for i in range(0, len(html), 3):
        parser.feed(html[i:i + 3])
    parser.close()
    assert parser.blocks == [expected]
