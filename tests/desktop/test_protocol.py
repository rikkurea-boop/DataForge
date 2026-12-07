from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from uuid import UUID

import pytest

from dataforge_workbench.desktop.__main__ import _serve_requests
from dataforge_workbench.desktop.adapter import _finetune_options
from dataforge_workbench.desktop.protocol import (
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    ProtocolFault,
    decode_payload,
    encode_frame,
    parse_request,
    read_frame,
)
from dataforge_workbench.security import paths as artifact_paths
from dataforge_workbench.security.secrets import redact_secret_text

_FIXTURE = (
    Path(__file__).parents[2]
    / "apps"
    / "desktop"
    / "protocol"
    / "dataforge.desktop.v1.json"
)


class SplitReader:
    def __init__(self, payload: bytes, chunk_size: int = 1) -> None:
        self._stream = io.BytesIO(payload)
        self._chunk_size = chunk_size

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(min(size, self._chunk_size))


def _request(**overrides: object) -> dict[str, object]:
    return {
        "protocol": PROTOCOL_VERSION,
        "type": "request",
        "id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "method": "health.ping",
        "payload": {},
        **overrides,
    }


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7])
def test_frame_reader_handles_split_prefix_and_payload(chunk_size: int) -> None:
    frame = encode_frame(b'{"type":"hello"}')
    reader = SplitReader(frame, chunk_size)

    assert read_frame(reader) == b'{"type":"hello"}'
    assert read_frame(reader) is None


def test_multiple_frames_are_read_sequentially() -> None:
    first = encode_frame(b"one")
    second = encode_frame(b"two")
    reader = io.BytesIO(first + second)

    assert read_frame(reader) == b"one"
    assert read_frame(reader) == b"two"
    assert read_frame(reader) is None


def test_frame_reader_accepts_one_megabyte_and_rejects_oversize() -> None:
    body = b"x" * MAX_PAYLOAD_BYTES
    assert read_frame(io.BytesIO(encode_frame(body))) == body

    with pytest.raises(ProtocolFault) as exc_info:
        read_frame(io.BytesIO((MAX_PAYLOAD_BYTES + 1).to_bytes(4, "big")))
    assert exc_info.value.code == "DF616"


def test_sidecar_survives_oversized_response_and_handles_shutdown() -> None:
    oversized = _request()
    shutdown = _request(method="shutdown", id="2a264e65-dcc1-46d6-909a-c49a0b6c23f5")
    trailing_frame = encode_frame(json.dumps(_request()).encode())
    input_stream = io.BytesIO(
        encode_frame(json.dumps(oversized).encode())
        + encode_frame(json.dumps(shutdown).encode())
        + trailing_frame
    )
    output = io.BytesIO()
    adapter = Mock()
    adapter.dispatch.side_effect = [{"text": "x" * MAX_PAYLOAD_BYTES}, {"state": "stopping"}]

    assert _serve_requests(adapter, input_stream, output) == 0
    assert input_stream.read() == trailing_frame
    output.seek(0)
    first = json.loads(read_frame(output))
    assert first["id"] == oversized["id"]
    assert first["ok"] is False
    assert first["result"] is None
    assert first["diagnostics"][0]["code"] == "DF627"
    second = json.loads(read_frame(output))
    assert second["id"] == shutdown["id"]
    assert second["ok"] is True
    assert second["result"] == {"state": "stopping"}
    assert read_frame(output) is None
    assert [call.args[0].method for call in adapter.dispatch.call_args_list] == ["health.ping", "shutdown"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS root alias")
def test_artifact_pinning_accepts_macos_tmp_alias() -> None:
    with TemporaryDirectory(dir="/tmp") as directory:
        path = Path(directory)
        sample = path / "sample.txt"
        sample.write_bytes(b"sample")

        with artifact_paths.pin_artifact_directory(path) as fd:
            assert os.path.samestat(os.fstat(fd), path.stat())
        with artifact_paths.open_artifact_file(sample) as stream:
            assert stream.read() == b"sample"


@pytest.mark.parametrize("error_code", [2, 3, 5, 32])
def test_windows_artifact_pinning_distinguishes_missing_paths(monkeypatch, error_code) -> None:
    kernel = Mock()
    kernel.CreateFileW.return_value = artifact_paths.ctypes.c_void_p(-1).value
    monkeypatch.setattr(artifact_paths.ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    get_last_error = Mock(return_value=error_code)
    monkeypatch.setattr(artifact_paths.ctypes, "get_last_error", get_last_error, raising=False)
    path = PureWindowsPath(r"C:\artifacts\missing")

    with artifact_paths._windows_artifact_handles() as (pin, _):
        with pytest.raises(OSError) as error:
            with pin(path):
                pytest.fail("pin unexpectedly succeeded")
    if error_code in (2, 3):
        assert isinstance(error.value, FileNotFoundError)
        assert error.value.errno == error_code
        assert error.value.filename == str(path)
    else:
        assert type(error.value) is OSError
        assert f"Win32 error {error_code}" in str(error.value)
    if error_code == 32:
        assert get_last_error.call_count == 5
    else:
        get_last_error.assert_called_once_with()
    kernel.CloseHandle.assert_not_called()


def test_windows_directory_pinning_allows_write_sharing_without_delete_sharing(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    target = tmp_path / "evals"
    target.mkdir()
    kernel = Mock()
    handles = iter(range(10, 100))
    kernel.CreateFileW.side_effect = lambda *_args: next(handles)
    kernel.GetFileType.return_value = 1

    def fake_info(_handle, metadata) -> int:
        metadata[0] = 0x10  # FILE_ATTRIBUTE_DIRECTORY
        return 1

    kernel.GetFileInformationByHandle.side_effect = fake_info
    monkeypatch.setattr(artifact_paths.ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(artifact_paths, "os", SimpleNamespace(name="nt"))

    with artifact_paths.pin_artifact_directory(target) as fd:
        assert fd is None

    dir_share_modes = [call.args[2] for call in kernel.CreateFileW.call_args_list]
    assert dir_share_modes
    assert all(mode == 3 for mode in dir_share_modes)

    kernel.CreateFileW.reset_mock()
    with artifact_paths._windows_artifact_handles() as (pin, _):
        with pin(target):
            pass
    assert kernel.CreateFileW.call_args.args[2] == 1


@pytest.mark.parametrize(("raw", "expected"), [
    (
        "prefix\n-----BEGIN OPENSSH PRIVATE KEY-----\nfixture\n-----END OPENSSH PRIVATE KEY-----\nsuffix",
        "prefix\n[REDACTED_PRIVATE_KEY]\nsuffix",
    ),
    ("-----BEGIN RSA PRIVATE KEY-----\nfixture\n-----END RSA PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"),
    ("-----BEGIN PRIVATE KEY-----\nfixture\n-----END PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"),
    ("Authorization: Basic abc", "Authorization: Basic [REDACTED]"),
    ("authorization = bearer !short", "authorization = bearer [REDACTED]"),
    ('Authorization: Bearer "fixture"', "Authorization: Bearer [REDACTED]"),
    (r'{"Authorization": "Bearer short,fixture"}', '{"Authorization": "Bearer [REDACTED]"}'),
    ("Basic dXNlcjpwdw==", "Basic [REDACTED]"),
    ("Bearer short-token", "Bearer [REDACTED]"),
    ('{"client_secret": "two words"}', '{"client_secret": "[REDACTED]"}'),
    (r'{"password": "quote\" in value"}', '{"password": "[REDACTED]"}'),
    ('api_key="truncated fixture', 'api_key="[REDACTED]"'),
    ("access_token=fixture; refresh_token='other value'", "access_token=[REDACTED]; refresh_token='[REDACTED]'"),
    ("hf_short1 hf_abcde-", "[REDACTED_TOKEN] [REDACTED_TOKEN]"),
    ("basic setup and a bearer of good news", "basic setup and a bearer of good news"),
])
def test_secret_text_redaction_preserves_surrounding_text(raw: str, expected: str) -> None:
    assert redact_secret_text(raw) == expected
    assert redact_secret_text(expected) == expected


@pytest.mark.parametrize(
    "frame,code",
    [
        (b"\x00\x00\x00\x00", "DF615"),
        (b"\x00\x00", "DF615"),
        (b"\x00\x00\x00\x04ab", "DF615"),
    ],
    ids=["zero-length", "partial-prefix", "partial-payload"],
)
def test_frame_reader_rejects_zero_or_truncated_frames(frame: bytes, code: str) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        read_frame(io.BytesIO(frame))
    assert exc_info.value.code == code


@pytest.mark.parametrize(
    "payload,code",
    [
        (b"\xff", "DF617"),
        (b"{", "DF617"),
        (b'{"a":1,"a":2}', "DF617"),
        (b'{"value":NaN}', "DF617"),
        (b'{"value":Infinity}', "DF617"),
        (b"[]", "DF618"),
    ],
    ids=["invalid-utf8", "malformed-json", "duplicate-keys", "nan", "infinity", "wrong-root"],
)
def test_payload_decoder_fails_closed(payload: bytes, code: str) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(payload)
    assert exc_info.value.code == code


@pytest.mark.parametrize(
    "override,code",
    [
        ({"protocol": "other.v9"}, "DF614"),
        ({"type": "event"}, "DF618"),
        ({"method": "tool.call"}, "DF619"),
        ({"id": "not-a-uuid"}, "DF618"),
        ({"payload": []}, "DF618"),
        ({"payload": {"path": "/private"}}, "DF618"),
        ({"extra": True}, "DF618"),
        ({"method": 1}, "DF618"),
    ],
    ids=["wrong-protocol", "wrong-type", "unknown-method", "bad-id", "wrong-payload", "path-payload-denied", "extra-field", "wrong-method-type"],
)
def test_request_validation_maps_stable_diagnostics(
    override: dict[str, object], code: str
) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(**override)).encode())
    assert exc_info.value.code == code


def test_request_id_is_a_uuid_and_round_trips_exactly() -> None:
    request = parse_request(json.dumps(_request()).encode())
    assert UUID(request.request_id)
    assert request.request_id == "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"


def test_golden_fixture_matches_protocol_request_response() -> None:
    fixture = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert fixture["protocol"] == PROTOCOL_VERSION
    request = parse_request(json.dumps(fixture["request"]).encode())
    assert request.method == "health.ping"
    assert fixture["response"]["id"] == request.request_id
    assert fixture["error_response"]["diagnostics"][0]["code"] == "DF617"


def test_json_payload_rejects_non_object_and_non_finite_values() -> None:
    with pytest.raises(ProtocolFault):
        decode_payload(b"null")
    with pytest.raises(ProtocolFault):
        decode_payload(b'{"value":-Infinity}')


@pytest.mark.parametrize(
    "method,payload",
    [
        ("search.query", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "query": "hello", "limit": "20", "cursor": ""}),
        ("export.prepare", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc"}),
        ("export.run", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "destination_root": os.path.abspath("/tmp/exports")}),
        ("diagnostics.status", {"workspace": os.path.abspath("/tmp/work")}),
        ("diagnostics.doctor", {"workspace": os.path.abspath("/tmp/work")}),
        ("diagnostics.verify", {"workspace": os.path.abspath("/tmp/work"), "kind": "artifact", "identifier": "artifact-1"}),
        ("diagnostics.fix_safe", {"workspace": os.path.abspath("/tmp/work"), "confirmation": "REVALIDATE_STALE_CACHE_MAPPINGS", "expected_count": "1"}),
        ("dataset.search_names", {"workspace": os.path.abspath("/tmp/work"), "query": "JFK", "limit": "20", "cursor": ""}),
        ("dataset.rename", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "display_name": "Lecture notes"}),
    ],
)
def test_d5_methods_have_explicit_typed_payloads(method: str, payload: dict[str, str]) -> None:
    request = _request(method=method, payload=payload)
    parsed = parse_request(json.dumps(request).encode())
    assert parsed.method == method
    assert parsed.payload == payload


@pytest.mark.parametrize(
    "method,payload",
    [
        ("search.query", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "query": "hello", "limit": "21", "cursor": ""}),
        ("search.query", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "query": "", "limit": "10", "cursor": ""}),
        ("export.run", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "destination_root": "relative"}),
        ("diagnostics.verify", {"workspace": os.path.abspath("/tmp/work"), "kind": "all", "identifier": "artifact-1"}),
        ("diagnostics.fix_safe", {"workspace": os.path.abspath("/tmp/work"), "confirmation": "yes", "expected_count": "1"}),
        ("diagnostics.fix_safe", {"workspace": os.path.abspath("/tmp/work"), "confirmation": "REVALIDATE_STALE_CACHE_MAPPINGS", "expected_count": "11"}),
        ("dataset.search_names", {"workspace": os.path.abspath("/tmp/work"), "query": "", "limit": "20", "cursor": ""}),
        ("dataset.search_names", {"workspace": os.path.abspath("/tmp/work"), "query": "JFK", "limit": "21", "cursor": ""}),
        ("dataset.rename", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "display_name": "x" * 121}),
    ],
)
def test_d5_methods_reject_unbounded_or_ambiguous_inputs(method: str, payload: dict[str, str]) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert exc_info.value.code == "DF618"


@pytest.mark.parametrize(
    "method,payload",
    [
        ("plugin.list", {}),
        ("plugin.developer_mode.set", {"enabled": "false", "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE"}),
        ("plugin.invoke", {"plugin_id": "sample-plugin", "payload": {"text": "hello"}}),
        ("plugin.repository.inspect", {"repository_url": "https://example.invalid/plugin"}),
        ("plugin.capability.install", {
            "capability": "documents",
            "network_consent": "true",
            "confirmation": "INSTALL_FIRST_PARTY_CAPABILITY",
        }),
        ("plugin.install.status", {"install_id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"}),
        ("plugin.repository.install", {
            "repository_url": "https://example.invalid/plugin",
            "revision": "a" * 40,
            "manifest_sha256": "b" * 64,
            "tree_sha256": "c" * 64,
            "confirmation": "INSTALL_PINNED_PLUGIN_REVISION",
        }),
        ("plugin.trust_revision", {
            "plugin_id": "sample-plugin",
            "repository_url": "https://example.invalid/plugin",
            "revision": "a" * 40,
            "confirmation": "TRUST_EXACT_PLUGIN_REVISION",
        }),
        ("plugin.remove", {
            "plugin_id": "sample-plugin",
            "confirmation": "REMOVE_PLUGIN_RUNTIME_ONLY",
        }),
    ],
)
def test_plugin_manager_methods_validate_exact_typed_payloads(
    method: str, payload: dict[str, object]
) -> None:
    parsed = parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert parsed.method == method
    assert parsed.payload == payload


@pytest.mark.parametrize(
    "payload",
    [
        {"plugin_id": "sample-plugin", "payload": ["hello"]},
        {"plugin_id": "sample-plugin", "payload": {"text": "hello"}, "entrypoint": "evil:run"},
        {"plugin_id": "Sample-plugin", "payload": {"text": "hello"}},
    ],
)
def test_plugin_invoke_rejects_non_object_or_unbounded_routing_fields(payload) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method="plugin.invoke", payload=payload)).encode())
    assert exc_info.value.code == "DF618"


@pytest.mark.parametrize(
    "method,payload",
    [
        ("plugin.repository.inspect", {"repository_url": "file:///tmp/repo"}),
        ("plugin.repository.install", {
            "repository_url": "https://example.invalid/plugin",
            "revision": "HEAD",
            "manifest_sha256": "b" * 64,
            "tree_sha256": "c" * 64,
            "confirmation": "INSTALL_PINNED_PLUGIN_REVISION",
        }),
        ("plugin.repository.install", {
            "repository_url": "https://example.invalid/plugin",
            "revision": "a" * 40,
            "manifest_sha256": "b" * 64,
            "tree_sha256": "c" * 64,
            "confirmation": "yes",
        }),
        ("plugin.developer_mode.set", {"enabled": "true", "confirmation": ""}),
        ("plugin.install.status", {"install_id": "not-an-id"}),
        ("plugin.trust_revision", {
            "plugin_id": "sample-plugin",
            "repository_url": "https://example.invalid/plugin",
            "revision": "a" * 40,
            "confirmation": "REMOVE_PLUGIN_RUNTIME_ONLY",
        }),
    ],
)
def test_plugin_manager_rejects_noncanonical_or_unconfirmed_payloads(
    method: str, payload: dict[str, str]
) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert exc_info.value.code == "DF618"


def test_path_fields_accept_windows_absolute_paths_and_reject_relative(monkeypatch) -> None:
    import dataforge_workbench.desktop.protocol as proto

    monkeypatch.setattr(proto, "Path", PureWindowsPath)
    parsed = parse_request(
        json.dumps(
            _request(
                method="workspace.init",
                payload={"workspace": r"C:\Users\runneradmin\AppData\Local\Temp\ws"},
            )
        ).encode()
    )
    assert parsed.payload["workspace"] == r"C:\Users\runneradmin\AppData\Local\Temp\ws"

    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(
            json.dumps(
                _request(method="workspace.init", payload={"workspace": r"C:relative\ws"})
            ).encode()
        )
    assert exc_info.value.code == "DF618"


@pytest.mark.parametrize(
    ("method", "payload"),
    [
        ("studio.hf.status", {"workspace": os.path.abspath("/tmp/ws"), "verify": "maybe"}),
        ("studio.hf.auth", {"workspace": os.path.abspath("/tmp/ws"), "action": "delete"}),
        ("studio.hf.search", {"workspace": os.path.abspath("/tmp/ws"), "query": "qwen", "kind": "space"}),
        ("studio.hf.search", {"workspace": os.path.abspath("/tmp/ws"), "query": "qwen", "limit": "99"}),
        ("studio.hf.pull", {"workspace": os.path.abspath("/tmp/ws"), "repo_id": "a/b", "revision": "main"}),
        (
            "studio.hf.pull",
            {"workspace": os.path.abspath("/tmp/ws"), "repo_id": "a/b", "revision": "a" * 64},
        ),
        (
            "studio.hf.push",
            {
                "workspace": os.path.abspath("/tmp/ws"),
                "repo_id": "a/b",
                "artifact_kind": "lora_adapter",
                "confirmation": "WRONG",
            },
        ),
        (
            "studio.hf.push",
            {
                "workspace": os.path.abspath("/tmp/ws"),
                "repo_id": "a/b",
                "artifact_kind": "pickle_raw",
                "confirmation": "PUSH_HUGGINGFACE_HUB",
            },
        ),
    ],
)
def test_studio_hf_protocol_rejects_invalid_payloads(
    method: str, payload: dict[str, str]
) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert exc_info.value.code == "DF618"


def test_studio_hf_protocol_accepts_valid_requests() -> None:
    sha40 = "0123456789abcdef0123456789abcdef01234567"
    parsed_pull = parse_request(
        json.dumps(
            _request(
                method="studio.hf.pull",
                payload={
                    "workspace": os.path.abspath("/tmp/ws"),
                    "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
                    "revision": sha40,
                    "kind": "model",
                    "files": "",
                },
            )
        ).encode()
    )
    assert parsed_pull.method == "studio.hf.pull"
    assert parsed_pull.payload["revision"] == sha40

    parsed_push = parse_request(
        json.dumps(
            _request(
                method="studio.hf.push",
                payload={
                    "workspace": os.path.abspath("/tmp/ws"),
                    "repo_id": "alice/my-lora",
                    "artifact_kind": "lora_adapter",
                    "run_id": "ft-1",
                    "private": "true",
                    "license": "apache-2.0",
                    "confirmation": "PUSH_HUGGINGFACE_HUB",
                },
            )
        ).encode()
    )
    assert parsed_push.method == "studio.hf.push"


@pytest.mark.parametrize(
    ("method", "payload"),
    [
        ("secrets.status", {"workspace": os.path.abspath("/tmp/ws"), "slot": "bad slot!"}),
        ("secrets.set", {"workspace": os.path.abspath("/tmp/ws"), "slot": "../escape", "value": "abc"}),
        ("secrets.set", {"workspace": os.path.abspath("/tmp/ws"), "slot": "ssh_key:default", "value": "   "}),
        ("secrets.delete", {"workspace": os.path.abspath("/tmp/ws"), "slot": "unknown_slot"}),
        (
            "studio.ssh.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "host_key_policy": "off"},
        ),
        (
            "studio.ssh.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "port": "99999"},
        ),
        (
            "studio.ssh.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "known_hosts_path": "relative/known_hosts"},
        ),
        (
            "studio.ssh.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "hostname": "-oProxyCommand=bad"},
        ),
        (
            "studio.colab.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "execution_mode": "invalid_mode"},
        ),
    ],
)
def test_ssh_and_secrets_protocol_rejects_invalid_payloads(
    method: str, payload: dict[str, str]
) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert exc_info.value.code == "DF618"


def test_ssh_and_secrets_protocol_accepts_valid_requests() -> None:
    pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH PRIVATE KEY-----"
    req_set = parse_request(
        json.dumps(
            _request(
                method="secrets.set",
                payload={"workspace": os.path.abspath("/tmp/ws"), "slot": "ssh_key:default", "value": pem},
            )
        ).encode()
    )
    assert req_set.method == "secrets.set"
    assert req_set.payload["value"] == pem

    req_cfg = parse_request(
        json.dumps(
            _request(
                method="studio.ssh.configure",
                payload={
                    "workspace": os.path.abspath("/tmp/ws"),
                    "host_id": "pod1",
                    "hostname": "gpu.example.net",
                    "port": "2222",
                    "username": "ubuntu",
                    "remote_work_dir": "~/runs",
                    "remote_python": "python3",
                    "host_key_policy": "accept_new",
                    "known_hosts_path": os.path.abspath("/Users/test/.ssh/known_hosts"),
                    "connect_timeout_s": "20",
                    "set_as_default_mode": "true",
                },
            )
        ).encode()
    )
    assert req_cfg.method == "studio.ssh.configure"

    req_mode = parse_request(
        json.dumps(
            _request(
                method="studio.colab.configure",
                payload={"workspace": os.path.abspath("/tmp/ws"), "execution_mode": "ssh_remote"},
            )
        ).encode()
    )
    assert req_mode.payload["execution_mode"] == "ssh_remote"


@pytest.mark.parametrize(
    ("method", "payload", "key", "valid"),
    [
        ("studio.colab.configure", {}, "idle_timeout_minutes", "240"),
        ("studio.colab.exec_cell", {"code": "pass"}, "timeout_s", "600"),
        ("studio.notebook.export", {"base_model": "model"}, "lisa_layers", "64"),
        ("studio.notebook.export", {"base_model": "model"}, "epochs", "20"),
        ("studio.notebook.export", {"base_model": "model"}, "lora_r", "128"),
        ("studio.vector.edit", {"vector_id": "v", "scale": "1", "normalize": "false"}, "keep_top_k", "1"),
        ("studio.ssh.configure", {}, "port", "65535"),
        ("studio.ssh.configure", {}, "connect_timeout_s", "120"),
    ],
)
def test_oversized_numeric_strings_are_protocol_faults(method, payload, key, valid):
    payload = {"workspace": os.path.abspath("/tmp/ws"), **payload, key: valid}
    assert parse_request(json.dumps(_request(method=method, payload=payload)).encode()).method == method
    payload[key] = "9" * 5000
    with pytest.raises(ProtocolFault) as error:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert error.value.code == "DF618"


def test_numeric_conversion_failure_is_a_protocol_fault(monkeypatch):
    from dataforge_workbench.desktop import protocol

    def failed_conversion(_value):
        raise ValueError("integer conversion failed")

    monkeypatch.setattr(protocol, "int", failed_conversion, raising=False)
    with pytest.raises(ProtocolFault) as error:
        protocol._decimal_int("12", 2)
    assert error.value.code == "DF618"


_PHASE_ONE_FINE_TUNE = {
    "base_model": "model", "manifest_artifact_id": "manifest", "epochs": "1",
    "lora_r": "16", "learning_rate": "0.0002", "runtime_spec": "", "execution_mode": "",
    "vaccine_vector_id": "",
}


def _phase_one_request(method: str, **payload: object):
    return parse_request(json.dumps(_request(
        method=method, payload={"workspace": os.path.abspath("/tmp/ws"), **payload},
    )).encode())


@pytest.mark.parametrize(("method", "payload"), [
    ("studio.pairs.export_preference", {}),
    ("studio.pairs.export_preference", {"trait": "style", "output_name": "training"}),
    ("studio.eval.diff_runs", {"run_ids": '["base","candidate"]', "metrics": "[]"}),
    ("studio.eval.diff_runs", {"run_ids": '["base","candidate"]', "metrics": ""}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"saved"}', "run_id": "run", "samples": ""}),
    ("studio.eval.run_rubric", {
        "rubric": '{"rules":[{"kind":"contains"}]}',
        "samples": json.dumps([{"prompt": "hello", "output": "x" * 20_000}]),
    }),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"saved"}', "adapter_path": r"C:\models\adapter"}),
    ("studio.eval.results.list", {}),
    ("studio.eval.results.list", {"limit": "200", "run_id": "base"}),
])
def test_phase_one_rpc_requests_keep_string_payloads(method, payload):
    req = _phase_one_request(method, **payload)
    assert req.method == method
    for key, value in payload.items():
        assert req.payload[key] == value


@pytest.mark.parametrize("size", [65_537, 524_288, 524_289])
def test_rubric_sample_length_limit(size: int) -> None:
    samples = json.dumps([{"output": "x" * (size - len(json.dumps([{"output": ""}])))}])
    assert len(samples) == size
    payload = {"rubric": '{"rubric_id":"x"}', "samples": samples}
    if size <= 524_288:
        assert _phase_one_request("studio.eval.run_rubric", **payload).payload["samples"] == samples
    else:
        with pytest.raises(ProtocolFault) as error:
            _phase_one_request("studio.eval.run_rubric", **payload)
        assert error.value.code == "DF618"


@pytest.mark.parametrize(("method", "payload"), [
    ("studio.pairs.export_preference", {"extra": "field"}),
    ("studio.eval.diff_runs", {"run_ids": ["base", "candidate"]}),
    ("studio.eval.diff_runs", {"run_ids": '["base"]'}),
    ("studio.eval.diff_runs", {"run_ids": '["base","  "]'}),
    ("studio.eval.diff_runs", {"run_ids": '["base",1]'}),
    ("studio.eval.diff_runs", {"run_ids": '["base","candidate"]', "metrics": '[""]'}),
    ("studio.eval.diff_runs", {"run_ids": '["base","candidate"]', "metrics": "null"}),
    ("studio.eval.run_rubric", {"rubric": "{}", "run_id": "run"}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x","rubric_id":"y"}', "run_id": "run"}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x","weight":1e1000}', "run_id": "run"}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x"}', "samples": "[null]"}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x"}', "samples": "[]", "run_id": " "}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x"}', "adapter_path": "relative"}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x"}', "adapter_path": "/tmp/../adapter"}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x"}', "adapter_path": r"C:\tmp\..\adapter"}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x"}', "adapter_path": r"\\server\..\adapter"}),
    ("studio.eval.run_rubric", {"rubric": '{"rubric_id":"x"}', "adapter_path": "/tmp/\x00adapter"}),
    ("studio.eval.results.list", {"limit": "0"}),
    ("studio.eval.results.list", {"limit": "201"}),
    ("studio.eval.results.list", {"limit": "0001"}),
    ("studio.eval.results.list", {"limit": "1.0"}),
    ("studio.eval.results.list", {"limit": "٢٠"}),
])
def test_phase_one_rpc_requests_reject_invalid_payloads(method, payload):
    with pytest.raises(ProtocolFault) as error:
        _phase_one_request(method, **payload)
    assert error.value.code == "DF618"


@pytest.mark.parametrize(("objective", "source", "valid"), [
    ("", "", False), ("sft", "pairs", False), ("dpo", "", True), ("orpo", "pairs", True),
    ("dpo", "dataset", False), ("orpo", "dataset", False),
])
def test_empty_finetune_manifest_is_only_allowed_for_preference_pairs(objective, source, valid):
    payload = {
        **_PHASE_ONE_FINE_TUNE, "manifest_artifact_id": "",
        "training_objective": objective, "preference_source": source,
    }
    if valid:
        assert _phase_one_request("studio.finetune.launch", **payload).payload["manifest_artifact_id"] == ""
    else:
        with pytest.raises(ProtocolFault) as error:
            _phase_one_request("studio.finetune.launch", **payload)
        assert error.value.code == "DF618"


@pytest.mark.parametrize(("trait", "options"), [
    ("  concise \t", {"pair_trait_filter": "concise"}),
    (" \t ", {}),
])
def test_finetune_option_trims_trait_filter(trait: str, options: dict[str, str]) -> None:
    assert _finetune_options({"pair_trait_filter": trait}) == options


@pytest.mark.parametrize(("method", "payload"), [
    ("studio.finetune.launch", _PHASE_ONE_FINE_TUNE),
    ("studio.notebook.export", {"base_model": "model", "manifest_artifact_id": ""}),
])
def test_extended_finetune_rpc_validates_options_and_preserves_legacy_payload(method, payload):
    options = {
        "training_objective": "dpo", "beta": "0.01", "preference_source": "dataset",
        "pair_trait_filter": "trait", "resume_from_checkpoint": "checkpoint/step-1",
        "colab_gpu_fallback_order": '[" a100 ", "T4", "a100"]',
    }
    legacy = _phase_one_request(method, **payload)
    assert all(key not in legacy.payload for key in options)
    assert _phase_one_request(method, **payload, **options).payload["beta"] == "0.01"

    for key, value in (
        ("training_objective", "ppo"), ("preference_source", "file"),
        ("beta", "nan"), ("beta", "1e1000"), ("beta", "0.009"), ("beta", "5.01"), ("beta", True),
        ("pair_trait_filter", "t" * 129),
        ("resume_from_checkpoint", "a/../b"), ("resume_from_checkpoint", r"C:..\b"),
        ("resume_from_checkpoint", "a\tb"), ("resume_from_checkpoint", "a" * 1025),
        ("colab_gpu_fallback_order", "[\"V100\"]"),
    ):
        with pytest.raises(ProtocolFault) as error:
            _phase_one_request(method, **payload, **{**options, key: value})
        assert error.value.code == "DF618"


@pytest.mark.parametrize("order", ["[]", '[" "]', '["T4", 1]', '"T4"', "null", "broken", ["T4"]])
def test_colab_configure_rejects_invalid_fallback_orders(order):
    with pytest.raises(ProtocolFault) as error:
        _phase_one_request("studio.colab.configure", colab_gpu_fallback_order=order)
    assert error.value.code == "DF618"
