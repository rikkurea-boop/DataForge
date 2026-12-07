"""Tests for Google Colab v1beta API client, OAuth PKCE, and P2-05 secret hygiene."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import socket
import ssl
import stat
import struct
import subprocess
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import urlopen

import pytest

from dataforge_workbench.studio import colab as colab_mod
from dataforge_workbench.studio.colab import (
    _JUPYTER_STREAM_READ_BYTES,
    COLAB_SCOPE_FULL,
    DEFAULT_COLAB_SPECS,
    ColabApiClient,
    ColabStreamingUnavailableError,
    ColabTokenStore,
    _execute_via_jupyter_ws,
    _handle_oauth_callback_path,
    _post_token_form,
    build_oauth_authorize_url,
    consume_dataforge_event_lines,
    decode_ws_frame,
    encode_ws_frame,
    exchange_oauth_code,
    extract_jupyter_ws_result,
    generate_pkce_pair,
    load_google_desktop_client_json,
    normalize_runtime_spec,
    refresh_oauth_token,
    run_loopback_oauth_login,
    to_colab_runtime_key,
)
from dataforge_workbench.studio.models import StudioError


def test_pkce_and_oauth_url_generation() -> None:
    verifier, challenge = generate_pkce_pair()
    assert len(verifier) >= 43
    assert verifier != challenge
    url = build_oauth_authorize_url(
        client_id="client-123.apps.googleusercontent.com",
        redirect_uri="http://127.0.0.1:8765/callback",
        code_challenge=challenge,
        state="state-xyz",
    )
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    assert parsed.scheme == "https"
    assert qs["client_id"] == ["client-123.apps.googleusercontent.com"]
    assert qs["scope"] == [COLAB_SCOPE_FULL]
    assert qs["code_challenge_method"] == ["S256"]


def test_token_store_permissions_and_p205_redaction(tmp_path: Path) -> None:
    store = ColabTokenStore(tmp_path)
    assert store.redacted_status()["connected"] is False

    status = store.save_token(
        access_token="ya29.super-secret-token-value",
        refresh_token="1//0g-secret-refresh-value",
        expires_in_seconds=3600,
    )
    assert status["connected"] is True
    assert status["has_refresh_token"] is True
    serialized = json.dumps(status)
    assert "super-secret" not in serialized
    assert "refresh-value" not in serialized

    if os.name == "posix":
        mode = stat.S_IMODE(store.path.stat().st_mode)
        assert mode == 0o600
    assert store.load_access_token() == "ya29.super-secret-token-value"


def test_colab_api_client_mock_transport_end_to_end() -> None:
    calls: list[tuple[str, str]] = []
    uploaded_files: dict[str, bytes] = {}
    poll_count = {"n": 0}

    def fake_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, dict[str, str], bytes]:
        calls.append((method, url))
        if url.endswith("/runtimespecs"):
            assert headers["Authorization"] == "Bearer mock-oauth-token"
            return (
                200,
                {},
                json.dumps({"runtimeSpecs": [{"acceleratorType": "NVIDIA_L4", "eligible": True}]}).encode(),
            )
        if "/runtimes?requestId=" in url and method == "POST":
            return 200, {}, json.dumps({"name": "operations/op-1", "done": False}).encode()
        if url.endswith("/operations/op-1") and method == "GET":
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                return 200, {}, json.dumps({"name": "operations/op-1", "done": False}).encode()
            return (
                200,
                {},
                json.dumps(
                    {
                        "name": "operations/op-1",
                        "done": True,
                        "response": {
                            "name": "projects/p/locations/us/runtimes/rt-1",
                            "connectionInfo": {
                                "url": "https://rt-1.prod.colab.dev",
                                "token": "jupyter-tok-1",
                            },
                        },
                    }
                ).encode(),
            )
        if "/api/contents/" in url and method == "PUT":
            assert headers["X-Colab-Runtime-Proxy-Token"] == "jupyter-tok-1"
            payload = json.loads(body.decode("utf-8"))
            remote_name = url.split("/api/contents/")[-1]
            uploaded_files[remote_name] = base64.b64decode(payload["content"])
            return 201, {}, json.dumps({"path": remote_name}).encode()
        if url.endswith("/api/sessions") and method == "POST":
            return 201, {}, json.dumps({"id": "sess-1", "kernel": {"id": "kern-1"}}).encode()
        if url.endswith("/api/kernels/kern-1/execute") and method == "POST":
            return (
                200,
                {},
                json.dumps(
                    {
                        "status": "ok",
                        "stdout": 'DATAFORGE_EVENT:{"stage":"training_completed","loss":0.42}\n',
                    }
                ).encode(),
            )
        if url.endswith("/runtimes/rt-1") and method == "DELETE":
            return 200, {}, b"{}"
        raise AssertionError(f"Unexpected call: {method} {url}")

    client = ColabApiClient("mock-oauth-token", transport=fake_transport)
    specs = client.list_runtime_specs()
    assert specs[0]["source"] == "live_api"
    assert DEFAULT_COLAB_SPECS[0]["source"] == "cached_catalog"

    runtime = client.create_runtime({"acceleratorType": "NVIDIA_L4"}, poll_interval_s=0)
    conn = runtime["connectionInfo"]
    result = client.execute_code_on_jupyter(conn, "print('hi')", job_tag="unit")
    assert result["events"] == [{"stage": "training_completed", "loss": 0.42}]
    assert b"print('hi')" in uploaded_files["content/dataforge_unit.py"]

    client.delete_runtime(runtime["name"])
    assert any(m == "DELETE" for m, _ in calls)


def test_https_enforced_for_default_colab_transport() -> None:
    client = ColabApiClient("tok", api_base="http://insecure.example.com/v1beta")
    with pytest.raises(StudioError, match="https://"):
        client.list_runtime_specs()


def test_load_google_desktop_client_json(tmp_path: Path) -> None:
    valid = tmp_path / "client_secret.json"
    valid.write_text(
        json.dumps({"installed": {"client_id": "cid-1.apps.googleusercontent.com", "client_secret": "sec-1"}}),
        encoding="utf-8",
    )
    cid, sec = load_google_desktop_client_json(valid)
    assert cid == "cid-1.apps.googleusercontent.com"
    assert sec == "sec-1"

    bad = tmp_path / "bad.json"
    bad.write_text('{"installed": {}}', encoding="utf-8")
    with pytest.raises(StudioError, match="client_id"):
        load_google_desktop_client_json(bad)


def test_exchange_and_refresh_oauth_token() -> None:
    def fake_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, dict[str, str], bytes]:
        assert method == "POST"
        assert url == "https://oauth2.googleapis.com/token"
        assert headers["Content-Type"] == "application/x-www-form-urlencoded"
        decoded = parse_qs((body or b"").decode("utf-8"))
        if decoded["grant_type"] == ["authorization_code"]:
            assert decoded["code"] == ["auth-code-1"]
            return (
                200,
                {},
                json.dumps(
                    {
                        "access_token": "ya29.new-access",
                        "refresh_token": "1//new-refresh",
                        "expires_in": 3600,
                        "scope": COLAB_SCOPE_FULL,
                    }
                ).encode(),
            )
        assert decoded["grant_type"] == ["refresh_token"]
        return 200, {}, json.dumps({"access_token": "ya29.refreshed", "expires_in": 3600}).encode()

    exchanged = exchange_oauth_code(
        client_id="cid-1",
        code="auth-code-1",
        redirect_uri="http://127.0.0.1:9999/callback",
        code_verifier="verifier-xyz",
        client_secret="sec-1",
        transport=fake_transport,
    )
    assert exchanged["access_token"] == "ya29.new-access"
    refreshed = refresh_oauth_token(
        client_id="cid-1",
        refresh_token="1//new-refresh",
        client_secret="sec-1",
        transport=fake_transport,
    )
    assert refreshed["access_token"] == "ya29.refreshed"


def test_run_loopback_oauth_login_round_trip_and_state_guard(tmp_path: Path) -> None:
    import io
    import threading

    def fake_token_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, dict[str, str], bytes]:
        return (
            200,
            {},
            json.dumps(
                {
                    "access_token": "ya29.loopback-secret-token",
                    "refresh_token": "1//loopback-refresh-secret",
                    "expires_in": 3600,
                    "scope": COLAB_SCOPE_FULL,
                }
            ).encode(),
        )

    class _FakeCallbackServer:
        server_address = ("127.0.0.1", 54321)

        def __init__(self, handler_cls, query_builder) -> None:
            self._handler_cls = handler_cls
            self._query_builder = query_builder
            self._stop = threading.Event()
            self.last_status: int | None = None

        def serve_forever(self, poll_interval: float = 0.1) -> None:
            self._stop.wait(timeout=5)

        def dispatch(self, auth_url: str) -> None:
            qs = parse_qs(urlparse(auth_url).query)
            req_path = self._query_builder(qs["state"][0])
            handler = self._handler_cls.__new__(self._handler_cls)
            handler.path = req_path
            handler.wfile = io.BytesIO()
            captured = {}
            handler.send_response = lambda code: captured.__setitem__("status", code)
            handler.send_header = lambda _k, _v: None
            handler.end_headers = lambda: None
            handler.do_GET()
            self.last_status = captured.get("status")

        def shutdown(self) -> None:
            self._stop.set()

        def server_close(self) -> None:
            return None

    server_holder: dict[str, _FakeCallbackServer] = {}

    def make_ok_server(_addr, handler_cls):
        srv = _FakeCallbackServer(handler_cls, lambda st: f"/callback?code=loopback-code&state={st}")
        server_holder["srv"] = srv
        return srv

    status = run_loopback_oauth_login(
        workspace=tmp_path,
        client_id="cid-loopback",
        client_secret="sec-loopback",
        open_browser=False,
        timeout_s=5,
        transport=fake_token_transport,
        server_factory=make_ok_server,
        on_authorize_url=lambda auth_url: server_holder["srv"].dispatch(auth_url),
    )
    assert server_holder["srv"].last_status == 200
    assert status["connected"] is True
    assert status["has_refresh_token"] is True
    assert "loopback-secret-token" not in json.dumps(status)
    assert ColabTokenStore(tmp_path).load_access_token() == "ya29.loopback-secret-token"

    def make_bad_state_server(_addr, handler_cls):
        srv = _FakeCallbackServer(handler_cls, lambda _st: "/callback?code=c&state=wrong-state")
        server_holder["bad"] = srv
        return srv

    with pytest.raises(StudioError, match="state mismatch"):
        run_loopback_oauth_login(
            workspace=tmp_path / "bad",
            client_id="cid-loopback",
            open_browser=False,
            timeout_s=5,
            transport=fake_token_transport,
            server_factory=make_bad_state_server,
            on_authorize_url=lambda auth_url: server_holder["bad"].dispatch(auth_url),
        )
    assert server_holder["bad"].last_status == 400
    code_204, _, _, _ = _handle_oauth_callback_path("/favicon.ico", expected_state="s")
    assert code_204 == 204


def test_v1beta_runtime_spec_normalization_and_auto_refresh(tmp_path: Path) -> None:
    t4_highmem = normalize_runtime_spec(
        {
            "eligible": True,
            "key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"},
        }
    )
    assert t4_highmem["spec_id"] == "gpu_t4_highmem"
    assert t4_highmem["shape"] == "SHAPE_HIGHMEM"
    assert t4_highmem["vram_gb"] == 16
    assert t4_highmem["eligible"] is True
    assert to_colab_runtime_key(t4_highmem["spec_id"]) == {
        "variant": "VARIANT_GPU",
        "accelerator": "T4",
        "shape": "SHAPE_HIGHMEM",
    }

    h100_ineligible = normalize_runtime_spec(
        {"key": {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}}
    )
    assert h100_ineligible["eligible"] is False
    assert h100_ineligible["spec_id"] == "gpu_h100"

    store = ColabTokenStore(tmp_path)
    store.save_token(
        access_token="ya29.expiring-soon",
        refresh_token="1//refresh-keep",
        expires_in_seconds=60,
        client_id="cid-refresh",
        client_secret="sec-refresh",
    )
    assert store.is_expiring_soon(within_seconds=120) is True
    refreshed = store.ensure_fresh_access_token(
        within_seconds=120,
        transport=lambda _m, _u, _h, _b: (
            200,
            {},
            json.dumps({"access_token": "ya29.auto-refreshed", "expires_in": 3600}).encode(),
        ),
    )
    assert refreshed == "ya29.auto-refreshed"
    assert store.is_expiring_soon(within_seconds=120) is False


def test_ws_frame_codec_and_jupyter_executor() -> None:
    import io

    mask = b"\x12\x34\x56\x78"
    payload = b'{"msg_type":"stream","text":"DATAFORGE_EVENT:{\\"ok\\":true}\\n"}'
    frame = encode_ws_frame(0x1, payload, mask_key=mask)
    stream = io.BytesIO(frame)
    fin, opcode, decoded = decode_ws_frame(stream.read)
    assert fin is True
    assert opcode == 0x1
    assert decoded == payload

    large_payload = b"x" * 300
    large_frame = encode_ws_frame(0x2, large_payload, mask_key=mask)
    large_stream = io.BytesIO(large_frame)
    fin2, op2, decoded2 = decode_ws_frame(large_stream.read)
    assert fin2 is True
    assert op2 == 0x2
    assert decoded2 == large_payload

    ws_out = extract_jupyter_ws_result(
        [
            {"parent_header": {"msg_id": "other"}, "msg_type": "stream", "content": {"name": "stdout", "text": "skip\n"}},
            {
                "parent_header": {"msg_id": "m1"},
                "msg_type": "stream",
                "content": {"name": "stdout", "text": 'DATAFORGE_EVENT:{"stage":"ws_ok","cuda":true}\n'},
            },
            {"parent_header": {"msg_id": "m1"}, "msg_type": "execute_reply", "content": {"status": "ok"}},
        ],
        msg_id="m1",
    )
    assert ws_out["status"] == "ok"
    assert ws_out["events"] == [{"stage": "ws_ok", "cuda": True}]

    def fake_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        if "/api/contents/" in url and method == "PUT":
            return 201, {}, json.dumps({"path": "ok"}).encode()
        if url.endswith("/api/sessions") and method == "POST":
            return 201, {}, json.dumps({"id": "sess-ws", "kernel": {"id": "kern-ws"}}).encode()
        raise AssertionError(f"Unexpected call: {method} {url}")

    ws_client = ColabApiClient(
        "tok",
        transport=fake_transport,
        ws_executor=lambda base_url, kernel_id, session_id, j_hdrs, code: {
            "status": "ok",
            "stdout": f"executed:{kernel_id}:{session_id}\nDATAFORGE_EVENT:{{\"stage\":\"ws_injected\"}}\n",
        },
    )
    res = ws_client.execute_code_on_jupyter(
        {"url": "https://rt-ws.prod.colab.dev", "token": "proxy-tok"},
        "print(1)",
        job_tag="ws",
    )
    assert res["kernel_id"] == "kern-ws"
    assert res["events"] == [{"stage": "ws_injected"}]


def test_create_runtime_retries_transient_no_runtimes() -> None:
    seen_req_ids: list[str] = []

    def flaky_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        if "/runtimes?requestId=" in url and method == "POST":
            seen_req_ids.append(url.split("requestId=")[-1])
            if len(seen_req_ids) == 1:
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "error": {"code": 8, "message": "NO_RUNTIMES available in zone"},
                        }
                    ).encode(),
                )
            return (
                200,
                {},
                json.dumps(
                    {
                        "done": True,
                        "response": {
                            "name": "projects/p/locations/us/runtimes/rt-retry-ok",
                            "connectionInfo": {
                                "url": "https://rt-retry-ok.prod.colab.dev",
                                "token": "proxy-retry",
                            },
                        },
                    }
                ).encode(),
            )
        raise AssertionError(f"Unexpected call: {method} {url}")

    client = ColabApiClient("tok", transport=flaky_transport)
    rt = client.create_runtime({"acceleratorType": "NVIDIA_TESLA_T4"}, poll_interval_s=0, max_retries=2)
    assert rt["name"] == "projects/p/locations/us/runtimes/rt-retry-ok"
    assert len(seen_req_ids) == 2
    assert seen_req_ids[0] != seen_req_ids[1]


def test_format_colab_operation_error_and_gpu_fallback() -> None:
    import pytest

    from dataforge_workbench.studio.colab import _format_colab_operation_error
    from dataforge_workbench.studio.models import StudioError

    err_msg = _format_colab_operation_error(
        {
            "code": 9,
            "message": "CreateAssignment: generic::resource_exhausted",
            "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "NO_RUNTIMES"}],
        }
    )
    assert "code 9" in err_msg
    assert "reason=NO_RUNTIMES" in err_msg
    assert "generic::resource_exhausted" in err_msg

    attempts: list[dict[str, str]] = []

    def fallback_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        if "/runtimes?requestId=" in url and method == "POST":
            assert body is not None
            spec = json.loads(body.decode("utf-8"))["runtimeSpec"]
            attempts.append(spec)
            if spec["accelerator"] == "T4":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "error": {
                                "code": 9,
                                "message": "CreateAssignment: generic::resource_exhausted",
                                "details": [{"reason": "NO_RUNTIMES"}],
                            },
                        }
                    ).encode(),
                )
            return (
                200,
                {},
                json.dumps(
                    {
                        "done": True,
                        "response": {
                            "name": "projects/p/locations/us/runtimes/rt-l4",
                            "connectionInfo": {
                                "url": "https://rt-l4.prod.colab.dev",
                                "token": "proxy-l4",
                            },
                        },
                    }
                ).encode(),
            )
        raise AssertionError(f"Unexpected call: {method} {url}")

    client = ColabApiClient("tok", transport=fallback_transport)
    rt = client.create_runtime(
        to_colab_runtime_key("gpu_t4"),
        poll_interval_s=0,
        max_retries=1,
        fallback_specs=[to_colab_runtime_key("gpu_t4_highmem"), to_colab_runtime_key("gpu_l4")],
    )
    assert rt["name"] == "projects/p/locations/us/runtimes/rt-l4"
    assert rt["_resolved_spec_id"] == "gpu_l4"
    assert [spec["accelerator"] for spec in attempts] == ["T4", "T4", "T4", "L4"]

    with pytest.raises(StudioError, match="reason=NO_RUNTIMES"):
        client.create_runtime(to_colab_runtime_key("gpu_t4"), poll_interval_s=0, max_retries=0)


def test_upload_file_to_jupyter_chunks_large_files_and_keeps_small_single_put() -> None:
    puts: list[dict[str, object]] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        assert method == "PUT"
        assert "/api/contents/" in url
        assert body is not None
        puts.append(json.loads(body.decode("utf-8")))
        return 201, {}, b"{}"

    client = ColabApiClient("tok", transport=transport)
    conn = {"url": "https://rt-up.prod.colab.dev", "token": "proxy-tok"}

    small = b"hello-small-payload"
    client.upload_file_to_jupyter(conn, "content/small.txt", small)
    assert len(puts) == 1
    assert "chunk" not in puts[0]
    assert base64.b64decode(str(puts[0]["content"])) == small

    puts.clear()
    large = os.urandom(7 * 1024 * 1024 + 17)
    client.upload_file_to_jupyter(conn, "content/large_adapter.zip", large)
    assert [p.get("chunk") for p in puts] == [1, 2, -1]
    reassembled = b"".join(base64.b64decode(str(p["content"])) for p in puts)
    assert reassembled == large


def test_consume_dataforge_event_lines_and_live_ws_callback() -> None:
    buf, ev1 = consume_dataforge_event_lines("", 'log noise\nDATAFORGE_EVENT:{"stage":"train_st')
    assert ev1 == []
    assert buf == 'DATAFORGE_EVENT:{"stage":"train_st'

    buf, ev2 = consume_dataforge_event_lines(buf, 'ep","step":2,"loss":1.25}\nDATAFORGE_EVENT:{bad_json}\n')
    assert ev2 == [{"stage": "train_step", "step": 2, "loss": 1.25}]
    assert buf == ""

    buf, ev3 = consume_dataforge_event_lines("", 'DATAFORGE_EVENT:{"stage":"done"}', flush=True)
    assert buf == ""
    assert ev3 == [{"stage": "done"}]

    streamed: list[dict[str, object]] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        if method == "PUT" and "/api/contents/" in url:
            return 201, {}, b"{}"
        if method == "POST" and "/api/sessions" in url:
            return 201, {}, json.dumps({"id": "sess-1", "kernel": {"id": "kern-1"}}).encode()
        return 404, {}, b"{}"

    def ws_executor(base_url: str, kernel_id: str, session_id: str, j_headers: dict[str, str], code: str):
        assert kernel_id == "kern-1"
        return {
            "status": "ok",
            "stdout": 'DATAFORGE_EVENT:{"stage":"train_step","step":1,"loss":1.5}\n',
        }

    client = ColabApiClient("tok", transport=transport, ws_executor=ws_executor)
    resp = client.execute_code_on_jupyter(
        {"url": "https://rt.prod.colab.dev", "token": "ptok"},
        "print(1)",
        on_event=lambda item: streamed.append(dict(item)),
    )
    assert resp["status"] == "ok"
    assert streamed == [{"stage": "train_step", "step": 1, "loss": 1.5}]


def test_post_token_form_propagates_google_error_details() -> None:
    def failing_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        return (
            400,
            {},
            json.dumps(
                {
                    "error": "invalid_grant",
                    "error_description": "Token has been expired or revoked.",
                    "access_token": "should-never-appear",
                }
            ).encode(),
        )

    with pytest.raises(StudioError) as exc_info:
        _post_token_form({"grant_type": "refresh_token"}, transport=failing_transport)
    msg = str(exc_info.value)
    assert "HTTP 400 (invalid_grant: Token has been expired or revoked.)" in msg
    assert "should-never-appear" not in msg

    def plain_500_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        return 502, {}, b"<html>Bad Gateway</html>"

    with pytest.raises(StudioError) as exc_info2:
        _post_token_form({"grant_type": "refresh_token"}, transport=plain_500_transport)
    assert exc_info2.value.code == "DF099"
    assert str(exc_info2.value) == "Google OAuth token endpoint returned HTTP 502"


def test_extract_jupyter_ws_result_captures_execute_result_and_ansi_errors() -> None:
    res = extract_jupyter_ws_result(
        [
            {"parent_header": {"msg_id": "m2"}, "msg_type": "stream", "content": {"name": "stderr", "text": "warn line\n"}},
            {"parent_header": {"msg_id": "m2"}, "msg_type": "execute_result", "content": {"data": {"text/plain": "42"}}},
            {
                "parent_header": {"msg_id": "m2"},
                "msg_type": "error",
                "content": {
                    "ename": "ZeroDivisionError",
                    "evalue": "division by zero",
                    "traceback": ["\x1b[0;31mZeroDivisionError\x1b[0m: division by zero"],
                },
            },
            {"parent_header": {"msg_id": "m2"}, "msg_type": "execute_reply", "content": {"status": "error"}},
        ],
        msg_id="m2",
    )
    assert res["status"] == "error"
    assert res["stdout"] == "42\n"
    assert res["error"] == "ZeroDivisionError: division by zero"
    assert "warn line" in res["stderr"]
    assert "ZeroDivisionError: division by zero" in res["stderr"]
    assert "\x1b[" not in res["stderr"]


def test_real_loopback_oauth_http_server_round_trip(tmp_path: Path) -> None:
    ws = tmp_path / "ws_real_oauth"
    ws.mkdir()
    callback_status: dict[str, object] = {}
    cb_threads: list[threading.Thread] = []

    def trigger_browser_callback(auth_url: str) -> None:
        def _worker() -> None:
            parsed = urlparse(auth_url)
            qs = parse_qs(parsed.query)
            redirect_uri = qs["redirect_uri"][0]
            state = qs["state"][0]
            hit_url = f"{redirect_uri}?{urlencode({'code': 'real-loopback-code', 'state': state})}"
            with urlopen(hit_url, timeout=5) as resp:
                callback_status["status"] = resp.status
                callback_status["body"] = resp.read().decode("utf-8")

        t = threading.Thread(target=_worker, daemon=True)
        cb_threads.append(t)
        t.start()

    def token_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        return (
            200,
            {},
            json.dumps(
                {
                    "access_token": "ya29.real-loopback",
                    "refresh_token": "1//real-refresh",
                    "expires_in": 3600,
                    "scope": COLAB_SCOPE_FULL,
                }
            ).encode(),
        )

    status = run_loopback_oauth_login(
        workspace=ws,
        client_id="real-loopback-client.apps.googleusercontent.com",
        open_browser=False,
        timeout_s=5,
        transport=token_transport,
        on_authorize_url=trigger_browser_callback,
    )
    for t in cb_threads:
        t.join(timeout=5)
    assert callback_status["status"] == 200
    assert "DataForge Connected to Google Colab" in str(callback_status["body"])
    assert status["connected"] is True
    assert ColabTokenStore(ws).load_access_token() == "ya29.real-loopback"

    # Also verify state mismatch rejects over real HTTP loopback server
    mismatch_code: dict[str, int] = {}
    bad_threads: list[threading.Thread] = []

    def trigger_bad_state(auth_url: str) -> None:
        def _worker() -> None:
            redirect_uri = parse_qs(urlparse(auth_url).query)["redirect_uri"][0]
            try:
                urlopen(f"{redirect_uri}?code=x&state=tampered", timeout=5)
            except HTTPError as err:
                mismatch_code["status"] = err.code

        t = threading.Thread(target=_worker, daemon=True)
        bad_threads.append(t)
        t.start()

    with pytest.raises(StudioError, match="OAuth state mismatch"):
        run_loopback_oauth_login(
            workspace=ws,
            client_id="real-loopback-client.apps.googleusercontent.com",
            open_browser=False,
            timeout_s=5,
            transport=token_transport,
            on_authorize_url=trigger_bad_state,
        )
    for t in bad_threads:
        t.join(timeout=5)
    assert mismatch_code["status"] == 400


def _server_ws_text_frame(payload: bytes) -> bytes:
    header = bytearray([0x81])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


def test_real_tls_websocket_jupyter_round_trip(tmp_path: Path) -> None:
    openssl_bin = shutil.which("openssl")
    if not openssl_bin:
        pytest.skip("openssl not available")

    cert_file = tmp_path / "cert.pem"
    key_file = tmp_path / "key.pem"
    subprocess.run(
        [
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_file),
            "-out",
            str(cert_file),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
        timeout=10,
    )

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
    client_ctx = ssl.create_default_context(cafile=str(cert_file))

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    srv_sock.settimeout(5)
    port = srv_sock.getsockname()[1]

    captured: dict[str, object] = {}

    def _ws_server() -> None:
        conn, _ = srv_sock.accept()
        with server_ctx.wrap_socket(conn, server_side=True) as tls:
            tls.settimeout(5)
            raw_hdr = b""
            while b"\r\n\r\n" not in raw_hdr:
                chunk = tls.recv(4096)
                if not chunk:
                    return
                raw_hdr += chunk
            head_raw, leftover = raw_hdr.split(b"\r\n\r\n", 1)
            head_text = head_raw.decode("latin-1")
            captured["headers"] = head_text
            ws_key = ""
            for line in head_text.splitlines()[1:]:
                if line.lower().startswith("sec-websocket-key:"):
                    ws_key = line.split(":", 1)[1].strip()
            accept = base64.b64encode(
                hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
            ).decode("ascii")
            tls.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("latin-1")
            )

            buf = bytearray(leftover)

            def read_exact(n: int) -> bytes:
                while len(buf) < n:
                    c = tls.recv(4096)
                    if not c:
                        raise EOFError()
                    buf.extend(c)
                out = bytes(buf[:n])
                del buf[:n]
                return out

            _fin, _op, req_bytes = decode_ws_frame(read_exact)
            req_msg = json.loads(req_bytes.decode("utf-8"))
            msg_id = req_msg["header"]["msg_id"]
            captured["code"] = req_msg["content"]["code"]

            messages = [
                {"parent_header": {"msg_id": msg_id}, "msg_type": "stream", "content": {"name": "stdout", "text": 'hello\nDATAFORGE_EVENT:{"stage":"real_ws"}\n'}},
                {"parent_header": {"msg_id": msg_id}, "msg_type": "stream", "content": {"name": "stderr", "text": "nonfatal warning\n"}},
                {"parent_header": {"msg_id": msg_id}, "msg_type": "execute_result", "content": {"data": {"text/plain": "'expr_val'"}}},
                {"parent_header": {"msg_id": msg_id}, "msg_type": "execute_reply", "content": {"status": "ok"}},
                {"parent_header": {"msg_id": msg_id}, "msg_type": "status", "content": {"execution_state": "idle"}},
            ]
            for ev in messages:
                tls.sendall(_server_ws_text_frame(json.dumps(ev).encode("utf-8")))

    t = threading.Thread(target=_ws_server, daemon=True)
    t.start()
    try:
        streamed: list[dict[str, object]] = []
        res = _execute_via_jupyter_ws(
            f"https://127.0.0.1:{port}",
            "kern-real",
            "sess-real",
            {"X-Colab-Runtime-Proxy-Token": "proxy-secret"},
            "print('hello')",
            timeout_s=15.0,
            on_event=lambda ev: streamed.append(dict(ev)),
            ssl_context=client_ctx,
        )
        t.join(timeout=5)
        assert not t.is_alive()
        assert f"Host: 127.0.0.1:{port}" in str(captured["headers"])
        assert "X-Colab-Runtime-Proxy-Token: proxy-secret" in str(captured["headers"])
        assert captured["code"] == "print('hello')"
        assert res["status"] == "ok"
        assert "hello\n" in res["stdout"]
        assert "'expr_val'\n" in res["stdout"]
        assert res["stderr"] == "nonfatal warning\n"
        assert res["events"] == [{"stage": "real_ws"}]
        assert streamed == [{"stage": "real_ws"}]
    finally:
        srv_sock.close()


def test_exec_scratchpad_colab_requires_connected_oauth_token(tmp_path: Path) -> None:
    from dataforge_workbench.studio.service import StudioService

    ws = tmp_path / "ws"
    ws.mkdir()
    service = StudioService(ws)
    with pytest.raises(StudioError) as exc_info:
        service.colab_exec_cell(code="print(1)", execution_mode="colab_api")
    assert exc_info.value.code == "DF618"
    assert "not connected" in exc_info.value.message.lower()


def test_download_file_to_path_chunked_range_streaming_and_sha256(tmp_path: Path) -> None:
    payload = os.urandom(5 * 1024 + 137)
    expected_sha = hashlib.sha256(payload).hexdigest()
    seen_ranges: list[str] = []
    chunk2_attempts = {"count": 0}

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        assert method == "GET"
        assert "/files/content/exports/model.gguf" in url
        assert headers.get("X-Colab-Runtime-Proxy-Token") == "proxy-tok"
        range_hdr = headers.get("Range")
        assert range_hdr is not None and range_hdr.startswith("bytes=")
        seen_ranges.append(range_hdr)
        start_s, end_s = range_hdr.removeprefix("bytes=").split("-", 1)
        start = int(start_s)
        if start == 1024 and chunk2_attempts["count"] == 0:
            chunk2_attempts["count"] += 1
            return 503, {}, b"transient unavailable"
        end = min(len(payload) - 1, int(end_s))
        slice_bytes = payload[start : end + 1]
        return (
            206,
            {"Content-Range": f"bytes {start}-{end}/{len(payload)}"},
            slice_bytes,
        )

    client = ColabApiClient("tok", transport=transport)
    conn = {"url": "https://rt-dl.prod.colab.dev", "token": "proxy-tok"}
    dest = tmp_path / "out" / "model.gguf"
    progress_events: list[dict[str, object]] = []

    info = client.download_file_to_path(
        conn,
        "content/exports/model.gguf",
        dest,
        chunk_size=1024,
        expected_sha256=f"sha256:{expected_sha.upper()}",
        expected_size_bytes=len(payload),
        on_progress=progress_events.append,
        max_chunk_retries=2,
        retry_backoff_s=0.0,
    )

    assert info["path"] == str(dest)
    assert info["size_bytes"] == len(payload)
    assert info["sha256"] == expected_sha
    assert info["sha256_verified"] is True
    assert info["chunks"] == 6
    assert info["transfer_mode"] == "chunked_stream"
    assert dest.read_bytes() == payload
    assert [p for p in dest.parent.iterdir() if p.name.startswith(".")] == []
    assert seen_ranges[0] == "bytes=0-1023"
    assert chunk2_attempts["count"] == 1
    assert len(progress_events) == 6
    downloaded_seq = [int(ev["bytes_downloaded"]) for ev in progress_events]
    assert downloaded_seq == sorted(downloaded_seq)
    assert progress_events[-1]["complete"] is True
    assert progress_events[-1]["percent"] == 100.0


def test_download_file_to_path_detects_corrupted_chunk_and_cleans_temp(tmp_path: Path) -> None:
    payload = b"A" * 4096
    expected_sha = hashlib.sha256(payload).hexdigest()

    def corrupt_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        start_s, end_s = headers["Range"].removeprefix("bytes=").split("-", 1)
        start = int(start_s)
        end = min(len(payload) - 1, int(end_s))
        chunk = bytearray(payload[start : end + 1])
        if start == 2048:
            chunk[17] ^= 0xFF
        return (
            206,
            {"Content-Range": f"bytes {start}-{end}/{len(payload)}"},
            bytes(chunk),
        )

    client = ColabApiClient("tok", transport=corrupt_transport)
    conn = {"url": "https://rt-dl.prod.colab.dev", "token": "proxy-tok"}
    dest = tmp_path / "corrupt.gguf"

    with pytest.raises(StudioError) as exc_info:
        client.download_file_to_path(
            conn,
            "content/corrupt.gguf",
            dest,
            chunk_size=1024,
            expected_sha256=expected_sha,
            retry_backoff_s=0.0,
        )
    assert exc_info.value.code == "DF617"
    assert "sha-256 mismatch" in exc_info.value.message.lower()
    assert not dest.exists()
    assert list(tmp_path.iterdir()) == []

    def truncated_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        return (
            206,
            {"Content-Range": "bytes 0-1023/2048"},
            b"X" * 512,
        )

    trunc_client = ColabApiClient("tok", transport=truncated_transport)
    dest_trunc = tmp_path / "truncated.gguf"
    with pytest.raises(StudioError) as trunc_exc:
        trunc_client.download_file_to_path(conn, "content/trunc.gguf", dest_trunc, chunk_size=1024)
    assert trunc_exc.value.code == "DF617"
    assert "truncated" in trunc_exc.value.message.lower()
    assert not dest_trunc.exists()
    assert list(tmp_path.iterdir()) == []


def test_download_file_to_path_default_urllib_streams_bounded_chunks_and_enforces_https(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = (b"0123456789abcdef" * ((3 * _JUPYTER_STREAM_READ_BYTES) // 16)) + b"END"
    expected_sha = hashlib.sha256(payload).hexdigest()
    read_sizes: list[int] = []
    stream_state = {"closed": False}

    class _BoundedStream(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            assert size is not None and 0 < size <= _JUPYTER_STREAM_READ_BYTES
            read_sizes.append(size)
            return super().read(size)

        def close(self) -> None:
            stream_state["closed"] = True
            super().close()

    class _FakeResponse:
        def __init__(self, raw: bytes) -> None:
            self.status = 200
            self.headers = {"Content-Length": str(len(raw))}
            self._stream = _BoundedStream(raw)

        def read(self, size: int | None = -1) -> bytes:
            return self._stream.read(size)

        def close(self) -> None:
            self._stream.close()

    def fake_urlopen(req, timeout=120.0):
        assert req.full_url.startswith("https://rt-stream.prod.colab.dev/files/")
        return _FakeResponse(payload)

    monkeypatch.setattr(colab_mod, "_open_https", fake_urlopen)
    client = ColabApiClient("tok")
    dest = tmp_path / "streamed.gguf"
    progress_events: list[dict[str, object]] = []

    info = client.download_file_to_path(
        {"url": "https://rt-stream.prod.colab.dev", "token": "proxy-tok"},
        "content/streamed.gguf",
        dest,
        chunk_size=2 * _JUPYTER_STREAM_READ_BYTES,
        expected_sha256=expected_sha,
        on_progress=progress_events.append,
    )

    assert info["transfer_mode"] == "http_stream"
    assert info["sha256_verified"] is True
    assert info["size_bytes"] == len(payload)
    assert stream_state["closed"] is True
    assert len(read_sizes) >= 4
    assert all(0 < sz <= _JUPYTER_STREAM_READ_BYTES for sz in read_sizes)
    assert dest.read_bytes() == payload
    assert progress_events[-1]["complete"] is True

    with pytest.raises(StudioError) as https_exc:
        client.download_file_to_path(
            {"url": "http://127.0.0.1:8888", "token": "t"},
            "model.gguf",
            tmp_path / "bad_scheme.gguf",
        )
    assert https_exc.value.code == "DF618"


def test_download_file_to_path_contents_fallback_and_large_streaming_unavailable(tmp_path: Path) -> None:
    payload = b"small-fallback-artifact"
    contents_hits = {"count": 0}

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        if "/files/" in url:
            return 404, {}, b"not found"
        if "/api/contents/" in url:
            contents_hits["count"] += 1
            return (
                200,
                {},
                json.dumps({"format": "base64", "content": base64.b64encode(payload).decode("ascii")}).encode(),
            )
        return 404, {}, b"{}"

    client = ColabApiClient("tok", transport=transport)
    conn = {"url": "https://rt-fb.prod.colab.dev", "token": "proxy-tok"}
    dest_small = tmp_path / "small.bin"
    info = client.download_file_to_path(
        conn,
        "content/small.bin",
        dest_small,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        allow_contents_fallback=True,
    )
    assert info["transfer_mode"] == "jupyter_contents"
    assert info["sha256_verified"] is True
    assert dest_small.read_bytes() == payload
    assert contents_hits["count"] == 1

    contents_hits["count"] = 0
    dest_large = tmp_path / "large.gguf"
    with pytest.raises(ColabStreamingUnavailableError):
        client.download_file_to_path(
            conn,
            "content/large.gguf",
            dest_large,
            allow_contents_fallback=False,
        )
    assert contents_hits["count"] == 0
    assert not dest_large.exists()




@pytest.mark.parametrize(
    ("messages", "ending", "succeeds"),
    [
        ([], "close", False),
        (["reply"], "close", False),
        (["idle"], "close", False),
        (["idle", "other_reply"], "close", False),
        (["reply", "other_idle"], "close", False),
        (["idle"], "timeout", False),
        (["reply"], "timeout", False),
        (["aborted_reply", "idle"], "close", False),
        (["error_reply", "idle"], "close", False),
        (["missing_reply", "idle"], "close", False),
        (["reply", "idle"], "close", True),
        (["idle", "reply"], "close", True),
    ],
)
def test_websocket_success_requires_matching_reply_and_idle(messages, ending, succeeds, monkeypatch):
    from types import SimpleNamespace
    from dataforge_workbench.studio import colab

    class FakeSocket:
        def __init__(self):
            self.incoming = bytearray()

        def settimeout(self, timeout):
            pass

        def sendall(self, data):
            if data.startswith(b"GET "):
                key = next(line.split(b": ", 1)[1] for line in data.split(b"\r\n") if line.startswith(b"Sec-WebSocket-Key:"))
                accept = base64.b64encode(hashlib.sha1(key + colab._WS_MAGIC_GUID.encode()).digest())
                self.incoming.extend(b"HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: " + accept + b"\r\n\r\n")
            elif data[0] & 0x0F == 0x1:
                for message in messages:
                    other = message.startswith("other_")
                    reply = message.endswith("reply")
                    status = "aborted" if message == "aborted_reply" else "error" if message == "error_reply" else "ok"
                    event = {
                        "parent_header": {"msg_id": "other" if other else "execution"},
                        "msg_type": "execute_reply" if reply else "status",
                        "content": ({} if message == "missing_reply" else {"status": status}) if reply else {"execution_state": "idle"},
                    }
                    self.incoming.extend(_server_ws_text_frame(json.dumps(event).encode()))
                if ending == "close":
                    self.incoming.extend(b"\x88\x00")

        def recv(self, size):
            if not self.incoming:
                raise TimeoutError("read timed out")
            data = bytes(self.incoming[:size])
            del self.incoming[:size]
            return data

        def close(self):
            pass

    sock = FakeSocket()
    ticks = iter(range(100))
    monkeypatch.setattr(colab.time, "time", lambda: next(ticks))
    monkeypatch.setattr(colab.uuid, "uuid4", lambda: SimpleNamespace(hex="execution"))
    monkeypatch.setattr(colab.socket, "create_connection", lambda *args, **kwargs: sock)
    context = SimpleNamespace(wrap_socket=lambda *args, **kwargs: sock)
    execute = lambda: _execute_via_jupyter_ws("https://runtime.example", "kernel", "session", {}, "pass", timeout_s=5, ssl_context=context)
    if succeeds:
        assert execute()["status"] == "ok"
    else:
        with pytest.raises(StudioError) as error:
            execute()
        assert error.value.code == "DF099"
