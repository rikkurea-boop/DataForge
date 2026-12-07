import io
from types import SimpleNamespace
from urllib.request import Request

import pytest

from dataforge_workbench.studio import colab
from dataforge_workbench.studio.models import StudioError


@pytest.mark.parametrize("target", ["https://other.example/file", "https://runtime.example:8443/file", "https://runtime.example:0/file"])
def test_colab_redirect_strips_all_credentials_on_origin_change(target):
    req = Request("https://runtime.example/file", headers={
        "Authorization": "Bearer fixture", "Cookie": "fixture", "X-Colab-Runtime-Proxy-Token": "fixture",
        "Proxy-Authorization": "fixture", "Range": "bytes=0-10",
    })
    req.add_unredirected_header("X-Other-Secret", "fixture")
    redirected = colab._ColabRedirectHandler().redirect_request(req, io.BytesIO(), 302, "Found", {}, target)
    assert {key.lower(): value for key, value in redirected.header_items()} == {"range": "bytes=0-10"}


@pytest.mark.parametrize("target", ["http://runtime.example/file", "https://user:password@runtime.example/file"])
def test_colab_redirect_rejects_downgrade_and_url_credentials(target):
    with pytest.raises(StudioError, match="insecure"):
        colab._ColabRedirectHandler().redirect_request(
            Request("https://runtime.example/file"), io.BytesIO(), 302, "Found", {}, target,
        )


def test_colab_redirect_preserves_auth_only_within_same_origin():
    req = Request("https://runtime.example/file", headers={"Authorization": "Bearer fixture"})
    redirected = colab._ColabRedirectHandler().redirect_request(
        req, io.BytesIO(), 302, "Found", {}, "https://runtime.example:443/other",
    )
    assert redirected.get_header("Authorization") == "Bearer fixture"


def test_colab_transport_and_stream_both_use_safe_redirect_handler(monkeypatch):
    handlers = []

    class Response(io.BytesIO):
        status = 200
        headers = {}

    def opener(handler):
        handlers.append(handler)
        return SimpleNamespace(open=lambda *a, **kw: Response(b"{}"))

    monkeypatch.setattr(colab, "build_opener", opener)
    assert colab._urllib_transport("GET", "https://runtime.example", {}, None)[0] == 200
    status, _, stream = colab._urllib_open_stream("https://runtime.example", {})
    stream.close()
    assert status == 200
    assert len(handlers) == 2
    assert all(isinstance(handler, colab._ColabRedirectHandler) for handler in handlers)


@pytest.mark.parametrize("failed_before_execution", [False, True])
def test_jupyter_error_classifies_only_pre_execution_failures(failed_before_execution):
    def transport(method, url, headers, body):
        if method == "PUT":
            if failed_before_execution:
                raise StudioError("DF099", "upload failed")
            return 201, {}, b"{}"
        if url.endswith("/api/sessions"):
            return 201, {}, b'{"id":"session","kernel":{"id":"kernel"}}'
        raise StudioError("DF099", "execution response lost")

    client = colab.ColabApiClient("fixture", transport=transport)
    with pytest.raises(StudioError) as exc:
        client.execute_code_on_jupyter({"url": "https://runtime.example"}, "side_effect()")
    assert isinstance(exc.value, colab.ColabExecutionNotStartedError) is failed_before_execution
