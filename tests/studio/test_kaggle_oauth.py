"""Unit tests for Kaggle OAuth 2.0 PKCE loopback login helper."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from dataforge_workbench.security.secrets import SECRET_KAGGLE_CREDENTIALS, WorkspaceSecretVault
from dataforge_workbench.studio.kaggle_oauth import (
    KAGGLE_OAUTH_AUTH_URL,
    build_kaggle_oauth_authorize_url,
    exchange_kaggle_oauth_code,
    load_kaggle_cli_bearer_token,
    run_kaggle_loopback_oauth_login,
)
from dataforge_workbench.studio.models import StudioError


def test_build_kaggle_oauth_authorize_url_forces_consent_and_pkce() -> None:
    url = build_kaggle_oauth_authorize_url(
        client_id="kg-client-1",
        redirect_uri="http://127.0.0.1:41234/callback",
        code_challenge="chal-abc",
        state="st-123",
    )
    assert url.startswith(KAGGLE_OAUTH_AUTH_URL + "?")
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert qs["client_id"] == ["kg-client-1"]
    assert qs["response_type"] == ["code"]
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["prompt"] == ["consent"]
    assert qs["state"] == ["st-123"]


def test_load_kaggle_cli_bearer_token(tmp_path: Path) -> None:
    creds = tmp_path / "credentials.json"
    creds.write_text(json.dumps({"access_token": "KGAT_synth_token_123"}), encoding="utf-8")
    assert load_kaggle_cli_bearer_token(creds) == "KGAT_synth_token_123"


def test_exchange_kaggle_oauth_code_success() -> None:
    def fake_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        assert method == "POST"
        return 200, {}, json.dumps({"access_token": "KGAT_synth_exchanged"}).encode("utf-8")

    out = exchange_kaggle_oauth_code(
        client_id="kg-client-1",
        code="code-1",
        redirect_uri="http://127.0.0.1:9999/callback",
        code_verifier="ver-1",
        transport=fake_transport,
    )
    assert out["access_token"] == "KGAT_synth_exchanged"


def test_run_kaggle_loopback_oauth_login_denied_leaves_vault_clean(tmp_path: Path) -> None:
    def on_auth(auth_url: str) -> None:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(auth_url).query)
        redirect = qs["redirect_uri"][0]
        state = qs["state"][0]
        cb = f"{redirect}?error=access_denied&state={urllib.parse.quote(state)}"
        try:
            urllib.request.urlopen(cb, timeout=5).read()
        except Exception:
            pass

    with pytest.raises(StudioError) as exc:
        run_kaggle_loopback_oauth_login(
            workspace=tmp_path,
            client_id="kg-client-1",
            open_browser=False,
            timeout_s=5,
            on_authorize_url=on_auth,
        )
    assert exc.value.code == "DF618"
    assert not WorkspaceSecretVault(tmp_path).has_secret(SECRET_KAGGLE_CREDENTIALS)


def test_run_kaggle_loopback_oauth_login_success_stores_bearer(tmp_path: Path) -> None:
    def fake_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        return 200, {}, json.dumps({"access_token": "KGAT_synth_ok"}).encode("utf-8")

    def on_auth(auth_url: str) -> None:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(auth_url).query)
        redirect = qs["redirect_uri"][0]
        state = qs["state"][0]
        cb = f"{redirect}?code=authcode99&state={urllib.parse.quote(state)}"
        urllib.request.urlopen(cb, timeout=5).read()

    res = run_kaggle_loopback_oauth_login(
        workspace=tmp_path,
        client_id="kg-client-1",
        open_browser=False,
        timeout_s=5,
        transport=fake_transport,
        on_authorize_url=on_auth,
    )
    assert res["connected"] is True
    assert res["source"] == "oauth_pkce"
    stored = WorkspaceSecretVault(tmp_path).get_json(SECRET_KAGGLE_CREDENTIALS)
    assert stored == {"auth_type": "bearer", "token": "KGAT_synth_ok"}
