"""RFC 8252 loopback OAuth 2.0 PKCE client for Kaggle API access (pure stdlib)."""

from __future__ import annotations

import json
import os
import secrets
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from dataforge_workbench.security.secrets import SECRET_KAGGLE_CREDENTIALS, WorkspaceSecretVault

from .colab import (
    _handle_oauth_callback_path,
    _open_browser_url,
    generate_pkce_pair,
    redact_colab_sensitive_text,
)
from .models import StudioError

KAGGLE_OAUTH_AUTH_URL = "https://www.kaggle.com/api/v1/oauth2/authorize"
KAGGLE_OAUTH_TOKEN_URL = "https://www.kaggle.com/api/v1/oauth2/token"

HttpTransport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, dict[str, str], bytes]]


def global_kaggle_oauth_client_path() -> Path:
    """Return user-level Kaggle OAuth client JSON path (overrideable via env)."""
    override = os.environ.get("DATAFORGE_GLOBAL_KAGGLE_OAUTH_CLIENT", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".dataforge" / "kaggle_oauth_client.json"


def load_kaggle_cli_bearer_token(path: str | Path | None = None) -> str | None:
    """Read an existing bearer token saved by `kaggle auth login`, if present."""
    target = Path(path) if path is not None else (Path.home() / ".kaggle" / "credentials.json")
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, Mapping):
        return None
    for key in ("access_token", "token", "bearer_token"):
        val = str(raw.get(key) or "").strip()
        if val and not any(ch.isspace() or ord(ch) < 32 for ch in val):
            return val
    return None


def build_kaggle_oauth_authorize_url(
    *,
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    state: str,
    scope: str = "",
) -> str:
    """Build a Kaggle OAuth 2.0 PKCE authorization URL that always re-prompts on retry."""
    clean_client = client_id.strip()
    if not clean_client:
        raise StudioError("DF618", "Kaggle OAuth client_id is required")
    params: dict[str, str] = {
        "client_id": clean_client,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
        "prompt": "consent",
    }
    if scope.strip():
        params["scope"] = scope.strip()
    return f"{KAGGLE_OAUTH_AUTH_URL}?{urllib.parse.urlencode(params)}"


def _default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed HTTPS Kaggle endpoint
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), dict(exc.headers.items()), exc.read()


def exchange_kaggle_oauth_code(
    *,
    client_id: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Exchange an authorization code for a Kaggle OAuth access token."""
    form = urllib.parse.urlencode(
        {
            "grant_type": "authorization_code",
            "client_id": client_id.strip(),
            "code": code.strip(),
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        }
    ).encode("utf-8")
    send = transport or _default_transport
    status, _headers, raw_body = send(
        "POST",
        KAGGLE_OAUTH_TOKEN_URL,
        {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        form,
    )
    if not 200 <= status < 300:
        raise StudioError("DF099", f"Kaggle OAuth token endpoint returned HTTP {status}")
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StudioError("DF617", "Invalid JSON returned by Kaggle OAuth token endpoint") from exc
    if not isinstance(payload, Mapping) or not str(payload.get("access_token") or "").strip():
        raise StudioError("DF618", "Kaggle OAuth response missing access_token")
    return dict(payload)


def resolve_kaggle_oauth_client_id(client_id: str = "") -> str:
    """Resolve Kaggle OAuth client_id from arg, env var, or global config file."""
    direct = client_id.strip()
    if direct:
        return direct
    env_id = os.environ.get("DATAFORGE_KAGGLE_OAUTH_CLIENT_ID", "").strip()
    if env_id:
        return env_id
    gpath = global_kaggle_oauth_client_path()
    if gpath.is_file():
        try:
            raw = json.loads(gpath.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                found = str(raw.get("client_id") or "").strip()
                if found:
                    return found
        except (OSError, json.JSONDecodeError):
            pass
    return ""


def run_kaggle_loopback_oauth_login(
    *,
    workspace: str | Path,
    client_id: str = "",
    open_browser: bool = True,
    timeout_s: int = 180,
    scope: str = "",
    transport: HttpTransport | None = None,
    on_authorize_url: Callable[[str], None] | None = None,
    server_factory: Callable[[tuple[str, int], type[BaseHTTPRequestHandler]], Any] | None = None,
) -> dict[str, Any]:
    """Run RFC 8252 loopback OAuth 2.0 PKCE login for Kaggle and store bearer token in Vault.

    Does not persist anything if the user cancels or denies authorization, so retrying
    always opens a fresh consent prompt.
    """
    resolved_id = resolve_kaggle_oauth_client_id(client_id)
    if not resolved_id:
        cli_token = load_kaggle_cli_bearer_token()
        if cli_token:
            vault = WorkspaceSecretVault(Path(workspace))
            vault.set_json(SECRET_KAGGLE_CREDENTIALS, {"auth_type": "bearer", "token": cli_token})
            return {"connected": True, "source": "kaggle_cli_credentials", "client_id": ""}
        raise StudioError(
            "DF618",
            "Kaggle OAuth client_id not configured. Run `kaggle auth login` or set DATAFORGE_KAGGLE_OAUTH_CLIENT_ID.",
        )

    verifier, challenge = generate_pkce_pair()
    expected_state = secrets.token_urlsafe(24)
    done_event = threading.Event()
    result_box: dict[str, str | None] = {"code": None, "error": None}

    class _CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_GET(self) -> None:
            status_code, body, got_code, err_msg = _handle_oauth_callback_path(
                self.path,
                expected_state=expected_state,
            )
            self.send_response(status_code)
            if status_code == 204:
                self.end_headers()
                return
            result_box["code"] = got_code
            result_box["error"] = err_msg
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            done_event.set()

    make_server = server_factory or HTTPServer
    server = make_server(("127.0.0.1", 0), _CallbackHandler)
    port = int(server.server_address[1])
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    auth_url = build_kaggle_oauth_authorize_url(
        client_id=resolved_id,
        redirect_uri=redirect_uri,
        code_challenge=challenge,
        state=expected_state,
        scope=scope,
    )
    server_thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
    )
    server_thread.start()
    try:
        if on_authorize_url is not None:
            on_authorize_url(auth_url)
        if open_browser:
            _open_browser_url(auth_url)
        if not done_event.wait(timeout=max(1, int(timeout_s))):
            raise StudioError("DF099", "Timed out waiting for Kaggle OAuth browser callback")
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    if result_box["error"]:
        raise StudioError("DF618", redact_colab_sensitive_text(result_box["error"]))
    code = result_box["code"]
    if not code:
        raise StudioError("DF618", "Kaggle OAuth callback missing authorization code")

    token_data = exchange_kaggle_oauth_code(
        client_id=resolved_id,
        code=code,
        redirect_uri=redirect_uri,
        code_verifier=verifier,
        transport=transport,
    )
    access_token = str(token_data["access_token"]).strip()
    vault = WorkspaceSecretVault(Path(workspace))
    vault.set_json(SECRET_KAGGLE_CREDENTIALS, {"auth_type": "bearer", "token": access_token})
    return {"connected": True, "source": "oauth_pkce", "client_id": resolved_id}
