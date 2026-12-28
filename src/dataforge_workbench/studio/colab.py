"""Official Google Colab API (v1beta) + OAuth 2.0 PKCE client for Data-Forge Studio."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dataforge_workbench.security.secrets import (
    SECRET_COLAB_TOKEN,
    WorkspaceSecretVault,
    redact_secret_text,
    secure_wipe_file,
)

from .models import StudioError, normalize_colab_fallback_order
from .telemetry import consume_dataforge_event_lines, parse_dataforge_events

COLAB_API_BASE = "https://colaboratory.googleapis.com/v1beta"
COLAB_SCOPE_FULL = "https://www.googleapis.com/auth/colaboratory"
COLAB_SCOPE_READONLY = "https://www.googleapis.com/auth/colaboratory.readonly"
GOOGLE_OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"

HttpTransport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, dict[str, str], bytes]]

_KNOWN_VRAM_GB: dict[str, int] = {
    "T4": 16,
    "L4": 24,
    "A100": 40,
    "H100": 80,
    "NONE": 0,
}

_LEGACY_TO_V1BETA_KEY: dict[str, dict[str, str]] = {
    "gpu_t4": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
    "gpu_t4_highmem": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"},
    "gpu_l4": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
    "gpu_g4": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
    "gpu_a100": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
    "gpu_a100_highmem": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
    "gpu_h100": {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"},
    "tpu_v5e1": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
    "tpu_v6e1": {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"},
    "cpu_standard": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
    "cpu_highmem": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_HIGHMEM"},
}

GPU_FALLBACK_ORDER: tuple[str, ...] = ("gpu_t4", "gpu_t4_highmem", "gpu_l4", "gpu_g4")
_JUPYTER_UPLOAD_CHUNK_BYTES = 3 * 1024 * 1024
JUPYTER_DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
_JUPYTER_STREAM_READ_BYTES = 1024 * 1024
_TRANSIENT_DOWNLOAD_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_CONTENT_RANGE_UNSAT_RE = re.compile(r"^bytes\s+\*/(\d+)$", re.IGNORECASE)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ColabStreamingUnavailableError(StudioError):
    """Raised when Colab runtime `/files/` streaming is unavailable and contents fallback is unsafe."""

_TRANSIENT_RUNTIME_ERROR_MARKERS: tuple[str, ...] = (
    "NO_RUNTIMES",
    "RESOURCE_EXHAUSTED",
    "HTTP 429",
    "HTTP 503",
    "UNAVAILABLE",
)
_COLAB_DISCONNECT_MARKERS = (
    "PREEMPT",
    "DISCONNECT",
    "CONNECTION RESET",
    "CONNECTIONRESETERROR",
    "CONNECTION LOST",
    "LOST CONNECTION",
    "CONNECTION ABORTED",
    "BROKEN PIPE",
    "WEBSOCKET CLOSED",
    "ENDED BEFORE MATCHING REPLY AND IDLE STATE",
    "HTTP 502",
    "HTTP 503",
    "HTTP 504",
    "HTTP/1.1 503",
    "UNAVAILABLE",
)
_COLAB_TOKEN_RE = re.compile(
    r"""(?:ya29\.|1//|\bhf_|\bKGAT_|\bBearer[^\S\r\n]+)(?!\[REDACTED)[^\s"'&,;}\]]+""", re.IGNORECASE,
)
_BASIC_AUTH_RE = re.compile(r"""\bBasic[^\S\r\n]+([A-Za-z0-9+/]{4,}={0,2})(?=[\s"'&,;}\]]|$)""", re.IGNORECASE)
_AUTH_HEADER_RE = re.compile(
    r"""(\bauthorization[ \t]*[:=][ \t]*)(?:basic|bearer|token)[ \t]+[^\s"'&,;}\]]+""",
    re.IGNORECASE,
)
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN ((?:[A-Z0-9]+ )*PRIVATE KEY)-----.*?-----END \1-----",
    re.DOTALL,
)
_COLAB_SECRET_FIELDS = frozenset({
    "access_token", "refresh_token", "client_secret", "authorization",
    "x-colab-runtime-proxy-token", "api_key", "password", "hf_token",
    "kaggle_key", "kaggle_api_key", "kaggle_api_token", "kaggle_token",
    "x-kaggle-api-token",
})
_COLAB_SECRET_VALUE_RE = re.compile(
    r"(?P<label>(?:\b(?:" + "|".join(map(re.escape, sorted(_COLAB_SECRET_FIELDS))) + r""")\b(?:\\?["'])?\s*[:=]|[?&]token=)\s*)"""
    r"""(?P<value>\\".*?\\"|\\'.*?\\'|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\[REDACTED\]|[^\s"'&,;}\]]+)""",
    re.IGNORECASE,
)


def redact_colab_sensitive_text(text: str) -> str:
    """Remove credential values from Colab errors and telemetry."""
    def redact_field(match: re.Match[str]) -> str:
        value = match["value"]
        quote = value[:2] if value.startswith(('\\"', "\\'")) else value[:1]
        if quote not in ('"', "'", '\\"', "\\'"):
            quote = ""
        return f"{match['label']}{quote}[REDACTED]{quote}"

    def redact_basic(match: re.Match[str]) -> str:
        with contextlib.suppress(ValueError):
            credential = match[1]
            if b":" in base64.b64decode(credential + "=" * (-len(credential) % 4), validate=True):
                return "[REDACTED]"
        return match[0]

    def redact_unlabeled(value: str) -> str:
        return redact_secret_text(_COLAB_TOKEN_RE.sub("[REDACTED]", value))

    text = _PRIVATE_KEY_RE.sub("[REDACTED]", text)
    text = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", text)
    text = _BASIC_AUTH_RE.sub(redact_basic, text)
    parts = []
    start = 0
    for match in _COLAB_SECRET_VALUE_RE.finditer(text):
        parts.append(redact_unlabeled(text[start:match.start()]))
        parts.append(redact_field(match))
        start = match.end()
    parts.append(redact_unlabeled(text[start:]))
    return "".join(parts)


def _redact_colab_output(value: Any) -> Any:
    if isinstance(value, str):
        return redact_colab_sensitive_text(value)
    if isinstance(value, Mapping):
        cleaned = {}
        for key, item in value.items():
            if isinstance(key, str) and (
                key.lower() in _COLAB_SECRET_FIELDS or (key.lower() == "token" and isinstance(item, str))
            ):
                cleaned[key] = "[REDACTED]"
            else:
                safe_key = redact_colab_sensitive_text(key) if isinstance(key, str) else key
                cleaned[safe_key] = _redact_colab_output(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return type(value)(_redact_colab_output(item) for item in value)
    return value


def _is_transient_runtime_error(message: str) -> bool:
    upper = message.upper()
    return any(marker in upper for marker in _TRANSIENT_RUNTIME_ERROR_MARKERS)


def _is_runtime_disconnect(message: str) -> bool:
    upper = message.upper()
    return any(marker in upper for marker in _COLAB_DISCONNECT_MARKERS)


def _format_colab_operation_error(error: Any) -> str:
    """Format a Colab LRO error dict into concise text preserving code and reason."""
    if not isinstance(error, Mapping):
        return redact_colab_sensitive_text(f"Colab runtime creation failed: {error}")
    parts: list[str] = []
    if error.get("code") is not None:
        parts.append(f"code {error['code']}")
    if isinstance(error.get("status"), str) and error["status"]:
        parts.append(error["status"])
    reasons: list[str] = []
    details = error.get("details")
    if isinstance(details, Sequence) and not isinstance(details, (str, bytes)):
        for item in details:
            if isinstance(item, Mapping):
                reason = item.get("reason")
                if isinstance(reason, str) and reason.strip():
                    reasons.append(reason.strip())
    if reasons:
        parts.append(f"reason={','.join(dict.fromkeys(reasons))}")
    header = "Colab runtime creation failed"
    if parts:
        header += f" ({', '.join(parts)})"
    msg = str(error.get("message") or "").strip()
    return redact_colab_sensitive_text(f"{header}: {msg}" if msg else header)


def _extract_accelerator_token(value: str) -> str:
    clean = value.strip().upper()
    for prefix in ("NVIDIA_TESLA_", "NVIDIA_"):
        if clean.startswith(prefix):
            clean = clean.removeprefix(prefix)
    return "NONE" if clean in {"", "CPU", "NONE"} else clean


def _derive_spec_id(key: Mapping[str, str]) -> str:
    variant = str(key.get("variant") or "").upper()
    accel = str(key.get("accelerator") or "NONE").upper()
    shape = str(key.get("shape") or "SHAPE_STANDARD").upper()
    prefix = "tpu" if "TPU" in variant else "cpu" if accel == "NONE" or "CPU" in variant else "gpu"
    base = "standard" if accel == "NONE" else accel.lower()
    suffix = "_highmem" if shape == "SHAPE_HIGHMEM" and not (prefix == "gpu" and base == "a100_highmem") else ""
    if prefix == "cpu" and shape == "SHAPE_HIGHMEM":
        return "cpu_highmem"
    if prefix == "cpu":
        return "cpu_standard"
    return f"{prefix}_{base}{suffix}"


def to_colab_runtime_key(spec_or_id: str | Mapping[str, Any]) -> dict[str, str]:
    """Normalize a spec_id or partial spec dict into a Colab v1beta Key object."""
    if isinstance(spec_or_id, str):
        clean = spec_or_id.strip()
        if clean in _LEGACY_TO_V1BETA_KEY:
            return dict(_LEGACY_TO_V1BETA_KEY[clean])
        accel = _extract_accelerator_token(clean)
        variant = "VARIANT_CPU" if accel == "NONE" else ("VARIANT_TPU" if accel.startswith("V") else "VARIANT_GPU")
        return {"variant": variant, "accelerator": accel, "shape": "SHAPE_STANDARD"}

    raw_key = spec_or_id.get("key") if isinstance(spec_or_id.get("key"), Mapping) else spec_or_id
    if all(isinstance(raw_key.get(field), str) and raw_key[field].strip() for field in ("variant", "accelerator", "shape")):
        return {
            "variant": str(raw_key["variant"]).strip(),
            "accelerator": str(raw_key["accelerator"]).strip(),
            "shape": str(raw_key["shape"]).strip(),
        }
    spec_id = raw_key.get("spec_id")
    if isinstance(spec_id, str) and spec_id.strip() in _LEGACY_TO_V1BETA_KEY:
        return dict(_LEGACY_TO_V1BETA_KEY[spec_id.strip()])
    accel_raw = str(
        raw_key.get("accelerator")
        or raw_key.get("acceleratorType")
        or raw_key.get("accelerator_type")
        or "T4"
    )
    accel = _extract_accelerator_token(accel_raw)
    variant_raw = str(raw_key.get("variant") or "").upper()
    if variant_raw in {"VARIANT_CPU", "VARIANT_GPU", "VARIANT_TPU"}:
        variant = variant_raw
    else:
        variant = "VARIANT_CPU" if accel == "NONE" else ("VARIANT_TPU" if accel.startswith("V") else "VARIANT_GPU")
    shape_raw = str(raw_key.get("shape") or "").upper()
    if shape_raw in {"SHAPE_STANDARD", "SHAPE_HIGHMEM"}:
        shape = shape_raw
    elif "HIGHMEM" in variant_raw:
        shape = "SHAPE_HIGHMEM"
    else:
        shape = "SHAPE_STANDARD"
    return {"variant": variant, "accelerator": accel, "shape": shape}


def normalize_runtime_spec(
    raw: Mapping[str, Any],
    *,
    default_source: str = "live_api",
) -> dict[str, Any]:
    """Normalize a Colab v1beta RuntimeSpec (and cached/legacy dicts) for UI & callers."""
    key = to_colab_runtime_key(raw)
    spec_id = str(raw.get("spec_id") or _derive_spec_id(key))
    accel = key["accelerator"]
    accel_label = "CPU" if key["variant"] == "VARIANT_CPU" else f"{key['variant'].removeprefix('VARIANT_')} {accel}"
    out: dict[str, Any] = {
        **dict(raw),
        "spec_id": spec_id,
        "key": key,
        "variant": key["variant"],
        "accelerator_type": str(raw.get("accelerator_type") or raw.get("acceleratorType") or accel_label),
        "shape": key["shape"],
        "eligible": bool(raw.get("eligible", False)) if "key" in raw else bool(raw.get("eligible", True)),
        "source": default_source,
    }
    if "vram_gb" not in out and accel in _KNOWN_VRAM_GB:
        out["vram_gb"] = _KNOWN_VRAM_GB[accel]
    return out


def build_colab_fallback_candidates(
    requested_spec: str,
    *,
    fallback_order: Sequence[str] | None = None,
    eligible_specs: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    """Return the requested spec followed by one eligible spec per fallback GPU tier."""
    requested = to_colab_runtime_key(requested_spec)
    candidates = [_derive_spec_id(requested)]
    if requested["variant"] != "VARIANT_GPU":
        return candidates

    eligible_ids: set[str] | None = None
    if eligible_specs is not None:
        eligible_ids = set()
        for item in eligible_specs:
            spec = normalize_runtime_spec(item)
            if spec["eligible"]:
                eligible_ids.add(_derive_spec_id(spec["key"]))

    for accelerator in normalize_colab_fallback_order(fallback_order):
        if accelerator == requested["accelerator"]:
            continue
        for spec_id, key in _LEGACY_TO_V1BETA_KEY.items():
            if key["variant"] != "VARIANT_GPU" or key["accelerator"] != accelerator:
                continue
            if eligible_ids is None or spec_id in eligible_ids:
                candidates.append(spec_id)
                break
    return candidates


DEFAULT_COLAB_SPECS: tuple[dict[str, Any], ...] = (
    {
        "spec_id": "gpu_t4",
        "key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
        "accelerator_type": "NVIDIA_TESLA_T4",
        "variant": "VARIANT_GPU",
        "shape": "SHAPE_STANDARD",
        "vram_gb": 16,
        "recommended_for": "3B-7B QLoRA & Steering Extraction",
        "eligible": True,
        "source": "cached_catalog",
    },
    {
        "spec_id": "gpu_l4",
        "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
        "accelerator_type": "NVIDIA_L4",
        "variant": "VARIANT_GPU",
        "shape": "SHAPE_STANDARD",
        "vram_gb": 24,
        "recommended_for": "7B-14B LoRA & Multi-layer Steering",
        "eligible": True,
        "source": "cached_catalog",
    },
    {
        "spec_id": "gpu_a100",
        "key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
        "accelerator_type": "NVIDIA_A100_40GB",
        "variant": "VARIANT_GPU",
        "shape": "SHAPE_STANDARD",
        "vram_gb": 40,
        "recommended_for": "Fast SFT + Full Weight Orthogonalization",
        "eligible": True,
        "source": "cached_catalog",
    },
    {
        "spec_id": "gpu_h100",
        "key": {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"},
        "accelerator_type": "NVIDIA_H100_80GB",
        "variant": "VARIANT_GPU",
        "shape": "SHAPE_STANDARD",
        "vram_gb": 80,
        "recommended_for": "Large Open-Weight Models",
        "eligible": True,
        "source": "cached_catalog",
    },
    {
        "spec_id": "cpu_standard",
        "key": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
        "accelerator_type": "CPU",
        "variant": "VARIANT_CPU",
        "shape": "SHAPE_STANDARD",
        "vram_gb": 0,
        "recommended_for": "Dry-run Script & Data Prep Verification",
        "eligible": True,
        "source": "cached_catalog",
    },
)


def generate_pkce_pair() -> tuple[str, str]:
    """Generate an RFC 7636 (code_verifier, code_challenge) pair using S256."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_oauth_authorize_url(
    *,
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    state: str,
    readonly: bool = False,
) -> str:
    """Build a standard BYO-account Google OAuth 2.0 authorization URL."""
    clean_client = client_id.strip()
    if not clean_client:
        raise StudioError("DF618", "client_id is required to build Google OAuth URL")
    scope = COLAB_SCOPE_READONLY if readonly else COLAB_SCOPE_FULL
    params = {
        "client_id": clean_client,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": scope,
        "access_type": "offline",
        "prompt": "select_account consent",
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
    }
    return f"{GOOGLE_OAUTH_AUTH_URL}?{urlencode(params)}"


def load_google_desktop_client_json(path: str | Path) -> tuple[str, str]:
    """Load (client_id, client_secret) from a Google Cloud Desktop OAuth JSON file."""
    target = Path(path)
    if not target.is_file():
        raise StudioError("DF618", f"OAuth client JSON not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise StudioError("DF618", "Invalid Google OAuth client JSON file") from None
    if not isinstance(raw, Mapping):
        raise StudioError("DF618", "OAuth client JSON must be a JSON object")
    section = raw.get("installed") if isinstance(raw.get("installed"), Mapping) else raw
    client_id = section.get("client_id")
    if not isinstance(client_id, str) or not client_id.strip():
        raise StudioError("DF618", "OAuth client JSON missing 'installed.client_id'")
    client_secret = section.get("client_secret")
    secret_str = client_secret.strip() if isinstance(client_secret, str) else ""
    return client_id.strip(), secret_str


class ColabTokenStore:
    """Secret-safe OAuth token store backed by OS Keychain with 0o600 `.secrets/` fallback."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        vault: WorkspaceSecretVault | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.path = self.workspace / ".secrets" / "colab_token.json"
        self.vault = vault or WorkspaceSecretVault(self.workspace)

    def save_token(
        self,
        *,
        access_token: str,
        refresh_token: str | None = None,
        expires_in_seconds: int = 3600,
        scopes: tuple[str, ...] = (COLAB_SCOPE_FULL,),
        client_id: str | None = None,
        client_secret: str | None = None,
    ) -> dict[str, Any]:
        if not access_token.strip():
            raise StudioError("DF618", "access_token cannot be empty")
        expires_at = datetime.fromtimestamp(
            time.time() + max(60, int(expires_in_seconds)),
            tz=UTC,
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        record = {
            "schema": "dataforge.colab-oauth-token.v1",
            "access_token": access_token.strip(),
            "refresh_token": refresh_token.strip() if refresh_token else None,
            "expires_at": expires_at,
            "scopes": list(scopes),
            "client_id": client_id.strip() if client_id and client_id.strip() else None,
            "client_secret": client_secret.strip() if client_secret and client_secret.strip() else None,
        }
        self.vault.set_json(SECRET_COLAB_TOKEN, record)
        if self.vault.backend_name != "file_fallback" and self.path.is_file():
            secure_wipe_file(self.path)
        return self.redacted_status()

    def load_token_record(self) -> dict[str, Any] | None:
        """Internal-only full token record getter. Never expose to UI/IPC."""
        if self.vault.backend_name != "file_fallback":
            self.vault.migrate_legacy_file(SECRET_COLAB_TOKEN, self.path)
        data = self.vault.get_json(SECRET_COLAB_TOKEN)
        return dict(data) if isinstance(data, Mapping) else None

    def load_access_token(self) -> str | None:
        """Internal-only token getter for ColabApiClient. Never expose to UI/IPC."""
        data = self.load_token_record()
        if not data:
            return None
        token = data.get("access_token")
        return str(token) if isinstance(token, str) and token.strip() else None

    def is_expiring_soon(self, *, within_seconds: int = 120) -> bool:
        """Return True if the stored access token is expired or near expiry."""
        data = self.load_token_record()
        if not data:
            return False
        raw_exp = data.get("expires_at")
        if not isinstance(raw_exp, str) or not raw_exp.strip():
            return False
        try:
            exp_dt = datetime.fromisoformat(raw_exp)
        except ValueError:
            return False
        return exp_dt.timestamp() <= time.time() + max(0, int(within_seconds))

    def ensure_fresh_access_token(
        self,
        *,
        client_id: str = "",
        within_seconds: int = 120,
        transport: HttpTransport | None = None,
    ) -> str | None:
        """Return a valid access token, refreshing automatically when near expiry."""
        data = self.load_token_record()
        if not data:
            return None
        access = data.get("access_token")
        access_str = str(access).strip() if isinstance(access, str) else ""
        if not access_str:
            return None
        if not self.is_expiring_soon(within_seconds=within_seconds):
            return access_str
        refresh = data.get("refresh_token")
        refresh_str = str(refresh).strip() if isinstance(refresh, str) else ""
        resolved_client = str(data.get("client_id") or client_id or "").strip()
        resolved_secret = str(data.get("client_secret") or "").strip()
        if not refresh_str or not resolved_client:
            return access_str
        refreshed = refresh_oauth_token(
            client_id=resolved_client,
            refresh_token=refresh_str,
            client_secret=resolved_secret,
            transport=transport,
        )
        raw_scopes = data.get("scopes")
        scopes = tuple(str(item) for item in raw_scopes) if isinstance(raw_scopes, list) and raw_scopes else (COLAB_SCOPE_FULL,)
        self.save_token(
            access_token=str(refreshed["access_token"]),
            refresh_token=str(refreshed.get("refresh_token") or refresh_str),
            expires_in_seconds=int(refreshed.get("expires_in", 3600)),
            scopes=scopes,
            client_id=resolved_client,
            client_secret=resolved_secret or None,
        )
        return str(refreshed["access_token"])

    def redacted_status(self) -> dict[str, Any]:
        """Return P2-05 redacted OAuth state (zero raw tokens or secrets)."""
        data = self.load_token_record()
        if not data:
            return {
                "connected": False,
                "has_refresh_token": False,
                "expires_at": None,
                "scopes": [],
                "storage_backend": self.vault.backend_name,
            }
        has_access = bool(isinstance(data.get("access_token"), str) and data["access_token"].strip())
        has_refresh = bool(
            isinstance(data.get("refresh_token"), str) and data["refresh_token"].strip()
        )
        raw_scopes = data.get("scopes")
        scopes = [str(item) for item in raw_scopes] if isinstance(raw_scopes, list) else []
        return {
            "connected": has_access,
            "has_refresh_token": has_refresh,
            "expires_at": str(data["expires_at"]) if data.get("expires_at") else None,
            "scopes": scopes,
            "storage_backend": self.vault.backend_name,
        }

    def clear(self) -> None:
        self.vault.delete(SECRET_COLAB_TOKEN)
        secure_wipe_file(self.path)


class _ColabRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        source = urlparse(req.full_url)
        target = urlparse(newurl)
        if target.scheme.lower() != "https" or target.username is not None or target.password is not None:
            raise StudioError("DF618", "Blocked insecure Colab redirect")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        source_origin = (source.scheme.lower(), source.hostname, source.port if source.port is not None else 443)
        target_origin = (target.scheme.lower(), target.hostname, target.port if target.port is not None else 443)
        if source_origin != target_origin:
            if redirected.data is not None:
                raise StudioError("DF618", "Blocked Colab request body redirect across origins")
            safe_headers = {"accept", "accept-encoding", "user-agent", "range", "if-range"}
            for bucket in (redirected.headers, redirected.unredirected_hdrs):
                for key in list(bucket):
                    if key.lower() not in safe_headers:
                        del bucket[key]
        return redirected


def _open_https(req: Request, *, timeout: float):
    return build_opener(_ColabRedirectHandler()).open(req, timeout=timeout)


class ColabExecutionNotStartedError(StudioError):
    """The code was never submitted to a kernel, so retrying cannot repeat side effects."""


def _urllib_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
) -> tuple[int, dict[str, str], bytes]:
    if not url.startswith("https://"):
        raise StudioError("DF618", "Colab API endpoints must use https://")
    req = Request(url=url, data=body, headers=headers, method=method)
    try:
        with _open_https(req, timeout=120) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()
    except HTTPError as err:
        return int(err.code), dict(err.headers.items()), err.read()
    except URLError as err:
        raise StudioError("DF099", f"Colab network error: {type(err.reason).__name__}") from None


_urllib_transport.supports_runtime_listing = True


def _parse_content_range(header_value: str | None) -> tuple[int, int, int | None] | None:
    """Parse HTTP ``Content-Range: bytes <start>-<end>/<total|*>`` header."""
    if not isinstance(header_value, str) or not header_value.strip():
        return None
    match = _CONTENT_RANGE_RE.match(header_value.strip())
    if match is None:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    raw_total = match.group(3)
    total = None if raw_total == "*" else int(raw_total)
    if end < start:
        return None
    if total is not None and end >= total:
        return None
    return start, end, total


def _normalize_sha256_hex(expected: str | None) -> str | None:
    """Validate and normalize an optional SHA-256 hex digest string."""
    if expected is None:
        return None
    clean = str(expected).strip().lower()
    if clean.startswith("sha256:"):
        clean = clean.removeprefix("sha256:").strip()
    if not clean:
        return None
    if not _SHA256_HEX_RE.fullmatch(clean):
        raise StudioError("DF618", "Invalid expected_sha256 digest")
    return clean


def _urllib_open_stream(
    url: str,
    headers: dict[str, str],
    *,
    timeout_s: float = 120.0,
) -> tuple[int, dict[str, str], Any]:
    """Open an HTTPS GET response stream without buffering the full body in RAM."""
    if not url.startswith("https://"):
        raise StudioError("DF618", "Colab API endpoints must use https://")
    req = Request(url=url, headers=headers, method="GET")
    try:
        resp = _open_https(req, timeout=timeout_s)
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        return int(resp.status), resp_headers, resp
    except HTTPError as err:
        resp_headers = {k.lower(): v for k, v in err.headers.items()}
        code = int(err.code)
        with contextlib.suppress(Exception):
            err.close()
        return code, resp_headers, None
    except URLError as err:
        raise StudioError("DF099", f"Colab network error: {type(err.reason).__name__}") from None
    except (TimeoutError, OSError) as err:
        raise StudioError("DF099", f"Colab network error: {type(err).__name__}") from None


def _post_token_form(
    form: Mapping[str, str],
    *,
    transport: HttpTransport | None = None,
) -> dict[str, Any]:
    http = transport or _urllib_transport
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    body = urlencode(dict(form)).encode("utf-8")
    status, _resp_headers, raw = http("POST", GOOGLE_OAUTH_TOKEN_URL, headers, body)
    if status >= 400:
        detail = ""
        try:
            err_body = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            err_body = None
        if isinstance(err_body, Mapping):
            err_code = str(err_body.get("error") or "").strip()
            err_desc = str(err_body.get("error_description") or "").strip()
            joined = f"{err_code}: {err_desc}".strip(": ") if (err_code or err_desc) else ""
            cleaned = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", redact_colab_sensitive_text(joined)).strip()
            if cleaned:
                detail = cleaned[:160]
        suffix = f" ({detail})" if detail else ""
        raise StudioError("DF099", f"Google OAuth token endpoint returned HTTP {status}{suffix}")
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise StudioError("DF617", "Invalid JSON returned by Google OAuth token endpoint") from None
    if not isinstance(decoded, Mapping) or not isinstance(decoded.get("access_token"), str):
        raise StudioError("DF618", "Google OAuth response missing access_token")
    return dict(decoded)


def exchange_oauth_code(
    *,
    client_id: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    client_secret: str = "",
    transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Exchange a Google OAuth 2.0 authorization code + PKCE verifier for tokens."""
    form: dict[str, str] = {
        "grant_type": "authorization_code",
        "client_id": client_id.strip(),
        "code": code.strip(),
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
    }
    if client_secret.strip():
        form["client_secret"] = client_secret.strip()
    return _post_token_form(form, transport=transport)


def refresh_oauth_token(
    *,
    client_id: str,
    refresh_token: str,
    client_secret: str = "",
    transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Refresh an expired Google OAuth 2.0 access token."""
    form: dict[str, str] = {
        "grant_type": "refresh_token",
        "client_id": client_id.strip(),
        "refresh_token": refresh_token.strip(),
    }
    if client_secret.strip():
        form["client_secret"] = client_secret.strip()
    return _post_token_form(form, transport=transport)


def _handle_oauth_callback_path(
    raw_path: str,
    *,
    expected_state: str,
) -> tuple[int, bytes, str | None, str | None]:
    """Parse an OAuth loopback callback path into (status_code, html_body, code, error)."""
    parsed = urlparse(raw_path)
    if parsed.path != "/callback":
        return 204, b"", None, None
    qs = parse_qs(parsed.query)
    got_state = qs.get("state", [None])[0]
    oauth_err = qs.get("error", [None])[0]
    got_code = qs.get("code", [None])[0]
    if oauth_err:
        return (
            400,
            b"<h1>DataForge OAuth Failed</h1><p>You may close this tab.</p>",
            None,
            f"Google OAuth returned error: {oauth_err}",
        )
    if got_state is None or not hmac.compare_digest(
        got_state.encode("utf-8"),
        expected_state.encode("utf-8"),
    ):
        return (
            400,
            b"<h1>DataForge OAuth State Mismatch</h1><p>You may close this tab.</p>",
            None,
            "OAuth state mismatch; login aborted",
        )
    if not got_code:
        return (
            400,
            b"<h1>DataForge OAuth Missing Code</h1><p>You may close this tab.</p>",
            None,
            "OAuth callback missing authorization code",
        )
    return (
        200,
        (
            b"<h1>DataForge Connected to Google Colab</h1>"
            b"<p>Authentication succeeded. You may close this browser tab.</p>"
        ),
        got_code,
        None,
    )


def _open_browser_url(url: str) -> None:
    """Open an external URL safely even when PATH is stripped in the sidecar."""
    if sys.platform == "darwin":
        try:
            subprocess.Popen(
                ["/usr/bin/open", url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except OSError:
            pass
    elif sys.platform == "win32":
        try:
            os.startfile(url)  # type: ignore[attr-defined]
            return
        except (AttributeError, OSError):
            pass
    elif sys.platform.startswith("linux"):
        try:
            subprocess.Popen(
                ["/usr/bin/xdg-open", url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except OSError:
            pass
    webbrowser.open(url)


def run_loopback_oauth_login(
    *,
    workspace: str | Path,
    client_id: str,
    client_secret: str = "",
    readonly: bool = False,
    open_browser: bool = True,
    timeout_s: int = 180,
    transport: HttpTransport | None = None,
    on_authorize_url: Callable[[str], None] | None = None,
    server_factory: Callable[[tuple[str, int], type[BaseHTTPRequestHandler]], Any] | None = None,
) -> dict[str, Any]:
    """Run an RFC 8252 loopback OAuth 2.0 PKCE sign-in flow and store tokens safely."""
    clean_client = client_id.strip()
    if not clean_client:
        raise StudioError("DF618", "client_id is required for Google OAuth login")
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
    auth_url = build_oauth_authorize_url(
        client_id=clean_client,
        redirect_uri=redirect_uri,
        code_challenge=challenge,
        state=expected_state,
        readonly=readonly,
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
            raise StudioError("DF099", "Timed out waiting for Google OAuth browser callback")
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    if result_box["error"]:
        raise StudioError("DF618", redact_colab_sensitive_text(result_box["error"]))
    code = result_box["code"]
    if not code:
        raise StudioError("DF618", "No authorization code received")

    token_resp = exchange_oauth_code(
        client_id=clean_client,
        code=code,
        redirect_uri=redirect_uri,
        code_verifier=verifier,
        client_secret=client_secret,
        transport=transport,
    )
    raw_scope = str(token_resp.get("scope") or "").strip()
    scopes = tuple(raw_scope.split()) if raw_scope else (
        (COLAB_SCOPE_READONLY,) if readonly else (COLAB_SCOPE_FULL,)
    )
    store = ColabTokenStore(workspace)
    return store.save_token(
        access_token=str(token_resp["access_token"]),
        refresh_token=(
            str(token_resp["refresh_token"]) if token_resp.get("refresh_token") else None
        ),
        expires_in_seconds=int(token_resp.get("expires_in", 3600)),
        scopes=scopes,
        client_id=clean_client,
        client_secret=client_secret,
    )


_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WsExecutor = Callable[[str, str, str, dict[str, str], str], dict[str, Any]]


def encode_ws_frame(opcode: int, payload: bytes, *, mask_key: bytes | None = None) -> bytes:
    """Encode a client-to-server masked RFC 6455 WebSocket frame."""
    mask = mask_key if mask_key is not None else os.urandom(4)
    if len(mask) != 4:
        raise ValueError("WebSocket mask_key must be 4 bytes")
    length = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes(header) + masked


def decode_ws_frame(read_exact: Callable[[int], bytes]) -> tuple[bool, int, bytes]:
    """Decode one RFC 6455 WebSocket frame from an exact-byte reader."""
    b1, b2 = read_exact(2)
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    is_masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", read_exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", read_exact(8))[0]
    mask = read_exact(4) if is_masked else b""
    data = read_exact(length) if length else b""
    if is_masked:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return fin, opcode, data


def extract_jupyter_ws_result(
    messages: Iterable[Mapping[str, Any]],
    *,
    msg_id: str,
) -> dict[str, Any]:
    """Fold Jupyter WebSocket wire messages matching msg_id into stdout/status/error."""
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    exec_status = "ok"
    kernel_error: str | None = None
    for ev in messages:
        parent = ev.get("parent_header")
        if not isinstance(parent, Mapping) or parent.get("msg_id") != msg_id:
            continue
        mtype = ev.get("msg_type")
        content = ev.get("content") if isinstance(ev.get("content"), Mapping) else {}
        if mtype == "stream":
            text = str(content.get("text") or "")
            if content.get("name") == "stderr":
                stderr_parts.append(text)
            else:
                stdout_parts.append(text)
        elif mtype == "execute_result":
            data = content.get("data")
            if isinstance(data, Mapping):
                plain = data.get("text/plain")
                if isinstance(plain, str) and plain:
                    stdout_parts.append(plain if plain.endswith("\n") else plain + "\n")
        elif mtype == "error":
            ename = str(content.get("ename") or "KernelError")
            evalue = str(content.get("evalue") or "")
            exec_status = "error"
            kernel_error = f"{ename}: {evalue}".strip(": ")
            tb_raw = content.get("traceback")
            if isinstance(tb_raw, list) and tb_raw:
                cleaned_tb = [
                    re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", str(line))
                    for line in tb_raw
                    if isinstance(line, str)
                ]
                tb_text = "\n".join(line for line in cleaned_tb if line.strip())[:4096]
                if tb_text:
                    stderr_parts.append(tb_text if tb_text.endswith("\n") else tb_text + "\n")
        elif mtype == "execute_reply":
            reply_status = str(content.get("status") or "ok")
            exec_status = reply_status
            if reply_status == "error" and not kernel_error:
                ename = str(content.get("ename") or "KernelError")
                evalue = str(content.get("evalue") or "")
                kernel_error = f"{ename}: {evalue}".strip(": ")
    stdout = "".join(stdout_parts)
    return {
        "status": exec_status,
        "stdout": stdout,
        "stderr": "".join(stderr_parts),
        "events": parse_dataforge_events(stdout),
        "error": kernel_error,
    }


def _execute_via_jupyter_ws(
    base_url: str,
    kernel_id: str,
    session_id: str,
    j_headers: Mapping[str, str],
    code: str,
    *,
    timeout_s: float = 1800.0,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    ssl_context: ssl.SSLContext | None = None,
) -> dict[str, Any]:
    """Execute Python code over RFC 6455 TLS WebSocket /api/kernels/{id}/channels."""
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise StudioError("DF618", "Jupyter WebSocket endpoint must use https://")
    host = parsed.hostname
    port = parsed.port or 443
    ws_path = f"{parsed.path.rstrip('/')}/api/kernels/{kernel_id}/channels?{urlencode({'session_id': session_id})}"
    key_b64 = base64.b64encode(os.urandom(16)).decode("ascii")
    expected_accept = base64.b64encode(
        hashlib.sha1((key_b64 + _WS_MAGIC_GUID).encode("ascii")).digest()
    ).decode("ascii")

    ctx = ssl_context or ssl.create_default_context()
    raw_sock = socket.create_connection((host, port), timeout=30)
    sock = ctx.wrap_socket(raw_sock, server_hostname=host)
    sock.settimeout(min(60.0, max(5.0, float(timeout_s))))
    try:
        req_lines = [
            f"GET {ws_path} HTTP/1.1",
            f"Host: {parsed.netloc}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key_b64}",
            "Sec-WebSocket-Version: 13",
            f"Origin: {parsed.scheme}://{parsed.netloc}",
            *(f"{k}: {v}" for k, v in j_headers.items()),
            "",
            "",
        ]
        sock.sendall("\r\n".join(req_lines).encode("utf-8"))

        resp_buf = bytearray()
        while b"\r\n\r\n" not in resp_buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise StudioError("DF099", "Jupyter WebSocket closed during upgrade handshake")
            resp_buf.extend(chunk)
        head_raw, leftover = bytes(resp_buf).split(b"\r\n\r\n", 1)
        head_text = head_raw.decode("latin-1")
        status_line = head_text.split("\r\n", 1)[0]
        if "101" not in status_line or expected_accept.lower() not in head_text.lower():
            raise StudioError("DF099", redact_colab_sensitive_text(f"Jupyter WebSocket handshake failed: {status_line}"))

        buf = bytearray(leftover)

        def read_exact(n: int) -> bytes:
            while len(buf) < n:
                chunk = sock.recv(max(4096, n - len(buf)))
                if not chunk:
                    raise StudioError("DF099", "Jupyter WebSocket closed unexpectedly")
                buf.extend(chunk)
            out = bytes(buf[:n])
            del buf[:n]
            return out

        def recv_message() -> tuple[int, bytes]:
            chunks: list[bytes] = []
            msg_op = 0x1
            while True:
                fin, op, payload = decode_ws_frame(read_exact)
                if op == 0x9:
                    sock.sendall(encode_ws_frame(0xA, payload))
                    continue
                if op == 0xA:
                    continue
                if op == 0x8:
                    return 0x8, payload
                if op != 0x0:
                    msg_op = op
                chunks.append(payload)
                if fin:
                    return msg_op, b"".join(chunks)

        msg_id = uuid.uuid4().hex
        req_msg = {
            "channel": "shell",
            "header": {
                "msg_id": msg_id,
                "username": "dataforge",
                "session": session_id,
                "date": datetime.now(UTC).isoformat(),
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "buffers": [],
        }
        sock.sendall(encode_ws_frame(0x1, json.dumps(req_msg).encode("utf-8")))

        collected: list[dict[str, Any]] = []
        stdout_buf = ""
        got_idle = False
        got_reply = False
        deadline = time.time() + max(5.0, float(timeout_s))
        while time.time() < deadline:
            try:
                opcode, data = recv_message()
            except TimeoutError:
                if time.time() >= deadline:
                    raise StudioError("DF099", "Timed out waiting for Colab Jupyter execution") from None
                with contextlib.suppress(OSError):
                    sock.sendall(encode_ws_frame(0x9, b"keepalive"))
                continue
            if opcode == 0x8:
                break
            if opcode != 0x1:
                continue
            try:
                ev = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(ev, Mapping):
                continue
            collected.append(dict(ev))
            parent = ev.get("parent_header")
            if not isinstance(parent, Mapping) or parent.get("msg_id") != msg_id:
                continue
            mtype = ev.get("msg_type")
            content = ev.get("content") if isinstance(ev.get("content"), Mapping) else {}
            if mtype == "stream" and content.get("name") != "stderr":
                stdout_buf, live_events = consume_dataforge_event_lines(
                    stdout_buf,
                    str(content.get("text") or ""),
                )
                if on_event is not None:
                    for item in live_events:
                        with contextlib.suppress(Exception):
                            on_event(_redact_colab_output(item))
            elif mtype == "execute_reply":
                got_reply = content.get("status") in ("ok", "error", "aborted")
            elif mtype == "status" and content.get("execution_state") == "idle":
                got_idle = True
                if not got_reply:
                    sock.settimeout(2.0)
            if got_idle and got_reply:
                break
        if stdout_buf and on_event is not None:
            _, tail_events = consume_dataforge_event_lines(stdout_buf, "", flush=True)
            for item in tail_events:
                with contextlib.suppress(Exception):
                    on_event(_redact_colab_output(item))
        if not (got_reply and got_idle):
            raise StudioError("DF099", "Colab Jupyter execution ended before matching reply and idle state")
        result = extract_jupyter_ws_result(collected, msg_id=msg_id)
        if result["status"] != "ok" or result["error"]:
            detail = redact_colab_sensitive_text(str(result["error"] or "execution failed"))
            raise StudioError("DF099", f"Colab remote kernel error: {detail}")
        return result
    finally:
        with contextlib.suppress(OSError):
            sock.sendall(encode_ws_frame(0x8, b""))
            sock.close()


class ColabApiClient:
    """Thin client for Google Colab v1beta runtimes and Jupyter server execution."""

    def __init__(
        self,
        access_token: str,
        *,
        transport: HttpTransport | None = None,
        ws_executor: WsExecutor | None = None,
        api_base: str = COLAB_API_BASE,
        verify_runtime_release: bool | None = None,
    ) -> None:
        if not access_token.strip():
            raise StudioError("DF618", "ColabApiClient requires a non-empty access_token")
        self._access_token = access_token.strip()
        self._transport = transport or _urllib_transport
        self._ws_executor = ws_executor
        self._is_default_transport = transport is None
        # Legacy injected transports may implement DELETE but not the account-wide GET.
        self.verify_runtime_release = (
            getattr(self._transport, "supports_runtime_listing", False)
            if verify_runtime_release is None else verify_runtime_release
        )
        self._api_base = api_base.rstrip("/")

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        include_oauth_bearer: bool = True,
    ) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        if include_oauth_bearer:
            headers["Authorization"] = f"Bearer {self._access_token}"
        if extra_headers:
            headers.update(extra_headers)
        body: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")
        try:
            status, _resp_headers, raw = self._transport(method, url, headers, body)
        except StudioError as exc:
            raise StudioError(exc.code, redact_colab_sensitive_text(exc.message)) from None
        if status >= 400:
            raise StudioError("DF099", redact_colab_sensitive_text(f"Colab HTTP {status} for {method} {url}"))
        if not raw:
            return {}
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StudioError("DF617", f"Invalid JSON response from Colab API: {exc}") from None
        if not isinstance(decoded, dict):
            raise StudioError("DF618", "Expected JSON object from Colab API")
        return decoded

    def list_runtime_specs(self) -> list[dict[str, Any]]:
        data = self._request_json("GET", f"{self._api_base}/runtimespecs")
        specs = data.get("runtimeSpecs") or data.get("runtime_specs") or []
        if not isinstance(specs, list):
            return []
        return [
            normalize_runtime_spec(item, default_source="live_api")
            for item in specs
            if isinstance(item, Mapping)
        ]

    def list_runtimes(self) -> list[dict[str, Any]]:
        data = self._request_json("GET", f"{self._api_base}/runtimes")
        runtimes = data.get("runtimes") or []
        return [dict(item) for item in runtimes if isinstance(item, Mapping)]

    def create_runtime(
        self,
        runtime_spec: Mapping[str, Any],
        *,
        request_id: str | None = None,
        poll_interval_s: float = 1.0,
        max_polls: int = 90,
        max_retries: int = 1,
        fallback_specs: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        primary_key = to_colab_runtime_key(runtime_spec)
        last_exc: StudioError | None = None
        for attempt in range(max(0, max_retries) + 1):
            req_id = request_id if attempt == 0 and request_id else str(uuid.uuid4())
            try:
                return self._create_runtime_once(
                    primary_key,
                    request_id=req_id,
                    poll_interval_s=poll_interval_s,
                    max_polls=max_polls,
                )
            except StudioError as exc:
                last_exc = exc
                if not _is_transient_runtime_error(exc.message):
                    raise
                if attempt < max_retries:
                    if poll_interval_s > 0:
                        time.sleep(min(10.0, 3.0 * (attempt + 1)))
                    continue
        if fallback_specs and last_exc is not None and _is_transient_runtime_error(last_exc.message):
            seen_keys = {(primary_key["variant"], primary_key["accelerator"], primary_key["shape"])}
            for cand in fallback_specs:
                cand_key = to_colab_runtime_key(cand)
                key_tuple = (cand_key["variant"], cand_key["accelerator"], cand_key["shape"])
                if key_tuple in seen_keys:
                    continue
                seen_keys.add(key_tuple)
                try:
                    rt = self._create_runtime_once(
                        cand_key,
                        request_id=str(uuid.uuid4()),
                        poll_interval_s=poll_interval_s,
                        max_polls=max_polls,
                    )
                    rt["_resolved_spec_id"] = _derive_spec_id(cand_key)
                    return rt
                except StudioError as fb_exc:
                    last_exc = fb_exc
                    if not _is_transient_runtime_error(fb_exc.message):
                        raise
        assert last_exc is not None
        raise last_exc

    def _create_runtime_once(
        self,
        runtime_spec: Mapping[str, Any],
        *,
        request_id: str,
        poll_interval_s: float,
        max_polls: int,
    ) -> dict[str, Any]:
        url = f"{self._api_base}/runtimes?{urlencode({'requestId': request_id})}"
        op = self._request_json("POST", url, payload={"runtimeSpec": to_colab_runtime_key(runtime_spec)})
        if op.get("done") is True:
            if "error" in op:
                raise StudioError("DF099", _format_colab_operation_error(op["error"]))
            return dict(op.get("response") or op)
        op_name = str(op.get("name") or "").lstrip("/")
        if not op_name:
            if "connectionInfo" in op:
                return op
            raise StudioError("DF099", "Colab create_runtime returned neither done nor operation name")
        op_base = f"{self._api_base.removesuffix('/v1beta')}/v1" if self._api_base.endswith("/v1beta") else self._api_base
        for _ in range(max_polls):
            if poll_interval_s > 0:
                time.sleep(poll_interval_s)
            try:
                polled = self._request_json("GET", f"{op_base}/{op_name}")
            except StudioError:
                if op_base != self._api_base:
                    polled = self._request_json("GET", f"{self._api_base}/{op_name}")
                else:
                    raise
            if polled.get("done") is True:
                if "error" in polled:
                    raise StudioError("DF099", _format_colab_operation_error(polled["error"]))
                return dict(polled.get("response") or polled)
        raise StudioError("DF099", "Timed out waiting for Colab runtime provisioning")

    def delete_runtime(self, runtime_name: str) -> None:
        clean_name = runtime_name.lstrip("/")
        self._request_json("DELETE", f"{self._api_base}/{clean_name}")

    @staticmethod
    def _jupyter_base_and_headers(connection_info: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
        base_url = str(connection_info.get("url") or connection_info.get("baseUrl") or "").rstrip("/")
        if not base_url:
            raise StudioError("DF618", "Runtime connectionInfo missing Jupyter URL")
        headers: dict[str, str] = {}
        token = connection_info.get("token")
        if isinstance(token, str) and token.strip():
            clean_tok = token.strip()
            host = (urlparse(base_url).hostname or "").lower()
            if "colab" in host:
                headers["X-Colab-Runtime-Proxy-Token"] = clean_tok
            else:
                headers["Authorization"] = f"token {clean_tok}"
        return base_url, headers

    def upload_file_to_jupyter(
        self,
        connection_info: Mapping[str, Any],
        remote_path: str,
        content: bytes | Path,
    ) -> dict[str, Any]:
        if isinstance(content, Path):
            total = content.stat().st_size
            with content.open("rb") as stream:
                if total <= _JUPYTER_UPLOAD_CHUNK_BYTES:
                    return self.upload_file_to_jupyter(connection_info, remote_path, stream.read(_JUPYTER_UPLOAD_CHUNK_BYTES))
                base_url, j_headers = self._jupyter_base_and_headers(connection_info)
                offset = 0
                chunk_idx = 1
                last_resp: dict[str, Any] = {}
                while part := stream.read(_JUPYTER_UPLOAD_CHUNK_BYTES):
                    offset += len(part)
                    last_resp = self._request_json(
                        "PUT", f"{base_url}/api/contents/{remote_path.lstrip('/')}",
                        payload={"type": "file", "format": "base64",
                                 "content": base64.b64encode(part).decode("ascii"),
                                 "chunk": -1 if offset >= total else chunk_idx},
                        extra_headers=j_headers, include_oauth_bearer=False,
                    )
                    chunk_idx += 1
                if offset != total:
                    raise StudioError("DF617", "Upload source changed while streaming")
                return last_resp
        base_url, j_headers = self._jupyter_base_and_headers(connection_info)
        clean_path = remote_path.lstrip("/")
        if len(content) <= _JUPYTER_UPLOAD_CHUNK_BYTES:
            encoded = base64.b64encode(content).decode("ascii")
            return self._request_json(
                "PUT",
                f"{base_url}/api/contents/{clean_path}",
                payload={
                    "type": "file",
                    "format": "base64",
                    "content": encoded,
                },
                extra_headers=j_headers,
                include_oauth_bearer=False,
            )

        total = len(content)
        chunk_size = _JUPYTER_UPLOAD_CHUNK_BYTES
        last_resp: dict[str, Any] = {}
        chunk_idx = 1
        for offset in range(0, total, chunk_size):
            part = content[offset : offset + chunk_size]
            is_last = (offset + chunk_size) >= total
            last_resp = self._request_json(
                "PUT",
                f"{base_url}/api/contents/{clean_path}",
                payload={
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(part).decode("ascii"),
                    "chunk": -1 if is_last else chunk_idx,
                },
                extra_headers=j_headers,
                include_oauth_bearer=False,
            )
            chunk_idx += 1
        return last_resp

    def download_file_from_jupyter(
        self,
        connection_info: Mapping[str, Any],
        remote_path: str,
    ) -> bytes:
        base_url, j_headers = self._jupyter_base_and_headers(connection_info)
        clean_path = remote_path.lstrip("/")
        data = self._request_json(
            "GET",
            f"{base_url}/api/contents/{clean_path}",
            extra_headers=j_headers,
            include_oauth_bearer=False,
        )
        fmt = data.get("format")
        content = data.get("content")
        if fmt == "base64" and isinstance(content, str):
            return base64.b64decode(content.encode("ascii"))
        if isinstance(content, str):
            return content.encode("utf-8")
        return json.dumps(content, ensure_ascii=False).encode("utf-8")

    def download_file_to_path(
        self,
        connection_info: Mapping[str, Any],
        remote_path: str,
        destination: str | Path,
        *,
        chunk_size: int = JUPYTER_DOWNLOAD_CHUNK_BYTES,
        expected_sha256: str | None = None,
        expected_size_bytes: int | None = None,
        allow_contents_fallback: bool = True,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        max_chunk_retries: int = 2,
        retry_backoff_s: float = 0.5,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        """Stream a remote Colab file directly to disk using bounded chunks and SHA-256 verification."""
        base_url, j_headers = self._jupyter_base_and_headers(connection_info)
        clean_path = remote_path.lstrip("/")
        if not clean_path:
            raise StudioError("DF618", "remote_path cannot be empty")
        chunk_bytes = max(1, int(chunk_size))
        norm_expected_sha = _normalize_sha256_hex(expected_sha256)
        if cancel_event is not None and cancel_event.is_set():
            raise StudioError("DF099", "Download cancelled")

        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dest.name}.",
            suffix=".tmp",
            dir=str(dest.parent),
        )
        tmp_path = Path(tmp_name)
        files_url = f"{base_url}/files/{quote(clean_path, safe='/')}?download=1"

        def _emit_progress(
            done: int,
            total: int | None,
            idx: int,
            mode: str,
            complete: bool,
        ) -> None:
            if on_progress is None:
                return
            pct: float | None
            if total == 0 and complete:
                pct = 100.0
            elif isinstance(total, int) and total > 0:
                pct = round(min(100.0, (done * 100.0) / total), 2)
            else:
                pct = None
            with contextlib.suppress(Exception):
                on_progress(
                    {
                        "stage": "download_progress",
                        "artifact_name": dest.name,
                        "remote_path": clean_path,
                        "bytes_downloaded": done,
                        "total_bytes": total,
                        "percent": pct,
                        "chunk_index": idx,
                        "transfer_mode": mode,
                        "complete": complete,
                    }
                )

        def _request_range_chunk(
            offset: int,
            end: int,
        ) -> tuple[int, dict[str, str], Any, bytes | None]:
            req_headers = {**j_headers, "Range": f"bytes={offset}-{end}"}
            retries = max(0, int(max_chunk_retries))
            for attempt in range(retries + 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise StudioError("DF099", "Download cancelled")
                try:
                    if self._is_default_transport:
                        status, resp_headers, stream_obj = _urllib_open_stream(
                            files_url,
                            req_headers,
                            timeout_s=timeout_s,
                        )
                        raw_body: bytes | None = None
                    else:
                        status, raw_hdrs, raw_body = self._transport("GET", files_url, req_headers, None)
                        resp_headers = {str(k).lower(): str(v) for k, v in raw_hdrs.items()}
                        stream_obj = None
                except StudioError as exc:
                    non_retryable = "https://" in exc.message or "cancelled" in exc.message.lower()
                    if non_retryable or attempt >= retries:
                        raise
                    if retry_backoff_s > 0:
                        time.sleep(min(5.0, float(retry_backoff_s) * (attempt + 1)))
                    continue
                if status in _TRANSIENT_DOWNLOAD_HTTP_STATUSES:
                    if stream_obj is not None:
                        with contextlib.suppress(Exception):
                            stream_obj.close()
                    if attempt < retries:
                        if retry_backoff_s > 0:
                            time.sleep(min(5.0, float(retry_backoff_s) * (attempt + 1)))
                        continue
                    raise StudioError("DF099", f"Colab HTTP {status} downloading {clean_path}")
                return status, resp_headers, stream_obj, raw_body
            raise StudioError("DF099", f"Colab download failed for {clean_path}")

        hasher = hashlib.sha256()
        bytes_downloaded = 0
        total_bytes: int | None = None
        chunk_index = 0
        transfer_mode = "chunked_stream"
        used_contents_fallback = False

        try:
            with os.fdopen(tmp_fd, "wb") as fh:
                while True:
                    offset = bytes_downloaded
                    end = offset + chunk_bytes - 1
                    status, resp_headers, stream_obj, raw_bytes = _request_range_chunk(offset, end)
                    try:
                        if status in (404, 405) and bytes_downloaded == 0:
                            if allow_contents_fallback:
                                used_contents_fallback = True
                                break
                            raise ColabStreamingUnavailableError(
                                "DF099",
                                f"Colab streaming download endpoint unavailable (HTTP {status}) for {clean_path}",
                            )
                        if status == 416:
                            cr_raw = str(resp_headers.get("content-range") or "").strip()
                            unsat_match = _CONTENT_RANGE_UNSAT_RE.match(cr_raw)
                            cr_416_total = int(unsat_match.group(1)) if unsat_match is not None else None
                            if bytes_downloaded == 0 and cr_416_total == 0:
                                total_bytes = 0
                                chunk_index = 1
                                _emit_progress(0, 0, 1, transfer_mode, True)
                                break
                            if bytes_downloaded > 0 and (
                                (total_bytes is not None and bytes_downloaded == total_bytes)
                                or (cr_416_total is not None and bytes_downloaded == cr_416_total)
                            ):
                                total_bytes = bytes_downloaded
                                break
                            raise StudioError(
                                "DF617",
                                f"Colab HTTP 416 Range Not Satisfiable at offset {bytes_downloaded}",
                            )
                        if status >= 400:
                            raise StudioError("DF099", f"Colab HTTP {status} downloading {clean_path}")

                        if status == 206:
                            parsed_range = _parse_content_range(resp_headers.get("content-range"))
                            if parsed_range is None:
                                raise StudioError(
                                    "DF617",
                                    f"Colab HTTP 206 missing or invalid Content-Range at offset {bytes_downloaded}",
                                )
                            cr_start, cr_end, cr_total = parsed_range
                            if cr_start != bytes_downloaded:
                                raise StudioError(
                                    "DF617",
                                    f"Colab HTTP 206 offset mismatch: expected {bytes_downloaded}, got {cr_start}",
                                )
                            expected_chunk_len: int | None = cr_end - cr_start + 1
                            if cr_total is not None:
                                if total_bytes is not None and total_bytes != cr_total:
                                    raise StudioError(
                                        "DF617",
                                        f"Colab HTTP 206 total size mismatch: expected {total_bytes}, got {cr_total}",
                                    )
                                total_bytes = cr_total
                            chunk_written = 0
                            if stream_obj is not None:
                                read_sz = min(_JUPYTER_STREAM_READ_BYTES, chunk_bytes)
                                while True:
                                    if cancel_event is not None and cancel_event.is_set():
                                        raise StudioError("DF099", "Download cancelled")
                                    buf = stream_obj.read(read_sz)
                                    if not buf:
                                        break
                                    fh.write(buf)
                                    hasher.update(buf)
                                    chunk_written += len(buf)
                            elif raw_bytes:
                                fh.write(raw_bytes)
                                hasher.update(raw_bytes)
                                chunk_written = len(raw_bytes)
                            if chunk_written == 0 and not (total_bytes is not None and bytes_downloaded >= total_bytes):
                                raise StudioError(
                                    "DF617",
                                    f"Colab HTTP 206 returned empty chunk at offset {bytes_downloaded}",
                                )
                            if expected_chunk_len is not None and chunk_written != expected_chunk_len:
                                raise StudioError(
                                    "DF617",
                                    f"Colab HTTP 206 chunk truncated: expected {expected_chunk_len} bytes, got {chunk_written}",
                                )
                            bytes_downloaded += chunk_written
                            chunk_index += 1
                            done_all = (
                                (total_bytes is not None and bytes_downloaded >= total_bytes)
                                or (total_bytes is None and chunk_written < chunk_bytes)
                            )
                            reported_total = bytes_downloaded if (done_all and total_bytes is None) else total_bytes
                            _emit_progress(bytes_downloaded, reported_total, chunk_index, transfer_mode, done_all)
                            if done_all:
                                break
                            continue

                        if status == 200:
                            if bytes_downloaded > 0:
                                raise StudioError(
                                    "DF617",
                                    f"Colab returned HTTP 200 mid-transfer at offset {bytes_downloaded}",
                                )
                            cl_raw = resp_headers.get("content-length")
                            if isinstance(cl_raw, str) and cl_raw.strip().isdigit():
                                total_bytes = int(cl_raw.strip())
                            transfer_mode = "http_stream"
                            if stream_obj is not None:
                                read_sz = min(_JUPYTER_STREAM_READ_BYTES, chunk_bytes)
                                bytes_since_emit = 0
                                while True:
                                    if cancel_event is not None and cancel_event.is_set():
                                        raise StudioError("DF099", "Download cancelled")
                                    buf = stream_obj.read(read_sz)
                                    if not buf:
                                        break
                                    fh.write(buf)
                                    hasher.update(buf)
                                    bytes_downloaded += len(buf)
                                    bytes_since_emit += len(buf)
                                    if bytes_since_emit >= chunk_bytes:
                                        chunk_index += 1
                                        bytes_since_emit = 0
                                        _emit_progress(bytes_downloaded, total_bytes, chunk_index, transfer_mode, False)
                                if total_bytes is not None and bytes_downloaded != total_bytes:
                                    raise StudioError(
                                        "DF617",
                                        f"Colab HTTP 200 stream truncated: expected {total_bytes} bytes, got {bytes_downloaded}",
                                    )
                                final_total = total_bytes if total_bytes is not None else bytes_downloaded
                                if bytes_since_emit > 0 or chunk_index == 0:
                                    chunk_index += 1
                                _emit_progress(bytes_downloaded, final_total, chunk_index, transfer_mode, True)
                            else:
                                body = raw_bytes or b""
                                if total_bytes is not None and len(body) != total_bytes:
                                    raise StudioError(
                                        "DF617",
                                        f"Colab HTTP 200 payload size mismatch: expected {total_bytes} bytes, got {len(body)}",
                                    )
                                if total_bytes is None:
                                    total_bytes = len(body)
                                if not body:
                                    chunk_index = 1
                                    _emit_progress(0, 0, 1, transfer_mode, True)
                                else:
                                    for pos in range(0, len(body), chunk_bytes):
                                        if cancel_event is not None and cancel_event.is_set():
                                            raise StudioError("DF099", "Download cancelled")
                                        part = body[pos : pos + chunk_bytes]
                                        fh.write(part)
                                        hasher.update(part)
                                        bytes_downloaded += len(part)
                                        chunk_index += 1
                                        _emit_progress(
                                            bytes_downloaded,
                                            total_bytes,
                                            chunk_index,
                                            transfer_mode,
                                            bytes_downloaded >= len(body),
                                        )
                            break

                        raise StudioError("DF099", f"Unexpected HTTP {status} downloading {clean_path}")
                    finally:
                        if stream_obj is not None:
                            with contextlib.suppress(Exception):
                                stream_obj.close()

                if used_contents_fallback:
                    raw_fallback = self.download_file_from_jupyter(connection_info, clean_path)
                    fh.seek(0)
                    fh.truncate(0)
                    fh.write(raw_fallback)
                    fh.flush()
                    hasher = hashlib.sha256()
                    hasher.update(raw_fallback)
                    bytes_downloaded = len(raw_fallback)
                    chunk_index = 1
                    transfer_mode = "jupyter_contents"
                    _emit_progress(bytes_downloaded, bytes_downloaded, 1, transfer_mode, True)

            if expected_size_bytes is not None and bytes_downloaded != expected_size_bytes:
                raise StudioError(
                    "DF617",
                    f"Downloaded size mismatch for {dest.name}: expected {expected_size_bytes} bytes, got {bytes_downloaded}",
                )

            actual_sha256 = hasher.hexdigest()
            sha256_verified = False
            if norm_expected_sha is not None:
                if actual_sha256 != norm_expected_sha:
                    raise StudioError(
                        "DF617",
                        f"SHA-256 mismatch for {dest.name}: expected {norm_expected_sha}, got {actual_sha256}",
                    )
                sha256_verified = True

            tmp_path.replace(dest)
            return {
                "path": str(dest),
                "size_bytes": bytes_downloaded,
                "sha256": actual_sha256,
                "sha256_verified": sha256_verified,
                "chunks": chunk_index,
                "transfer_mode": transfer_mode,
            }
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def interrupt_jupyter(self, connection_info: Mapping[str, Any]) -> None:
        base_url, headers = self._jupyter_base_and_headers(connection_info)
        kernel_id = getattr(self, "_active_kernel_id", "")
        if kernel_id:
            self._request_json(
                "POST", f"{base_url}/api/kernels/{kernel_id}/interrupt",
                extra_headers=headers, include_oauth_bearer=False,
            )

    def execute_code_on_jupyter(
        self,
        connection_info: Mapping[str, Any],
        code: str,
        *,
        kernel_name: str = "python3",
        job_tag: str = "studio_job",
        timeout_s: float = 1800.0,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Upload runner script and execute via Jupyter session + WebSocket channels."""
        base_url, j_headers = self._jupyter_base_and_headers(connection_info)
        host = (urlparse(base_url).hostname or "").lower()
        runner_name = f"dataforge_{job_tag}.py"
        runner_path = f"content/{runner_name}" if "colab.dev" in host else runner_name
        try:
            self.upload_file_to_jupyter(connection_info, runner_path, code.encode("utf-8"))
            session = self._request_json(
                "POST",
                f"{base_url}/api/sessions",
                payload={
                    "path": runner_path,
                    "type": "notebook",
                    "name": runner_name,
                    "kernel": {"name": kernel_name},
                },
                extra_headers=j_headers,
                include_oauth_bearer=False,
            )
        except StudioError as exc:
            raise ColabExecutionNotStartedError(exc.code, redact_colab_sensitive_text(exc.message)) from None
        session_id = str(session.get("id") or uuid.uuid4().hex)
        kernel = session.get("kernel") if isinstance(session.get("kernel"), Mapping) else {}
        kernel_id = str(kernel.get("id") or "")
        self._active_kernel_id = kernel_id
        executor = self._ws_executor or (_execute_via_jupyter_ws if self._is_default_transport else None)
        if executor is not None:
            if not kernel_id:
                raise ColabExecutionNotStartedError("DF099", "Jupyter session response missing kernel id")
            if executor is _execute_via_jupyter_ws:
                exec_resp = _execute_via_jupyter_ws(
                    base_url,
                    kernel_id,
                    session_id,
                    j_headers,
                    code,
                    timeout_s=timeout_s,
                    on_event=on_event,
                )
            else:
                exec_resp = executor(base_url, kernel_id, session_id, j_headers, code)
                if on_event is not None:
                    for item in exec_resp.get("events") or parse_dataforge_events(str(exec_resp.get("stdout") or "")):
                        if isinstance(item, dict):
                            with contextlib.suppress(Exception):
                                on_event(_redact_colab_output(item))
            stdout = str(exec_resp.get("stdout") or "")
            return {
                "session_id": session_id,
                "kernel_id": kernel_id,
                "runner_path": runner_path,
                "status": str(exec_resp.get("status") or "ok"),
                "stdout": stdout,
                "stderr": str(exec_resp.get("stderr") or ""),
                "error": exec_resp.get("error"),
                "events": list(exec_resp.get("events") or parse_dataforge_events(stdout)),
                "result": exec_resp.get("result") or {},
            }
        exec_resp = self._request_json(
            "POST",
            f"{base_url}/api/kernels/{kernel_id}/execute" if kernel_id else f"{base_url}/api/execute",
            payload={"code": code, "runner_path": runner_path},
            extra_headers=j_headers,
            include_oauth_bearer=False,
        )
        stdout = str(exec_resp.get("stdout") or exec_resp.get("output") or "")
        events = parse_dataforge_events(stdout)
        if on_event is not None:
            for item in events:
                with contextlib.suppress(Exception):
                    on_event(_redact_colab_output(item))
        return {
            "session_id": session_id,
            "kernel_id": kernel_id,
            "runner_path": runner_path,
            "status": str(exec_resp.get("status") or "ok"),
            "stdout": stdout,
            "stderr": str(exec_resp.get("stderr") or ""),
            "error": exec_resp.get("error"),
            "events": events,
            "result": exec_resp.get("result") or {},
        }
