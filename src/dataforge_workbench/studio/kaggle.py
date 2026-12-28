"""Pure-stdlib Kaggle Cloud GPU REST client, safe archive extraction, and ComputeBackend."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import (
    atomic_write_bytes,
    atomic_write_text,
    contained_destination,
    destination_key,
    external_relative_path,
    reject_link_ancestors,
)
from dataforge_workbench.security.secrets import (
    SECRET_KAGGLE_CREDENTIALS,
    SecretValue,
    WorkspaceSecretVault,
    redact_secret_text,
)
from dataforge_workbench.security.supply_chain import scan_pickle_bytes

from .colab import redact_colab_sensitive_text
from .compute import ComputeLaunchRequest, ComputeRunHandle
from .models import KaggleConfig, StudioError, utc_now_iso
from .telemetry import parse_dataforge_events

KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
KAGGLE_ALLOWED_API_HOSTS = frozenset({"www.kaggle.com", "kaggle.com"})
KAGGLE_ALLOWED_TRANSFER_SUFFIXES = (".kaggle.com", ".googleapis.com")
KAGGLE_ALLOWED_TRANSFER_HOSTS = frozenset({"www.kaggle.com", "kaggle.com", "storage.googleapis.com"})
KAGGLE_MAX_ZIP_ENTRIES = 2000
KAGGLE_MAX_DECLARED_BYTES = 22 * 1024 * 1024 * 1024  # 22 GiB safety margin above 20 GB cap
KAGGLE_MAX_OUTPUT_DOWNLOAD_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB per file download guard
KAGGLE_STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_KAGGLE_BLOCKED_CHECKPOINT_EXTS = frozenset({".py", ".sh", ".so", ".dll", ".exe", ".bat", ".cmd"})
_KAGGLE_PICKLE_EXTS = frozenset({".pt", ".pth", ".bin", ".pkl", ".ckpt"})
_KAGGLE_ALLOWED_TIER2_PICKLE_NAMES = frozenset({
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "scaler.pt",
    "training_args.bin",
})
_KAGGLE_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_KAGGLE_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_KAGGLE_TERMINAL_STATES = frozenset({"complete", "error", "cancelled", "cancelacknowledged"})

DEFAULT_KAGGLE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "spec_id": "gpu_t4_x2",
        "accelerator_type": "NVIDIA_TESLA_T4_X2",
        "machine_shape": "NvidiaTeslaT4",
        "accelerator": "nvidiaTeslaT4",
        "vram_gb": 15,
        "per_gpu_vram_gb": 14.5,
        "gpu_count": 2,
        "total_vram_gb": 30,
        "max_runtime_hours": 12,
        "weekly_quota_hours": 30,
        "eligible": True,
    },
    {
        "spec_id": "gpu_p100",
        "accelerator_type": "NVIDIA_TESLA_P100",
        "machine_shape": "NvidiaTeslaP100",
        "accelerator": "nvidiaTeslaP100",
        "vram_gb": 16,
        "per_gpu_vram_gb": 15.0,
        "gpu_count": 1,
        "total_vram_gb": 16,
        "max_runtime_hours": 12,
        "weekly_quota_hours": 30,
        "eligible": True,
    },
)

KaggleTransport = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, dict[str, str], bytes]]


def _spec_by_id(spec_id: str) -> dict[str, Any]:
    wanted = str(spec_id or "gpu_t4_x2").strip().lower()
    for spec in DEFAULT_KAGGLE_SPECS:
        if spec["spec_id"] == wanted:
            return dict(spec)
    raise StudioError("DF618", f"Unsupported Kaggle accelerator spec: {spec_id!r}")


def _validate_https_host(url: str, *, allow_transfer: bool = False) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(str(url or "").strip())
    if parsed.scheme.lower() != "https":
        raise StudioError("DF618", "Kaggle requests require HTTPS URLs")
    if parsed.username or parsed.password:
        raise StudioError("DF618", "URLs with embedded credentials are forbidden")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise StudioError("DF618", "Kaggle URL is missing a valid hostname")
    if allow_transfer:
        allowed = host in KAGGLE_ALLOWED_TRANSFER_HOSTS or any(
            host.endswith(suffix) for suffix in KAGGLE_ALLOWED_TRANSFER_SUFFIXES
        )
    else:
        allowed = host in KAGGLE_ALLOWED_API_HOSTS
    if not allowed:
        raise StudioError("DF618", f"Blocked untrusted Kaggle redirect/host: {host!r}")
    return parsed


def _assert_private_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed gate ensuring every Kaggle Dataset/Kernel push is strictly private."""
    out = dict(payload)
    if out.get("isPrivate") is False or out.get("is_private") is False:
        raise StudioError("DF618", "Public Kaggle uploads are blocked by DataForge privacy policy (isPrivate must be True)")
    out.pop("is_private", None)
    out["isPrivate"] = True
    return out


def _verify_private_response(resp: Mapping[str, Any], *, resource_label: str) -> None:
    """Confirm Kaggle API readback reports the resource as private; fail closed otherwise."""
    is_private = resp.get("isPrivate")
    if is_private is None:
        is_private = resp.get("is_private")
    if is_private is not True:
        raise StudioError(
            "DF618",
            f"Kaggle {resource_label} privacy check failed (expected isPrivate=True, got {is_private!r}); aborting",
        )


def _scrub_secret_substrings(text: str, secrets_to_scrub: Sequence[str]) -> str:
    cleaned = redact_colab_sensitive_text(redact_secret_text(str(text or "")))
    for secret in secrets_to_scrub:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED_KAGGLE_SECRET]")
    return cleaned


def _parse_kaggle_credentials(raw_text: str) -> dict[str, str]:
    """Parse ``kaggle_credentials`` payload (modern ``KGAT_...`` or legacy ``kaggle.json``)."""
    text = str(raw_text or "").strip()
    if not text:
        raise StudioError("DF618", "Kaggle credentials are empty")
    if text.startswith("KGAT_"):
        if any(ch.isspace() or ord(ch) < 32 for ch in text):
            raise StudioError("DF618", "Invalid Kaggle Bearer token format")
        return {"auth_type": "bearer", "token": text}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StudioError(
            "DF618",
            "Kaggle credentials must be a KGAT_... token or legacy kaggle.json {username, key}",
        ) from exc
    if not isinstance(parsed, Mapping):
        raise StudioError("DF618", "Invalid Kaggle credentials JSON object")
    token = str(parsed.get("token") or "").strip()
    if str(parsed.get("auth_type") or "").strip().lower() == "bearer" or token.startswith("KGAT_"):
        if not token.startswith("KGAT_") or any(ch.isspace() or ord(ch) < 32 for ch in token):
            raise StudioError("DF618", "Invalid Kaggle Bearer token")
        return {"auth_type": "bearer", "token": token}
    username = str(parsed.get("username") or "").strip()
    key = str(parsed.get("key") or "").strip()
    if not username or not _KAGGLE_USERNAME_RE.fullmatch(username):
        raise StudioError("DF618", "Invalid Kaggle username in credentials")
    if not key or any(ch.isspace() or ord(ch) < 32 for ch in key):
        raise StudioError("DF618", "Invalid Kaggle API key in credentials")
    return {"auth_type": "basic", "username": username, "key": key}


def scan_outbound_kaggle_payload(
    *,
    code_text: str,
    metadata: Mapping[str, Any],
    extra_secrets: Sequence[str] = (),
) -> None:
    """Block outbound Kaggle scripts or metadata that contain credentials or `.secrets/` paths."""
    combined = f"{code_text}\n{json.dumps(metadata, ensure_ascii=False, sort_keys=True)}"
    if ".secrets/" in combined or ".secrets\\" in combined:
        raise StudioError("DF618", "Refusing to push Kaggle payload referencing local .secrets/ path")
    for secret in extra_secrets:
        if secret and len(secret) >= 8 and secret in combined:
            raise StudioError("DF618", "Refusing to push Kaggle payload containing an active workspace secret")
    if redact_secret_text(combined) != combined:
        raise StudioError("DF618", "Refusing to push Kaggle payload matching a credential pattern")


def safe_extract_kaggle_zip(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    allow_tier2_pickles: bool = False,
    max_entries: int = KAGGLE_MAX_ZIP_ENTRIES,
    max_total_bytes: int = KAGGLE_MAX_DECLARED_BYTES,
    max_ratio: float = 100.0,
) -> list[Path]:
    """Fail-closed streaming ZIP extraction with zip-slip, symlink, bomb, and pickle guards."""
    archive = Path(archive_path)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    reject_link_ancestors(dest)
    extracted: list[Path] = []
    seen_keys: set[str] = set()

    with zipfile.ZipFile(archive, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise StudioError("DF618", f"Kaggle archive exceeds entry limit ({len(infos)} > {max_entries})")
        declared_total = 0
        for info in infos:
            if info.flag_bits & 1:
                raise StudioError("DF618", f"Encrypted entry forbidden in Kaggle archive: {info.filename!r}")
            raw_name = info.filename
            if raw_name.endswith("/") and info.is_dir():
                continue
            rel = external_relative_path(raw_name)
            rel_posix = rel.as_posix()
            key = destination_key(rel_posix)
            if key in seen_keys:
                raise StudioError("DF618", f"Duplicate/colliding path in Kaggle archive: {rel_posix!r}")
            seen_keys.add(key)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode != 0 and unix_mode not in (stat.S_IFREG, stat.S_IFDIR):
                raise StudioError("DF618", f"Special file/symlink forbidden in Kaggle archive: {rel_posix!r}")
            if info.file_size < 0 or info.compress_size < 0:
                raise StudioError("DF618", f"Invalid member size in Kaggle archive: {rel_posix!r}")
            declared_total += info.file_size
            if declared_total > max_total_bytes:
                raise StudioError("DF618", "Kaggle archive declared size exceeds safety limit")
            if info.file_size > 10 * 1024 * 1024 and info.compress_size > 0:
                if (info.file_size / info.compress_size) > max_ratio:
                    raise StudioError("DF618", f"Suspicious compression ratio in Kaggle archive: {rel_posix!r}")
            suffix = rel.suffix.lower()
            if suffix in _KAGGLE_BLOCKED_CHECKPOINT_EXTS:
                raise StudioError("DF618", f"Executable/code file forbidden in Kaggle output: {rel_posix!r}")
            if suffix in _KAGGLE_PICKLE_EXTS:
                if not allow_tier2_pickles or rel.name.lower() not in _KAGGLE_ALLOWED_TIER2_PICKLE_NAMES:
                    raise StudioError("DF618", f"Pickle/binary weight file blocked in Kaggle output: {rel_posix!r}")

        staging = Path(tempfile.mkdtemp(dir=dest, prefix=".df_kzip_"))
        try:
            reject_link_ancestors(staging)
            actual_total = 0
            staged_files: list[tuple[Path, str]] = []
            for info in infos:
                if info.filename.endswith("/") and info.is_dir():
                    continue
                rel = external_relative_path(info.filename)
                target = contained_destination(staging, rel.as_posix())
                target.parent.mkdir(parents=True, exist_ok=True)
                actual_file = 0
                with zf.open(info, "r") as src, target.open("xb") as dst:
                    while chunk := src.read(KAGGLE_STREAM_CHUNK_BYTES):
                        actual_file += len(chunk)
                        actual_total += len(chunk)
                        if actual_file > info.file_size or actual_total > max_total_bytes:
                            raise StudioError("DF618", f"Kaggle archive stream exceeded safe size limit: {rel.as_posix()!r}")
                        dst.write(chunk)
                if actual_file != info.file_size:
                    raise StudioError("DF618", f"Kaggle archive size mismatch for {rel.as_posix()!r}")
                if rel.suffix.lower() in _KAGGLE_PICKLE_EXTS:
                    findings = scan_pickle_bytes(target.read_bytes())
                    if findings:
                        raise StudioError("DF618", f"Unsafe pickle opcodes detected in {rel.as_posix()!r}")
                staged_files.append((target, rel.as_posix()))

            for src_file, rel_posix in staged_files:
                final_target = contained_destination(dest, rel_posix)
                final_target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src_file, final_target)
                extracted.append(final_target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        else:
            shutil.rmtree(staging, ignore_errors=True)
    return extracted


class _KaggleRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS allowlist and strip credentials on every cross-origin redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        old_parsed = urllib.parse.urlparse(req.full_url)
        new_parsed = _validate_https_host(newurl, allow_transfer=True)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        if (old_parsed.scheme, old_parsed.netloc.lower()) != (new_parsed.scheme, new_parsed.netloc.lower()):
            for hdr in ("Authorization", "Cookie", "X-Kaggle-Api-Token"):
                redirected.headers.pop(hdr, None)
                redirected.unredirected_hdrs.pop(hdr, None)
        return redirected


def _default_kaggle_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, dict[str, str], bytes]:
    _validate_https_host(url, allow_transfer=True)
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    opener = urllib.request.build_opener(_KaggleRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read() if exc.fp is not None else b""
        return int(exc.code), {k.lower(): v for k, v in exc.headers.items()}, err_body


def _read_capped_response(resp: Any, max_bytes: int, message: str) -> bytes:
    """Read a response stream into memory without ever exceeding ``max_bytes``."""
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining = max_bytes + 1 - total
        if remaining <= 0:
            break
        chunk = resp.read(min(65536, remaining))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise StudioError("DF618", message)
        chunks.append(chunk)
    return b"".join(chunks)


def _download_kaggle_bytes(
    url: str,
    headers: dict[str, str],
    *,
    timeout: float,
    max_bytes: int,
) -> tuple[int, dict[str, str], bytes]:
    """Bounded-memory HTTPS download used for untrusted Kaggle output files."""
    _validate_https_host(url, allow_transfer=True)
    req = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(_KaggleRedirectHandler())
    message = f"Kaggle output file exceeds download cap ({max_bytes} bytes)"
    try:
        with opener.open(req, timeout=timeout) as resp:
            response_headers = {k.lower(): v for k, v in resp.headers.items()}
            declared = str(response_headers.get("content-length") or "").strip()
            if declared.isdigit() and int(declared) > max_bytes:
                raise StudioError("DF618", f"Kaggle output file exceeds download cap ({declared} > {max_bytes})")
            return int(resp.status), response_headers, _read_capped_response(resp, max_bytes, message)
    except urllib.error.HTTPError as exc:
        err_body = exc.read(1_048_576) if exc.fp is not None else b""
        return int(exc.code), {k.lower(): v for k, v in exc.headers.items()}, err_body


class KaggleApiClient:
    """Minimal pure-stdlib client for official Kaggle REST API v1."""

    def __init__(
        self,
        *,
        creds: Mapping[str, str],
        transport: KaggleTransport | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self._auth_type = str(creds.get("auth_type") or "")
        self._token = str(creds.get("token") or "")
        self._username = str(creds.get("username") or "")
        self._key = str(creds.get("key") or "")
        self._transport = transport or _default_kaggle_transport
        self._timeout = float(timeout)
        self._max_retries = max(0, int(max_retries))
        self._scrub_list: tuple[str, ...] = tuple(
            v for v in (
                self._token,
                self._key,
                base64.b64encode(f"{self._username}:{self._key}".encode("utf-8")).decode("ascii")
                if self._username and self._key
                else "",
            )
            if v
        )

    def _auth_headers(self) -> dict[str, str]:
        if self._auth_type == "bearer" and self._token:
            return {"Authorization": f"Bearer {self._token}"}
        if self._auth_type == "basic" and self._username and self._key:
            encoded = base64.b64encode(f"{self._username}:{self._key}".encode("utf-8")).decode("ascii")
            return {"Authorization": f"Basic {encoded}"}
        raise StudioError("DF618", "Kaggle credentials are not configured")

    def _scrub(self, text: str) -> str:
        return _scrub_secret_substrings(text, self._scrub_list)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        query: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{KAGGLE_API_BASE}/{path.lstrip('/')}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        _validate_https_host(url, allow_transfer=False)
        headers = {"Accept": "application/json", **self._auth_headers()}
        body: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        last_err = ""
        for attempt in range(self._max_retries + 1):
            status, resp_headers, raw = self._transport(method, url, dict(headers), body, self._timeout)
            if status in (429, 502, 503, 504) and attempt < self._max_retries:
                retry_after_raw = resp_headers.get("retry-after", "")
                try:
                    wait_s = min(30.0, max(1.0, float(retry_after_raw)))
                except ValueError:
                    wait_s = min(15.0, float(2**attempt))
                time.sleep(wait_s)
                continue
            if status in (401, 403):
                raise StudioError("DF618", f"Kaggle authentication failed (HTTP {status})")
            if status >= 400:
                detail = self._scrub(raw.decode("utf-8", "replace")[:400])
                last_err = f"Kaggle API error HTTP {status}: {detail}"
                raise StudioError("DF618", last_err)
            if not raw:
                return {}
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise StudioError("DF618", f"Invalid JSON from Kaggle API: {exc}") from exc
            if isinstance(parsed, list):
                return {"items": parsed}
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        raise StudioError("DF618", last_err or "Kaggle API request failed")

    def probe_auth(self) -> dict[str, Any]:
        data = self._request_json("GET", "/datasets/list", query={"mine": "true", "pageSize": 1})
        return {"authenticated": True, "auth_type": self._auth_type, "sample_count": len(data.get("items", []))}

    def upload_blob(self, file_path: Path, *, filename: str | None = None) -> str:
        name = filename or file_path.name
        if not _KAGGLE_SAFE_FILENAME_RE.fullmatch(name):
            raise StudioError("DF618", f"Unsafe Kaggle upload filename: {name!r}")
        st = file_path.stat()
        resp = self._request_json(
            "POST",
            "/blobs/upload",
            payload={
                "type": "DATASET",
                "name": name,
                "contentLength": int(st.st_size),
                "lastModifiedEpochSeconds": int(st.st_mtime),
            },
        )
        token = str(resp.get("token") or "").strip()
        create_url = str(resp.get("createUrl") or "").strip()
        if not token or not create_url:
            raise StudioError("DF618", "Kaggle blob upload response missing token or createUrl")
        _validate_https_host(create_url, allow_transfer=True)
        # Never forward Kaggle Authorization header to signed GCS storage URL!
        data = file_path.read_bytes()
        status, _, err_raw = self._transport(
            "PUT",
            create_url,
            {"Content-Type": "application/octet-stream", "Content-Length": str(len(data))},
            data,
            max(self._timeout, 120.0),
        )
        if status >= 400:
            detail = self._scrub(err_raw.decode("utf-8", "replace")[:300])
            raise StudioError("DF618", f"Kaggle blob PUT failed (HTTP {status}): {detail}")
        return token

    def get_dataset_status(self, owner: str, slug: str) -> dict[str, Any]:
        return self._request_json("GET", f"/datasets/status/{owner}/{slug}")

    def push_private_dataset(
        self,
        *,
        owner: str,
        slug: str,
        files: Sequence[tuple[str, Path]],
        version_notes: str = "DataForge Studio staging snapshot",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        file_entries: list[dict[str, str]] = []
        for name, path in files:
            if cancel_event is not None and cancel_event.is_set():
                raise StudioError("DF618", "Cancelled before Kaggle dataset upload completed")
            tok = self.upload_blob(path, filename=name)
            file_entries.append({"token": tok})

        exists = False
        try:
            existing = self.get_dataset_status(owner, slug)
            if existing:
                if existing.get("isPrivate") is False or existing.get("is_private") is False:
                    raise StudioError(
                        "DF618",
                        f"Refusing to overwrite existing public Kaggle dataset {owner}/{slug}",
                    )
                exists = True
        except StudioError as exc:
            if "HTTP 404" not in str(exc):
                raise

        if exists:
            payload = _assert_private_payload({
                "versionNotes": version_notes,
                "files": file_entries,
                "deleteOldVersions": False,
                "convertToCsv": False,
            })
            resp = self._request_json("POST", f"/datasets/create/version/{owner}/{slug}", payload=payload)
        else:
            payload = _assert_private_payload({
                "title": f"DataForge {slug}",
                "slug": slug,
                "ownerSlug": owner,
                "licenses": [{"name": "other"}],
                "files": file_entries,
                "convertToCsv": False,
            })
            resp = self._request_json("POST", "/datasets/create/new", payload=payload)
        _verify_private_response(resp, resource_label=f"dataset {owner}/{slug}")
        return {"ref": f"{owner}/{slug}", "response": resp}

    def push_private_kernel(
        self,
        *,
        owner: str,
        slug: str,
        code_text: str,
        dataset_sources: Sequence[str],
        spec_id: str,
        enable_internet: bool,
        title: str | None = None,
        extra_secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        spec = _spec_by_id(spec_id)
        payload = _assert_private_payload({
            "slug": f"{owner}/{slug}",
            "newTitle": title or f"DataForge {slug}",
            "language": "python",
            "kernelType": "script",
            "enableGpu": True,
            "enableInternet": bool(enable_internet),
            "datasetDataSources": list(dataset_sources),
            "competitionDataSources": [],
            "kernelDataSources": [],
            "modelDataSources": [],
            "machineShape": spec["machine_shape"],
            "accelerator": spec["accelerator"],
            "text": code_text,
        })
        scan_outbound_kaggle_payload(
            code_text=code_text,
            metadata={k: v for k, v in payload.items() if k != "text"},
            extra_secrets=(*self._scrub_list, *extra_secrets),
        )
        resp = self._request_json("POST", "/kernels/push", payload=payload)
        _verify_private_response(resp, resource_label=f"kernel {owner}/{slug}")
        return {
            "ref": str(resp.get("ref") or f"{owner}/{slug}"),
            "version_number": resp.get("versionNumber"),
            "url": str(resp.get("url") or f"https://www.kaggle.com/code/{owner}/{slug}"),
        }

    def get_kernel_status(self, owner: str, slug: str) -> dict[str, Any]:
        return self._request_json("GET", "/kernels/status", query={"userName": owner, "kernelSlug": slug})

    def list_kernel_outputs(self, owner: str, slug: str) -> dict[str, Any]:
        return self._request_json("GET", "/kernels/output", query={"userName": owner, "kernelSlug": slug})

    def download_output_file(
        self,
        url: str,
        dest_path: Path,
        *,
        max_bytes: int = KAGGLE_MAX_OUTPUT_DOWNLOAD_BYTES,
    ) -> tuple[Path, str, int]:
        _validate_https_host(url, allow_transfer=True)
        # Never send Kaggle Authorization header to signed storage URLs
        parsed = urllib.parse.urlparse(url)
        headers = self._auth_headers() if (parsed.hostname or "").lower() in KAGGLE_ALLOWED_API_HOSTS else {}
        timeout = max(self._timeout, 120.0)
        if self._transport is _default_kaggle_transport:
            status, _, raw = _download_kaggle_bytes(url, headers, timeout=timeout, max_bytes=max_bytes)
        else:
            status, _, raw = self._transport("GET", url, headers, None, timeout)
        if status >= 400:
            raise StudioError("DF618", f"Kaggle output download failed (HTTP {status})")
        if len(raw) > max_bytes:
            raise StudioError("DF618", f"Kaggle output file exceeds download cap ({len(raw)} > {max_bytes})")
        dest_path = Path(dest_path)
        atomic_write_bytes(dest_path, raw)
        return dest_path, f"sha256:{hashlib.sha256(raw).hexdigest()}", len(raw)


def wrap_kaggle_runner_script(
    script: str,
    *,
    dataset_slug: str,
    max_wall_clock_seconds: int = 40500,
    pin_single_gpu: bool = True,
) -> str:
    """Wrap a DataForge training script with Kaggle isolation, single-GPU pin, and dual-sink events."""
    pin_line = 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"\n' if pin_single_gpu else ""
    prelude = (
        "import os, sys, time, json, zipfile, stat\n"
        "from pathlib import Path\n"
        "PROCESS_START_MONOTONIC = time.monotonic()\n"
        f"{pin_line}"
        'os.environ.setdefault("HF_HOME", "/kaggle/temp/huggingface")\n'
        'os.environ.setdefault("HF_DATASETS_CACHE", "/kaggle/temp/datasets_cache")\n'
        'os.environ.setdefault("TORCH_HOME", "/kaggle/temp/torch_cache")\n'
        'os.environ.setdefault("TMPDIR", "/kaggle/temp/tmp")\n'
        'for _d in ("/kaggle/temp/huggingface", "/kaggle/temp/datasets_cache", "/kaggle/temp/torch_cache", "/kaggle/temp/tmp", "/kaggle/working"):\n'
        "    Path(_d).mkdir(parents=True, exist_ok=True)\n"
        f'_DF_EVENTS_FILE = Path("/kaggle/working/dataforge_events.jsonl")\n'
        "def _df_kaggle_emit_hook(line: str) -> None:\n"
        '    if line.startswith("DATAFORGE_EVENT:"):\n'
        '        with _DF_EVENTS_FILE.open("a", encoding="utf-8") as _ef:\n'
        '            _ef.write(line.rstrip("\\n") + "\\n")\n'
        f'_DF_MAX_WALL_CLOCK_SECONDS = {int(max_wall_clock_seconds)}\n'
        f'_DF_KAGGLE_INPUT_DIR = Path("/kaggle/input/{dataset_slug}")\n'
        "\n"
    )
    return prelude + script


class KaggleComputeBackend:
    """``ComputeBackend`` executing detached batch GPU kernels via official Kaggle REST API."""

    name = "kaggle_api"

    def __init__(
        self,
        *,
        get_kaggle_config: Callable[[], KaggleConfig],
        secret_vault: WorkspaceSecretVault,
        client_factory: Callable[[Mapping[str, str]], KaggleApiClient] | None = None,
        transport: KaggleTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._get_config = get_kaggle_config
        self._secret_vault = secret_vault
        self._client_factory = client_factory
        self._transport = transport
        self._sleep = sleep_fn

    def _build_client(self) -> tuple[KaggleApiClient, KaggleConfig]:
        cfg = self._get_config()
        if not cfg.is_configured():
            raise StudioError("DF618", "Kaggle username is not configured")
        secret_opt = self._secret_vault.get_secret(SECRET_KAGGLE_CREDENTIALS)
        if secret_opt is None:
            raise StudioError("DF618", "Kaggle credentials are not stored in OS Keyring (slot: kaggle_credentials)")
        with secret_opt as raw:
            creds = _parse_kaggle_credentials(raw.reveal_str())
        if creds.get("auth_type") == "basic" and creds.get("username") != cfg.username:
            raise StudioError("DF618", "Kaggle Keyring username does not match configured Kaggle username")
        factory = self._client_factory or (lambda c: KaggleApiClient(creds=c, transport=self._transport))
        return factory(creds), cfg

    def probe(self) -> dict[str, Any]:
        cfg = self._get_config()
        has_creds = self._secret_vault.has_secret(SECRET_KAGGLE_CREDENTIALS)
        if not cfg.is_configured() or not has_creds:
            return {
                "backend": self.name,
                "ready": False,
                "username": cfg.username,
                "has_credentials": has_creds,
                "specs": [dict(s) for s in DEFAULT_KAGGLE_SPECS],
                "warning": "Configure Kaggle username and store credentials in OS Keyring.",
            }
        client, cfg = self._build_client()
        auth_info = client.probe_auth()
        return {
            "backend": self.name,
            "ready": True,
            "username": cfg.username,
            "has_credentials": True,
            "auth_type": auth_info.get("auth_type"),
            "specs": [dict(s) for s in DEFAULT_KAGGLE_SPECS],
            "note": "Batch GPU execution on Kaggle (no live stdout streaming; outputs & loss curves import on completion/checkpoint).",
        }

    def launch(self, request: ComputeLaunchRequest) -> dict[str, Any]:
        client, cfg = self._build_client()
        spec_id = request.runtime_spec or cfg.default_spec
        spec = _spec_by_id(spec_id)
        if request.on_stage:
            request.on_stage("probing_kaggle")

        # Concurrency guard: never overwrite an active kernel on the same slug
        with contextlib.suppress(StudioError):
            cur = client.get_kernel_status(cfg.username, cfg.kernel_slug)
            cur_status = str(cur.get("status") or "").strip().lower()
            if cur_status in {"queued", "running"}:
                raise StudioError(
                    "DF618",
                    f"Kaggle kernel {cfg.username}/{cfg.kernel_slug} is currently {cur_status}; wait or pick another slug",
                )

        if request.on_stage:
            request.on_stage("uploading_dataset")
        stage_dir = Path(tempfile.mkdtemp(prefix="df_kaggle_stage_"))
        try:
            files_to_push: list[tuple[str, Path]] = []
            for name, payload in request.uploads:
                safe_name = Path(name).name
                if not _KAGGLE_SAFE_FILENAME_RE.fullmatch(safe_name):
                    raise StudioError("DF618", f"Unsafe Kaggle dataset filename: {safe_name!r}")
                if isinstance(payload, Path):
                    files_to_push.append((safe_name, payload))
                else:
                    dest = stage_dir / safe_name
                    dest.write_bytes(payload)
                    files_to_push.append((safe_name, dest))

            manifest_path = stage_dir / "input_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "job_tag": request.job_tag,
                        "spec_id": spec["spec_id"],
                        "created_at": utc_now_iso(),
                        "files": [name for name, _ in files_to_push],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            files_to_push.append(("input_manifest.json", manifest_path))
            ds_res = client.push_private_dataset(
                owner=cfg.username,
                slug=cfg.dataset_slug,
                files=files_to_push,
                cancel_event=request.cancel_event,
            )
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

        if request.on_stage:
            request.on_stage("allocating_gpu")
        wrapped_script = wrap_kaggle_runner_script(
            request.script,
            dataset_slug=cfg.dataset_slug,
            max_wall_clock_seconds=cfg.max_wall_clock_seconds,
            pin_single_gpu=True,
        )
        pushed = client.push_private_kernel(
            owner=cfg.username,
            slug=cfg.kernel_slug,
            code_text=wrapped_script,
            dataset_sources=[ds_res["ref"]],
            spec_id=spec["spec_id"],
            enable_internet=cfg.enable_internet,
        )
        kaggle_meta = {
            "kernel_ref": pushed["ref"],
            "kernel_slug": cfg.kernel_slug,
            "username": cfg.username,
            "kernel_version": pushed.get("version_number"),
            "dataset_ref": ds_res["ref"],
            "machine_shape": spec["machine_shape"],
            "spec_id": spec["spec_id"],
            "url": pushed["url"],
            "pushed_at": utc_now_iso(),
            "max_wall_clock_seconds": cfg.max_wall_clock_seconds,
        }
        if request.on_event:
            request.on_event({"event": "kaggle_pushed", "kaggle": kaggle_meta})

        return self._poll_until_terminal(
            client=client,
            owner=cfg.username,
            slug=cfg.kernel_slug,
            download_dir=request.download_dir,
            poll_interval_s=cfg.poll_interval_seconds,
            max_wall_clock_s=cfg.max_wall_clock_seconds,
            on_stage=request.on_stage,
            on_event=request.on_event,
            cancel_event=request.cancel_event,
            kaggle_meta=kaggle_meta,
        )

    def _poll_until_terminal(
        self,
        *,
        client: KaggleApiClient,
        owner: str,
        slug: str,
        download_dir: Path | None,
        poll_interval_s: int,
        max_wall_clock_s: int,
        on_stage: Callable[[str], None] | None,
        on_event: Callable[[dict[str, Any]], None] | None,
        cancel_event: threading.Event | None,
        kaggle_meta: dict[str, Any],
    ) -> dict[str, Any]:
        started = time.monotonic()
        poll_count = 0
        final_status = "unknown"
        failure_message = ""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return {
                    "ok": False,
                    "cancelled": True,
                    "kaggle_status": "cancel_requested",
                    "kaggle_cancel_note": (
                        "Local monitoring detached. Kaggle's REST API may not immediately terminate running "
                        "kernels; check the Kaggle notebook URL to ensure GPU quota stops."
                    ),
                    "kaggle": kaggle_meta,
                    "events": [],
                    "artifacts": {},
                }
            st = client.get_kernel_status(owner, slug)
            poll_count += 1
            raw_status = str(st.get("status") or "").strip().lower()
            failure_message = client._scrub(str(st.get("failureMessage") or ""))
            elapsed_s = round(time.monotonic() - started, 1)
            if on_stage:
                if raw_status == "queued":
                    on_stage("queued")
                elif raw_status == "running":
                    on_stage("running_training")
            if on_event:
                on_event({
                    "event": "kaggle_poll",
                    "kaggle_status": raw_status or "unknown",
                    "elapsed_s": elapsed_s,
                    "max_wall_clock_seconds": max_wall_clock_s,
                    "poll_count": poll_count,
                })
            if raw_status in _KAGGLE_TERMINAL_STATES:
                final_status = raw_status
                break
            delay = min(60.0, float(poll_interval_s) * (1.0 if poll_count < 6 else 1.5))
            self._sleep(delay)

        if on_stage:
            on_stage("downloading_artifacts")
        downloaded: dict[str, str] = {}
        events: list[dict[str, Any]] = []
        if download_dir is not None:
            download_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(StudioError):
                out_info = client.list_kernel_outputs(owner, slug)
                log_text = client._scrub(str(out_info.get("log") or ""))
                if log_text:
                    log_path = download_dir / "kaggle_kernel.log"
                    atomic_write_text(log_path, log_text)
                    downloaded["kaggle_log"] = str(log_path)
                    events.extend(parse_dataforge_events(log_text))
                for file_item in out_info.get("files") or []:
                    if not isinstance(file_item, Mapping):
                        continue
                    fname = str(file_item.get("fileName") or "").strip()
                    furl = str(file_item.get("url") or "").strip()
                    if not fname or not furl:
                        continue
                    rel = external_relative_path(fname)
                    dest = contained_destination(download_dir, rel.as_posix())
                    client.download_output_file(furl, dest)
                    if rel.name == "dataforge_events.jsonl":
                        raw_ev = client._scrub(dest.read_text(encoding="utf-8", errors="replace"))
                        events = parse_dataforge_events(raw_ev)
                    elif rel.name == "checkpoint_latest.zip":
                        downloaded["checkpoint_zip"] = str(dest)
                    elif rel.name.endswith("_adapter.zip"):
                        downloaded["adapter_zip"] = str(dest)
                    elif rel.name == "training_summary.json":
                        downloaded["summary"] = str(dest)
        if on_event:
            for ev in events:
                on_event(ev)
        return {
            "ok": final_status == "complete",
            "kaggle_status": final_status,
            "error": failure_message if final_status != "complete" else "",
            "kaggle": kaggle_meta,
            "events": events,
            "downloaded": downloaded,
        }

    def poll_remote_run(self, *, owner: str, slug: str) -> dict[str, Any]:
        client, _ = self._build_client()
        st = client.get_kernel_status(owner, slug)
        return {
            "kernel_ref": f"{owner}/{slug}",
            "status": str(st.get("status") or "").strip().lower() or "unknown",
            "failure_message": client._scrub(str(st.get("failureMessage") or "")),
            "polled_at": utc_now_iso(),
        }

    def reattach_remote_run(
        self,
        *,
        owner: str,
        slug: str,
        download_dir: Path | None,
        on_stage: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        kaggle_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        client, cfg = self._build_client()
        return self._poll_until_terminal(
            client=client,
            owner=owner,
            slug=slug,
            download_dir=download_dir,
            poll_interval_s=cfg.poll_interval_seconds,
            max_wall_clock_s=cfg.max_wall_clock_seconds,
            on_stage=on_stage,
            on_event=on_event,
            cancel_event=cancel_event,
            kaggle_meta=dict(kaggle_meta or {"kernel_ref": f"{owner}/{slug}", "username": owner, "kernel_slug": slug}),
        )

    def cancel(self, handle: ComputeRunHandle) -> bool:
        handle.cancel_event.set()
        return True
