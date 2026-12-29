"""Pure-stdlib Hugging Face Hub client (Track 3.5: Search/Pull safetensors + Push + Model Card)."""

from __future__ import annotations

import base64
import concurrent.futures
import errno
import hashlib
import http.client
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
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.plugins.url_transport import PublicHTTPSHandler
from dataforge_workbench.security.paths import (
    reject_link_ancestors,
    contained_destination,
    destination_key,
    external_relative_path,
    is_link_metadata,
    snapshot_artifact,
)
from dataforge_workbench.security.secrets import redact_secret_text
from dataforge_workbench.security.supply_chain import (
    UNSAFE_WEIGHT_EXTENSIONS,
    assert_model_artifact_safe,
    validate_hf_revision,
)
from dataforge_workbench.state import LocalFileLock
from dataforge_workbench.studio.gguf_library import _layout, free_disk_bytes, reuse_gguf
from dataforge_workbench.studio.hf_catalog import (
    _complete_gguf_shard_group,
    cancel_download,
    gguf_shard_group,
    hf_file_size,
    list_downloads,
    parse_gguf_quant,
    recommend_gguf_quant,
    record_download_state,
    staging_prefix,
)
from dataforge_workbench.studio.models import StudioError, utc_now_iso


class _StreamInterrupted(Exception):
    """Retry only transport errors, never local filesystem errors."""


HF_HUB_BASE_URL = "https://huggingface.co"
HF_ALLOWED_API_HOSTS = frozenset({"huggingface.co", "www.huggingface.co"})
HF_ALLOWED_AVATAR_HOSTS = frozenset({"cdn-avatars.huggingface.co", "huggingface.co", "www.huggingface.co"})
HF_MAX_AVATAR_BYTES = 131_072
HF_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
HF_MAX_JSON_BYTES = 16 * 1024 * 1024
HF_MAX_METADATA_BYTES = 128 * 1024 * 1024
HF_MAX_FILE_BYTES = 128 * 1024 ** 3
HF_MAX_REPOSITORY_BYTES = 512 * 1024 ** 3
HF_MAX_REPOSITORY_FILES = 10_000
HF_ARTIFACT_KINDS = frozenset({"lora_adapter", "steering_vector", "gguf", "hf_merged"})

HF_SAFE_MODEL_EXACT_FILES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "sentencepiece.bpe.model",
        "tokenizer.model",
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
        "adapter_config.json",
        "preprocessor_config.json",
        "README.md",
        "LICENSE",
        "LICENSE.txt",
        "LICENSE.md",
        "NOTICE",
    }
)
HF_SAFE_DATASET_EXTENSIONS = frozenset({".jsonl", ".json", ".parquet", ".csv", ".tsv", ".txt", ".md"})
HF_BLOCKED_CODE_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyc",
        ".pyo",
        ".sh",
        ".bash",
        ".zsh",
        ".bat",
        ".cmd",
        ".ps1",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
    }
)

_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_AUTHOR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_LICENSE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HF_AVATAR_CACHE: OrderedDict[str, str] = OrderedDict()
_HF_AVATAR_CACHE_MAX = 256
_HF_AVATAR_LOCK = threading.Lock()
_LIBRARY_BY_KIND = {
    "lora_adapter": "peft",
    "gguf": "gguf",
    "hf_merged": "transformers",
    "steering_vector": "transformers",
}


def _detect_image_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return ""


def _validate_https_url(url: str) -> urllib.parse.ParseResult:
    try:
        parsed = urllib.parse.urlparse(url)
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or (parsed.port is not None and not 1 <= parsed.port <= 65535)
            or any(char.isspace() or ord(char) < 32 for char in url)
            or "\\" in parsed.netloc
        ):
            raise ValueError("invalid HTTPS URL")
    except ValueError:
        raise StudioError("DF618", "Hugging Face request URL must use HTTPS with a valid authority") from None
    return parsed


def _origin(url: str) -> tuple[str, str, int]:
    parsed = _validate_https_url(url)
    return parsed.scheme.lower(), (parsed.hostname or "").lower(), parsed.port or 443


def mask_hf_token(token: str | None) -> str:
    """Return a non-sensitive masked preview of a Hugging Face access token."""
    cleaned = str(token or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 10:
        return "****"
    prefix = cleaned[:3] if cleaned.startswith("hf_") else ""
    return f"{prefix}****...{cleaned[-4:]}"


def validate_hf_repo_id(repo_id: str) -> str:
    """Validate and normalize a Hugging Face Hub repository ID (`owner/name` or `name`)."""
    cleaned = str(repo_id or "").strip()
    if not cleaned or len(cleaned) > 128 or "\x00" in cleaned or "\\" in cleaned:
        raise StudioError("DF618", "repo_id must be a valid Hugging Face repository ID")
    parts = cleaned.split("/")
    if len(parts) not in {1, 2}:
        raise StudioError("DF618", "repo_id must have format 'owner/name' or 'model-name'")
    for part in parts:
        if part in {".", ".."} or ".." in part or _REPO_SEGMENT_RE.fullmatch(part) is None:
            raise StudioError("DF618", f"Invalid Hugging Face repository segment: {part!r}")
    return cleaned


def _validate_hf_branch(branch: str) -> str:
    cleaned = str(branch or "main").strip() or "main"
    if ".." in cleaned or cleaned.endswith("/") or _BRANCH_RE.fullmatch(cleaned) is None:
        raise StudioError("DF618", "branch must be a valid branch name")
    return cleaned


def _validate_rfilename(rfilename: str) -> PurePosixPath:
    try:
        return external_relative_path(str(rfilename or ""))
    except ValueError:
        raise StudioError("DF618", f"Unsafe Hugging Face repository file path: {rfilename!r}") from None


def classify_hf_repo_file(rfilename: str, *, kind: str = "model") -> tuple[bool, str]:
    """Decide whether a Hugging Face file is safe to download under Track 1.2 policy."""
    posix = _validate_rfilename(rfilename)
    name = posix.name
    lower_name = name.lower()
    suffix = posix.suffix.lower()

    if lower_name.startswith(".git") and lower_name != ".gitattributes":
        return False, "hidden_git_file"
    if suffix in HF_BLOCKED_CODE_EXTENSIONS:
        return False, "remote_code_blocked"
    if suffix in UNSAFE_WEIGHT_EXTENSIONS:
        return False, "unsafe_weight_format"

    if kind == "model":
        if lower_name.endswith((".safetensors", ".safetensors.index.json")):
            return True, "safetensors"
        if lower_name.endswith(".gguf"):
            return True, "gguf"
        if name in HF_SAFE_MODEL_EXACT_FILES or lower_name.startswith("license"):
            return True, "safe_config"
        return False, "unsupported_file"

    if kind == "dataset":
        if (
            suffix in HF_SAFE_DATASET_EXTENSIONS
            or name in {"README.md", "LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE"}
            or lower_name.startswith("license")
        ):
            return True, "dataset_file"
        return False, "unsupported_file"

    raise StudioError("DF618", "kind must be 'model' or 'dataset'")


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS and bind Authorization to trusted scheme/host/port origins."""

    def __init__(self, *, allowed_auth_hosts: frozenset[str], enforce_https: bool = True,
                 allowed_auth_origins: frozenset[tuple[str, str, int]] | None = None) -> None:
        super().__init__()
        self._allowed_auth_origins = allowed_auth_origins or frozenset(("https", host, 443) for host in allowed_auth_hosts)
        self._enforce_https = enforce_https

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Mapping[str, str],
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        parsed_new = urllib.parse.urlparse(redirected.full_url)
        if self._enforce_https and parsed_new.scheme.lower() != "https":
            raise StudioError("DF618", "Blocked non-HTTPS Hugging Face redirect")
        if self._enforce_https:
            _validate_https_url(redirected.full_url)
        target_origin = (parsed_new.scheme.lower(), (parsed_new.hostname or "").lower(), parsed_new.port or 443)
        if target_origin not in self._allowed_auth_origins:
            for key in list(redirected.headers.keys()):
                if key.lower() == "authorization":
                    redirected.headers.pop(key, None)
            for key in list(redirected.unredirected_hdrs.keys()):
                if key.lower() == "authorization":
                    redirected.unredirected_hdrs.pop(key, None)
        return redirected


@dataclass(frozen=True)
class _PreparedUploadFile:
    rfilename: str
    path: Path | None
    raw_bytes: bytes | None
    size: int
    sha256: str
    sample_b64: str


def _prepare_upload_file(rfilename: str, source: Path | bytes) -> _PreparedUploadFile:
    posix = _validate_rfilename(rfilename)
    clean_name = posix.as_posix()
    digest = hashlib.sha256()
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        digest.update(raw)
        return _PreparedUploadFile(
            rfilename=clean_name,
            path=None,
            raw_bytes=raw,
            size=len(raw),
            sha256=digest.hexdigest(),
            sample_b64=base64.b64encode(raw[:512]).decode("ascii"),
        )
    file_path = Path(source)
    if file_path.is_symlink() or not file_path.is_file():
        raise StudioError("DF618", f"Upload source must be a regular non-symlink file: {clean_name}")
    sample = b""
    total = 0
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(HF_DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            if total == 0:
                sample = chunk[:512]
            digest.update(chunk)
            total += len(chunk)
    return _PreparedUploadFile(
        rfilename=clean_name,
        path=file_path,
        raw_bytes=None,
        size=total,
        sha256=digest.hexdigest(),
        sample_b64=base64.b64encode(sample).decode("ascii"),
    )


def _format_yaml_scalar(value: str) -> str:
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def generate_hf_model_card(
    *,
    repo_id: str,
    artifact_kind: str,
    base_model: str = "",
    license_id: str = "apache-2.0",
    run_record: Mapping[str, Any] | None = None,
    vector_record: Mapping[str, Any] | None = None,
    files: Sequence[tuple[str, int]] = (),
    extra_notes: str = "",
) -> str:
    """Generate a Hugging Face `README.md` Model Card with YAML frontmatter and secret redaction."""
    if artifact_kind not in HF_ARTIFACT_KINDS:
        raise StudioError("DF618", f"Unsupported artifact_kind: {artifact_kind}")
    clean_repo = validate_hf_repo_id(repo_id)
    clean_license = str(license_id or "apache-2.0").strip() or "apache-2.0"
    if _LICENSE_RE.fullmatch(clean_license) is None:
        clean_license = "other"

    run_dict = dict(run_record or {})
    vec_dict = dict(vector_record or {})
    resolved_base = str(
        base_model
        or run_dict.get("base_model")
        or vec_dict.get("base_model")
        or ""
    ).strip()

    tags = ["dataforge", artifact_kind.replace("_", "-")]
    if artifact_kind == "lora_adapter":
        tags.append("lora")
    elif artifact_kind == "steering_vector":
        tags.append("activation-steering")
    elif artifact_kind == "gguf":
        tags.append("quantized")

    lines = [
        "---",
        f"license: {_format_yaml_scalar(clean_license)}",
        f"library_name: {_format_yaml_scalar(_LIBRARY_BY_KIND[artifact_kind])}",
    ]
    if resolved_base:
        lines.append(f"base_model: {_format_yaml_scalar(resolved_base)}")
    lines.append("tags:")
    for tag in tags:
        lines.append(f"  - {_format_yaml_scalar(tag)}")
    lines.extend(["---", "", f"# {clean_repo}", ""])

    kind_titles = {
        "lora_adapter": "LoRA Adapter",
        "steering_vector": "Contrastive Steering Vector",
        "gguf": "Quantized GGUF Model",
        "hf_merged": "Merged Hugging Face Safetensors Model",
    }
    lines.append(
        f"Produced with **DataForge Studio** (`{kind_titles[artifact_kind]}`)."
    )
    if resolved_base:
        lines.append(f"- **Base model:** `{resolved_base}`")
    lines.append(f"- **Artifact kind:** `{artifact_kind}`")
    lines.append(f"- **License:** `{clean_license}`")
    lines.append(f"- **Generated at:** `{utc_now_iso()}`")
    lines.append("")

    config_rows: list[tuple[str, str]] = []
    for key in (
        "run_id",
        "execution_mode",
        "runtime_spec",
        "epochs",
        "lora_r",
        "learning_rate",
        "lisa_layers",
        "export_format",
        "bake_mode",
        "alpha",
    ):
        val = run_dict.get(key)
        if val not in (None, "", []):
            config_rows.append((key, str(val)))
    for key in ("vector_id", "trait_name", "layer_index", "layer_fraction", "pair_count"):
        val = vec_dict.get(key)
        if val not in (None, "", []):
            config_rows.append((key, str(val)))

    if config_rows:
        lines.extend(["## Configuration", "", "| Parameter | Value |", "| :--- | :--- |"])
        for k, v in config_rows:
            lines.append(f"| `{k}` | `{v}` |")
        lines.append("")

    metrics = run_dict.get("metrics") if isinstance(run_dict.get("metrics"), Mapping) else {}
    metric_rows: list[tuple[str, str]] = []
    if run_dict.get("train_loss") not in (None, ""):
        metric_rows.append(("train_loss", str(run_dict["train_loss"])))
    for mk, mv in sorted(metrics.items()):
        if mv not in (None, ""):
            metric_rows.append((str(mk), str(mv)))
    if metric_rows:
        lines.extend(["## Evaluation & Metrics", "", "| Metric | Value |", "| :--- | :--- |"])
        for k, v in metric_rows:
            lines.append(f"| `{k}` | `{v}` |")
        lines.append("")

    if files:
        lines.extend(["## Included Files", "", "| File | Size (bytes) |", "| :--- | ---: |"])
        for fname, fsize in files:
            lines.append(f"| `{fname}` | {int(fsize)} |")
        lines.append("")

    if extra_notes.strip():
        lines.extend(["## Notes", "", extra_notes.strip(), ""])

    lines.extend(
        [
            "## Supply-Chain & Security Verification",
            "",
            "- Verified locally by DataForge (`safetensors` / `GGUF` / config inspection; `trust_remote_code=False`).",
            "- Sensitive credentials and local paths are automatically redacted prior to publishing.",
            "",
        ]
    )
    return redact_secret_text("\n".join(lines))


class HuggingFaceHubClient:
    """Pure-stdlib HTTPS client for Hugging Face Hub Search, Pinned-SHA Pull, and Push."""

    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str = HF_HUB_BASE_URL,
        opener: Callable[..., Any] | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        cleaned_base = str(base_url or HF_HUB_BASE_URL).rstrip("/")
        parsed = _validate_https_url(cleaned_base)
        self._token = str(token or "").strip()
        self.base_url = cleaned_base
        self._base_host = (parsed.hostname or "huggingface.co").lower()
        self._auth_origins = frozenset(
            {("https", host, 443) for host in HF_ALLOWED_API_HOSTS} | {_origin(cleaned_base)}
        )
        self._timeout_s = float(timeout_s)
        self._custom_opener = opener is not None
        self._local_avatar_cache: dict[str, str] = {}
        if opener is not None:
            self._opener = self._download_opener = opener
            self._avatar_opener = opener
        else:
            allowed_hosts = frozenset(set(HF_ALLOWED_API_HOSTS) | {self._base_host})
            handler = _StripAuthRedirectHandler(
                allowed_auth_hosts=allowed_hosts,
                allowed_auth_origins=self._auth_origins,
                enforce_https=True,
            )
            url_opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}), PublicHTTPSHandler(), handler
            )
            self._opener = lambda req: url_opener.open(req, timeout=self._timeout_s)
            self._download_opener = lambda req: url_opener.open(req, timeout=min(18, self._timeout_s))
            self._avatar_opener = lambda req: url_opener.open(req, timeout=2.5)

    def __repr__(self) -> str:
        return f"HuggingFaceHubClient(base_url={self.base_url!r}, authenticated={bool(self._token)})"

    def _auth_headers(self, url: str) -> dict[str, str]:
        headers = {"User-Agent": "DataForge-Studio/1.0.0", "Accept": "application/json"}
        if self._token and _origin(url) in self._auth_origins:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _open_request(
        self,
        url: str,
        *,
        method: str = "GET",
        data: Any = None,
        headers: Mapping[str, str] | None = None,
        include_auth: bool = True,
        streaming: bool = False,
    ) -> Any:
        _validate_https_url(url)
        merged = self._auth_headers(url) if include_auth else {"User-Agent": "DataForge-Studio/1.0.0"}
        if headers:
            merged.update(headers)
        req = urllib.request.Request(url, data=data, headers=merged, method=method)
        try:
            return (self._download_opener if streaming else self._opener)(req)
        except StudioError:
            raise
        except PluginError as exc:
            if streaming and exc.kind in {"timeout", "operation_failed"}:
                raise _StreamInterrupted from None
            raise StudioError("DF618", "Blocked unsafe or unreachable Hugging Face network destination") from None
        except urllib.error.HTTPError as exc:
            # Error bodies, reasons and signed URLs can echo credentials verbatim.
            safe_detail = f"HTTP {exc.code}"
            exc.close()
            if exc.code in {401, 403}:
                raise StudioError("DF618", f"Hugging Face authentication or access denied ({safe_detail})") from None
            raise StudioError("DF099", f"Hugging Face Hub request failed ({safe_detail})") from None
        except (OSError, http.client.IncompleteRead, ValueError) as exc:
            if streaming and not isinstance(exc, ValueError):
                raise _StreamInterrupted from None
            raise StudioError("DF099", "Hugging Face Hub network request failed") from None

    def _request_json(
        self,
        path_or_url: str,
        *,
        method: str = "GET",
        payload: Any = None,
        raw_body: bytes | None = None,
        content_type: str = "application/json",
        allow_conflict: bool = False,
        include_auth: bool = True,
        response_links: list[str] | None = None,
    ) -> Any:
        url = (
            path_or_url
            if path_or_url.startswith(("http://", "https://"))
            else f"{self.base_url}{path_or_url}"
        )
        headers: dict[str, str] = {}
        body = raw_body
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = content_type
        elif raw_body is not None:
            headers["Content-Type"] = content_type

        try:
            with self._open_request(
                url,
                method=method,
                data=body,
                headers=headers,
                include_auth=include_auth,
            ) as resp:
                if response_links is not None:
                    response_links.append((getattr(resp, "headers", None) or {}).get("Link", ""))
                raw = resp.read(HF_MAX_JSON_BYTES + 1)
                if len(raw) > HF_MAX_JSON_BYTES:
                    raise StudioError("DF618", "Hugging Face response exceeds byte limit")
        except StudioError as exc:
            if allow_conflict and "HTTP 409" in exc.message:
                return {"already_exists": True}
            raise

        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": redact_secret_text(text[:512])}

    def whoami(self) -> dict[str, Any]:
        """Validate the configured Hugging Face access token against `/api/whoami-v2`."""
        if not self._token:
            raise StudioError("DF618", "Hugging Face access token is not configured")
        data = self._request_json("/api/whoami-v2")
        if not isinstance(data, dict):
            raise StudioError("DF099", "Unexpected response from Hugging Face whoami endpoint")
        orgs = [
            str(item.get("name", ""))
            for item in data.get("orgs", [])
            if isinstance(item, Mapping) and item.get("name")
        ]
        auth_info = data.get("auth") if isinstance(data.get("auth"), Mapping) else {}
        return {
            "authenticated": True,
            "username": str(data.get("name") or data.get("username") or ""),
            "fullname": str(data.get("fullname") or ""),
            "auth_type": str(auth_info.get("type") or data.get("type") or "access_token"),
            "orgs": orgs,
        }

    def _fetch_author_avatar_data_url(self, author: str) -> str:
        clean_author = str(author or "").strip()
        if not clean_author or clean_author in {".", ".."} or ".." in clean_author:
            return ""
        if _AUTHOR_NAME_RE.fullmatch(clean_author) is None:
            return ""
        if self._custom_opener:
            if clean_author in self._local_avatar_cache:
                return self._local_avatar_cache[clean_author]
        else:
            with _HF_AVATAR_LOCK:
                cached = _HF_AVATAR_CACHE.get(clean_author)
                if cached is not None:
                    _HF_AVATAR_CACHE.move_to_end(clean_author)
                    return cached

        encoded_author = urllib.parse.quote(clean_author, safe="")
        avatar_url = ""
        for endpoint in (
            f"/api/organizations/{encoded_author}/avatar",
            f"/api/users/{encoded_author}/avatar",
        ):
            meta_url = f"{self.base_url}{endpoint}"
            try:
                _validate_https_url(meta_url)
                req = urllib.request.Request(
                    meta_url,
                    headers={"User-Agent": "DataForge-Studio/1.0.0", "Accept": "application/json"},
                    method="GET",
                )
                with self._avatar_opener(req) as resp:
                    raw_meta = resp.read(16_384)
                parsed_meta = json.loads(raw_meta.decode("utf-8", errors="replace"))
                candidate = str(parsed_meta.get("avatarUrl") or "").strip() if isinstance(parsed_meta, Mapping) else ""
                if candidate.startswith("/"):
                    candidate = f"{self.base_url}{candidate}"
                if candidate:
                    parsed_cdn = _validate_https_url(candidate)
                    host = (parsed_cdn.hostname or "").lower()
                    if host in HF_ALLOWED_AVATAR_HOSTS or host == self._base_host:
                        avatar_url = candidate
                        break
            except Exception:
                continue

        data_url = ""
        if avatar_url:
            try:
                img_req = urllib.request.Request(
                    avatar_url,
                    headers={"User-Agent": "DataForge-Studio/1.0.0", "Accept": "image/*"},
                    method="GET",
                )
                with self._avatar_opener(img_req) as img_resp:
                    raw_img = img_resp.read(HF_MAX_AVATAR_BYTES + 1)
                if 0 < len(raw_img) <= HF_MAX_AVATAR_BYTES:
                    mime = _detect_image_mime(raw_img)
                    if mime:
                        data_url = f"data:{mime};base64,{base64.b64encode(raw_img).decode('ascii')}"
            except Exception:
                data_url = ""

        if self._custom_opener:
            self._local_avatar_cache[clean_author] = data_url
        else:
            with _HF_AVATAR_LOCK:
                _HF_AVATAR_CACHE[clean_author] = data_url
                _HF_AVATAR_CACHE.move_to_end(clean_author)
                while len(_HF_AVATAR_CACHE) > _HF_AVATAR_CACHE_MAX:
                    _HF_AVATAR_CACHE.popitem(last=False)
        return data_url

    def search(
        self,
        query: str,
        *,
        kind: str = "model",
        limit: int = 10,
        safetensors_only: bool = True,
        include_avatars: bool | None = None,
    ) -> dict[str, Any]:
        """Search Hugging Face Hub models or datasets with safetensors & Commit-SHA metadata."""
        if kind not in {"model", "dataset"}:
            raise StudioError("DF618", "kind must be 'model' or 'dataset'")
        clean_query = str(query or "").strip()
        if not clean_query:
            raise StudioError("DF618", "Search query cannot be empty")
        bounded_limit = max(1, min(int(limit), 50))

        link: tuple[str, str, str] | None = None
        if "://" in clean_query:
            match = re.fullmatch(
                r"https://(?:www\.)?huggingface\.co/([^/?#]+/[^/?#]+)"
                r"(?:/(?:tree|resolve|blob)/(main|[0-9a-f]{40})(?:/([^?#]+\.gguf))?)?/?(?:\?download=true)?",
                clean_query,
            )
            if kind != "model" or not match:
                raise StudioError("DF618", "Use a Hugging Face model URL, main or an exact commit")
            repo = validate_hf_repo_id(match[1])
            filename = urllib.parse.unquote(match[3] or "")
            if filename:
                _validate_rfilename(filename)
            link = (repo, match[2] or "main", filename)
        params: list[tuple[str, str]] = []
        if clean_query == "__trending__":
            params.extend([("sort", "trendingScore"), ("direction", "-1")])
        elif clean_query == "__popular__":
            params.extend([("sort", "downloads"), ("direction", "-1")])
        else:
            params.append(("search", clean_query))
        params.extend([("limit", str(bounded_limit)), ("full", "true")])
        if kind == "model" and safetensors_only:
            params.append(("filter", "safetensors"))
        endpoint = "/api/models" if kind == "model" else "/api/datasets"
        url = f"{self.base_url}{endpoint}?{urllib.parse.urlencode(params)}"
        if link:
            url = f"{self.base_url}/api/models/{link[0]}/revision/{link[1]}?blobs=true"
        try:
            payload = self._request_json(url)
        except StudioError as exc:
            if not self._token or exc.code != "DF618":
                raise
            payload = self._request_json(url, include_auth=False)
        if link:
            if (not isinstance(payload, Mapping) or payload.get("id") != link[0]
                    or not re.fullmatch(r"[0-9a-f]{40}", str(payload.get("sha", "")))
                    or (link[1] != "main" and payload.get("sha") != link[1])):
                raise StudioError("DF618", "Hub link could not be resolved to its exact revision")
            payload = [payload]
        if not isinstance(payload, list):
            raise StudioError("DF099", "Unexpected search response from Hugging Face Hub")

        checked_at = utc_now_iso()
        results: list[dict[str, Any]] = []
        for entry in payload:
            if not isinstance(entry, Mapping):
                continue
            repo_id = str(entry.get("id") or entry.get("modelId") or "").strip()
            if not repo_id:
                continue
            siblings_raw = entry.get("siblings") if isinstance(entry.get("siblings"), list) else []
            safetensors_files: list[str] = []
            gguf_files: list[dict[str, Any]] = []
            unsafe_weight_files: list[str] = []
            total_safetensors_bytes = 0
            for sib in siblings_raw:
                if not isinstance(sib, Mapping):
                    continue
                rf = str(sib.get("rfilename") or "").strip()
                if not rf:
                    continue
                lower_rf = rf.lower()
                if lower_rf.endswith(".safetensors"):
                    safetensors_files.append(rf)
                    total_safetensors_bytes += hf_file_size(sib)
                elif lower_rf.endswith(".gguf") and kind == "model":
                    try:
                        if classify_hf_repo_file(rf) != (True, "gguf"):
                            continue
                    except StudioError:
                        continue
                    gguf_files.append({"path": rf, "size": hf_file_size(sib), **parse_gguf_quant(rf)})
                elif any(lower_rf.endswith(ext) for ext in UNSAFE_WEIGHT_EXTENSIONS):
                    unsafe_weight_files.append(rf)

            raw_sha = str(entry.get("sha") or "").strip()
            pinned_sha = raw_sha if re.fullmatch(r"^[0-9a-f]{40}$", raw_sha) else ""
            raw_tags = entry.get("tags")
            all_tags = [tag for tag in raw_tags if isinstance(tag, str)] if isinstance(raw_tags, list) else []
            tags = all_tags[:12]
            for language_tag in ("vi", "language:vi", "vietnamese"):
                if language_tag in all_tags and language_tag not in tags:
                    tags = [*tags[:11], language_tag]
                    break
            pipeline_tag = str(entry.get("pipeline_tag") or "")
            model_hints = " ".join((repo_id, pipeline_tag, *all_tags)).lower()
            if "whisper" in model_hints or pipeline_tag == "automatic-speech-recognition":
                family = "whisper_asr"
            elif pipeline_tag in {"image-text-to-text", "image-to-text", "visual-question-answering", "video-text-to-text"} or any(
                tag.lower() in {"vlm", "vision-language", "multimodal"} for tag in all_tags
            ):
                family = "vlm"
            else:
                family = "text_llm"
            parameter_hint = re.search(r"(?<![a-z0-9.])(\d+(?:\.\d+)?[bm])(?![a-z0-9])", model_hints)
            recommend_gguf_quant(gguf_files)
            total_gguf_bytes = sum(item["size"] for item in gguf_files)
            gguf_files.sort(key=lambda item: not item["recommended"])
            license_val = ""
            card_data = entry.get("cardData") if isinstance(entry.get("cardData"), Mapping) else {}
            if card_data.get("license"):
                license_val = str(card_data["license"])
            else:
                for tag in tags:
                    if tag.startswith("license:"):
                        license_val = tag.split(":", 1)[1]
                        break

            results.append(
                {
                    "repo_id": repo_id,
                    "kind": kind,
                    "sha": pinned_sha,
                    "downloads": int(entry.get("downloads") or 0),
                    "likes": int(entry.get("likes") or 0),
                    "private": bool(entry.get("private", False)),
                    "gated": bool(entry.get("gated", False)),
                    "pipeline_tag": pipeline_tag,
                    "license": license_val,
                    "tags": tags,
                    "has_safetensors": bool(safetensors_files) or ("safetensors" in all_tags),
                    "safetensors_files": safetensors_files[:24],
                    "unsafe_weight_files": unsafe_weight_files[:12],
                    "total_safetensors_bytes": total_safetensors_bytes,
                    "has_gguf": bool(gguf_files) or (kind == "model" and "gguf" in all_tags),
                    "gguf_files": [
                        {key: item[key] for key in ("path", "size", "quant", "recommended")}
                        for item in gguf_files[:32]
                    ],
                    "total_gguf_bytes": total_gguf_bytes,
                    "model_family_hint": family,
                    "parameter_count_hint": parameter_hint[1].upper() if parameter_hint else "",
                    "avatar_data_url": "",
                    "last_modified": str(entry.get("lastModified") or "").strip(),
                    "checked_at": checked_at,
                    **({"linked_file": link[2]} if link and link[2] else {}),
                }
            )

        fetch_avatars = (not self._custom_opener) if include_avatars is None else bool(include_avatars)
        if fetch_avatars and results:
            authors = list(
                dict.fromkeys(
                    item["repo_id"].split("/", 1)[0]
                    for item in results
                    if "/" in item["repo_id"]
                )
            )[:16]
            avatar_map: dict[str, str] = {}
            if authors:
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(authors)))
                try:
                    futures = {pool.submit(self._fetch_author_avatar_data_url, author): author for author in authors}
                    try:
                        for fut in concurrent.futures.as_completed(futures, timeout=4.0):
                            author = futures[fut]
                            try:
                                avatar_map[author] = fut.result()
                            except Exception:
                                avatar_map[author] = ""
                    except concurrent.futures.TimeoutError:
                        pass
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
                for item in results:
                    if "/" in item["repo_id"]:
                        author = item["repo_id"].split("/", 1)[0]
                        item["avatar_data_url"] = avatar_map.get(author, "")

        return {
            "query": clean_query,
            "kind": kind,
            "safetensors_only": bool(safetensors_only) if kind == "model" else False,
            "checked_at": checked_at,
            "count": len(results),
            "results": results,
        }

    def list_tree(self, repo_id: str, revision: str, *, kind: str = "model") -> list[dict[str, Any]]:
        """List files in a Hugging Face repository at an immutable 40-char Commit-SHA."""
        clean_repo = validate_hf_repo_id(repo_id)
        pinned_rev = validate_hf_revision(revision, required=True)
        if kind not in {"model", "dataset"}:
            raise StudioError("DF618", "kind must be 'model' or 'dataset'")
        encoded_repo = "/".join(urllib.parse.quote(seg, safe="") for seg in clean_repo.split("/"))
        prefix = "models" if kind == "model" else "datasets"
        tree_path = f"/api/{prefix}/{encoded_repo}/tree/{pinned_rev}"
        url = f"{self.base_url}{tree_path}?recursive=true"
        entries: list[dict[str, Any]] = []
        seen: set[str] = set()
        include_auth = True
        while url:
            if url in seen or len(seen) >= 32:
                raise StudioError("DF618", "Hugging Face repository exceeds tree page limit")
            seen.add(url)
            links: list[str] = []
            try:
                payload = self._request_json(url, include_auth=include_auth, response_links=links)
            except StudioError as exc:
                if not include_auth or not self._token or exc.code != "DF618":
                    raise
                links.clear()
                payload = self._request_json(url, include_auth=False, response_links=links)
                include_auth = False
            if not isinstance(payload, list):
                raise StudioError("DF099", "Unexpected repository tree response from Hugging Face Hub")
            entries.extend(dict(item) for item in payload if isinstance(item, Mapping))
            if len(entries) > HF_MAX_REPOSITORY_FILES:
                raise StudioError("DF618", "Hugging Face repository exceeds file limit")
            next_page = re.search(r'<([^>]+)>;\s*rel="next"', links[0]) if links else None
            if not next_page:
                break
            url = urllib.parse.urljoin(url, next_page[1])
            if _origin(url) != _origin(self.base_url) or urllib.parse.urlparse(url).path != tree_path:
                raise StudioError("DF618", "Unsafe Hugging Face repository tree pagination URL")
        return entries

    def fetch_readme(
        self,
        repo_id: str,
        revision: str,
        *,
        kind: str = "model",
        max_bytes: int = 32_768,
    ) -> str:
        """Fetch a bounded README preview for a pinned repository revision."""
        clean_repo = validate_hf_repo_id(repo_id)
        pinned_rev = validate_hf_revision(revision, required=True)
        if kind not in {"model", "dataset"}:
            raise StudioError("DF618", "kind must be 'model' or 'dataset'")
        encoded_repo = "/".join(urllib.parse.quote(seg, safe="") for seg in clean_repo.split("/"))
        prefix = "" if kind == "model" else "/datasets"
        url = f"{self.base_url}{prefix}/{encoded_repo}/resolve/{pinned_rev}/README.md"

        try:
            bounded = max(1, min(int(max_bytes), HF_MAX_METADATA_BYTES))
            try:
                response = self._open_request(url, method="GET")
            except StudioError as exc:
                if not self._token or exc.code != "DF618":
                    raise
                response = self._open_request(url, method="GET", include_auth=False)
            with response as resp:
                text = resp.read(bounded).decode("utf-8", errors="replace")
            text = re.sub(r"\A---\r?\n.*?^---(?:\r?\n|\Z)", "", text, count=1, flags=re.DOTALL | re.MULTILINE)
            return redact_secret_text(text).strip()
        except Exception:
            return ""

    def _download_one_file(
        self,
        *,
        repo_id: str,
        revision: str,
        kind: str,
        rfilename: str,
        dest_path: Path,
        expected_lfs_oid: str | None = None,
        max_bytes: int = HF_MAX_FILE_BYTES,
        resume: bool = False,
        on_retry: Callable[[int], None] | None = None,
        on_verifying: Callable[[int], None] | None = None,
        managed_staging: bool = False,
        on_progress: Callable[[int, int | None], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if expected_lfs_oid is not None and not _SHA256_HEX_RE.fullmatch(expected_lfs_oid):
            raise StudioError("DF618", "Invalid Hugging Face LFS SHA-256")
        encoded_repo = "/".join(urllib.parse.quote(seg, safe="") for seg in repo_id.split("/"))
        encoded_file = "/".join(urllib.parse.quote(seg, safe="") for seg in rfilename.split("/"))
        prefix = "" if kind == "model" else "/datasets"
        url = f"{self.base_url}{prefix}/{encoded_repo}/resolve/{revision}/{encoded_file}"

        def check_cancelled() -> None:
            if cancel_check and cancel_check():
                raise StudioError("DF618", "Hugging Face download cancelled")

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_name(f".{dest_path.name}.part")
        owned_tmp = False

        def transfer(resume: bool) -> tuple[int, bool]:
            nonlocal owned_tmp
            metadata = None
            if resume:
                try:
                    metadata = tmp_path.lstat()
                except FileNotFoundError:
                    pass
                if metadata is not None:
                    if is_link_metadata(metadata) or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                        raise StudioError("DF618", "Unsafe Hugging Face partial download file")
                    owned_tmp = True
            check_cancelled()
            offset = metadata.st_size if resume and metadata and 0 < metadata.st_size < max_bytes else 0
            headers = {"Range": f"bytes={offset}-"} if offset else None
            try:
                response = self._open_request(url, streaming=True, method="GET", headers=headers)
            except StudioError as exc:
                if not offset or "HTTP 416" not in exc.message:
                    raise
                offset = 0
                response = self._open_request(url, streaming=True, method="GET")
            with response as resp:
                response_headers = getattr(resp, "headers", None) or {}
                total_bytes = offset if resume and getattr(resp, "status", 200) == 206 else 0
                resumed = total_bytes > 0
                content_range = response_headers.get("Content-Range")
                content_length = response_headers.get("Content-Length")
                expected_total = total_bytes + int(content_length) if content_length and content_length.isdecimal() else None
                if resumed and not content_range and not expected_lfs_oid:
                    raise StudioError("DF618", "Missing Hugging Face download range")
                if content_range:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if not match or int(match[1]) != total_bytes or int(match[2]) + 1 != int(match[3]):
                        raise StudioError("DF618", "Invalid Hugging Face download range")
                    expected_total = int(match[3])
                if expected_total is not None and expected_total > max_bytes:
                    raise StudioError("DF618", "Hugging Face download exceeds byte limit")
                open_flags = (
                    os.O_WRONLY
                    | os.O_CREAT
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_BINARY", 0)
                )
                if resumed:
                    open_flags |= os.O_APPEND
                elif owned_tmp or resume:
                    open_flags |= os.O_TRUNC
                else:
                    open_flags |= os.O_EXCL
                try:
                    part_fd = os.open(tmp_path, open_flags, 0o600)
                except OSError as exc:
                    if exc.errno == getattr(errno, "ELOOP", None):
                        raise StudioError("DF618", "Unsafe Hugging Face partial download file") from exc
                    raise
                try:
                    part_meta = os.fstat(part_fd)
                    if is_link_metadata(part_meta) or not stat.S_ISREG(part_meta.st_mode) or part_meta.st_nlink != 1:
                        raise StudioError("DF618", "Unsafe Hugging Face partial download file")
                    if os.name == "posix":
                        path_meta = os.lstat(tmp_path)
                        if (path_meta.st_dev, path_meta.st_ino) != (part_meta.st_dev, part_meta.st_ino):
                            raise StudioError("DF618", "Unsafe Hugging Face partial download file")
                    out_fh = os.fdopen(part_fd, "ab" if resumed else "wb", buffering=0)
                except BaseException:
                    os.close(part_fd)
                    raise
                with out_fh:
                    owned_tmp = True
                    if on_progress:
                        on_progress(total_bytes, expected_total)
                    while True:
                        check_cancelled()
                        try:
                            chunk = resp.read(HF_DOWNLOAD_CHUNK_BYTES)
                        except (OSError, http.client.IncompleteRead):
                            raise _StreamInterrupted from None
                        check_cancelled()
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            raise StudioError("DF618", "Hugging Face download exceeds byte limit")
                        if out_fh.write(chunk) != len(chunk):
                            raise OSError("Short write during Hugging Face download")
                        if not resumed:
                            digest.update(chunk)
                        if on_progress:
                            on_progress(total_bytes, expected_total)
                if expected_total is None and on_progress:
                    on_progress(total_bytes, total_bytes)
                if expected_total is not None and total_bytes != expected_total:
                    if total_bytes < expected_total:
                        raise _StreamInterrupted
                    raise StudioError("DF618", "Invalid Hugging Face download size")
            return total_bytes, resumed

        try:
            for attempt in range(5):
                digest = hashlib.sha256()
                try:
                    total_bytes, resumed = transfer(resume)
                    break
                except _StreamInterrupted:
                    check_cancelled()
                    if attempt == 4:
                        raise StudioError("DF099", "Hugging Face download interrupted after 5 attempts") from None
                    resume = owned_tmp
                    if on_retry:
                        on_retry(attempt + 1)
                    for _ in range(2 ** attempt):
                        time.sleep(0.2)
                        check_cancelled()
            if on_verifying:
                on_verifying(total_bytes)
            if resumed:
                with tmp_path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(HF_DOWNLOAD_CHUNK_BYTES), b""):
                        check_cancelled()
                        digest.update(chunk)
            actual_sha256 = digest.hexdigest()
            if expected_lfs_oid and actual_sha256 != expected_lfs_oid:
                raise StudioError(
                    "DF618",
                    f"LFS SHA-256 mismatch for {rfilename}: expected {expected_lfs_oid}, got {actual_sha256}",
                )
            check_cancelled()
            os.replace(tmp_path, dest_path)
            owned_tmp = False
        finally:
            # A pull owns the whole tree and counts partial bytes after closing the file.
            if owned_tmp and not managed_staging:
                tmp_path.unlink(missing_ok=True)

        return {"path": rfilename, "size": total_bytes, "sha256": actual_sha256}

    def pull(
        self,
        repo_id: str,
        revision: str,
        dest_root: Path,
        *,
        kind: str = "model",
        selected_files: Sequence[str] | None = None,
        model_store_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Pull a pinned-SHA repository safely, blocking pickle/remote-code and verifying artifacts."""
        clean_repo = validate_hf_repo_id(repo_id)
        pinned_rev = validate_hf_revision(revision, required=True)
        assert pinned_rev is not None
        if kind not in {"model", "dataset"}:
            raise StudioError("DF618", "kind must be 'model' or 'dataset'")

        kind_dir = Path(dest_root) / ("models" if kind == "model" else "datasets")
        if kind == "dataset":
            model_store_dir = None
        elif model_store_dir is not None:
            kind_dir = model_store_dir
        selected_set = {str(item).strip() for item in (selected_files or ()) if str(item).strip()}
        if kind == "model" and selected_set and all(name.lower().endswith(".gguf") and not gguf_shard_group(name)
                                                    for name in selected_set):
            for name in selected_set:
                _validate_rfilename(name)
            cache_key = json.dumps([kind, clean_repo, pinned_rev, sorted(selected_set)])
            suffix = hashlib.sha256(cache_key.encode()).hexdigest()[:16]
            label = f"{clean_repo.replace('/', '--')}--{pinned_rev[:12]}--{suffix}"
            saved = reuse_gguf(kind_dir / label, clean_repo, pinned_rev,
                               {name: (0, None) for name in selected_set})
            if saved:
                return saved
        tree_entries = self.list_tree(clean_repo, pinned_rev, kind=kind)
        if len(tree_entries) > HF_MAX_REPOSITORY_FILES:
            raise StudioError("DF618", "Hugging Face repository exceeds file limit")

        tree_files = [
            (str(entry.get("path") or entry.get("rfilename") or "").strip(), entry)
            for entry in tree_entries if str(entry.get("type") or "file") == "file"
        ]
        selected_groups = {group for rf in selected_set if (group := gguf_shard_group(rf))}
        groups: dict[tuple[str, int], set[str]] = {}
        for rf, _ in tree_files:
            if (group := gguf_shard_group(rf)) in selected_groups:
                groups.setdefault(group, set()).add(rf)
        for group in selected_groups:
            if not _complete_gguf_shard_group(group, groups.get(group, ())):
                raise StudioError("DF618", "Incomplete Hugging Face GGUF shard group")
            selected_set.update(groups[group])

        chosen: list[tuple[str, str, str | None, int]] = []
        skipped: list[dict[str, str]] = []
        destinations = set()
        for rf, entry in tree_files:
            if not rf or (selected_set and rf not in selected_set):
                continue
            allowed, reason = classify_hf_repo_file(rf, kind=kind)
            if not allowed:
                skipped.append({"path": rf, "reason": reason})
                continue
            key = destination_key(rf)
            if key in destinations:
                raise StudioError("DF618", "Duplicate normalized download destination")
            destinations.add(key)
            lfs = entry.get("lfs") if isinstance(entry.get("lfs"), Mapping) else {}
            lfs_oid = str(lfs.get("oid") or "").strip().lower() or None
            chosen.append((rf, reason, lfs_oid, hf_file_size(entry)))

        if kind == "model" and not any(reason in {"safetensors", "gguf"} for _, reason, _, _ in chosen):
            raise StudioError(
                "DF618",
                "Repository contains no .safetensors weights (or .gguf weights) at this revision; "
                "unsafe pickle/.bin weights are blocked.",
            )
        if not chosen:
            raise StudioError("DF618", "No safe files matched selection at the pinned revision")

        slug = clean_repo.replace("/", "--")
        key = json.dumps([kind, clean_repo, pinned_rev, sorted(rf for rf, _, _, _ in chosen) if selected_set else []])
        download_id = hashlib.sha256(key.encode()).hexdigest()
        suffix = f"--{download_id[:16]}" if selected_set else ""
        final_dir = kind_dir / f"{slug}--{pinned_rev[:12]}{suffix}"
        gguf_only = kind == "model" and all(reason == "gguf" for _, reason, _, _ in chosen)
        lock_root = (model_store_dir or Path(dest_root)) / ".locks"
        lock_root.mkdir(parents=True, exist_ok=True)
        reject_link_ancestors(lock_root)
        lock_name = "gguf" if gguf_only else "transfer"
        # Dataset pulls stage independently. _pull_files locks the final rename.
        transfer_lock = (
            nullcontext() if kind == "dataset"
            else LocalFileLock(lock_root / f"{lock_name}-{download_id}.lock", timeout=120)
        )
        with transfer_lock:
            if gguf_only:
                expected = {name: (size, oid) for name, _, oid, size in chosen}
                if selected_set and set(expected) != selected_set:
                    raise StudioError("DF618", "Missing file in GGUF selection")
                saved = reuse_gguf(final_dir, clean_repo, pinned_rev, expected)
                if saved:
                    return saved
            return self._pull_files(
                Path(dest_root), final_dir, clean_repo, pinned_rev, kind, download_id, chosen, skipped, model_store_dir,
            )

    def _pull_files(
        self, dest_root: Path, final_dir: Path, clean_repo: str, pinned_rev: str,
        kind: str, download_id: str, chosen: list[tuple[str, str, str | None, int]],
        skipped: list[dict[str, str]], model_store_dir: Path | None = None,
    ) -> dict[str, Any]:
        expected_total = (
            sum(size for _, _, _, size in chosen) if all(size for _, _, _, size in chosen) else None
        )
        record_download_state(
            dest_root, download_id, status="downloading", restart=True, repo_id=clean_repo,
            revision=pinned_rev, kind=kind, file=chosen[0][0], downloaded_bytes=0, total_bytes=expected_total,
            speed_bps=0, eta_seconds=None, retry_count=0, freed_bytes=0,
        )

        def record_failure(exc: Exception) -> dict[str, Any]:
            # OSError.__str__ may include both local paths in a failed rename.
            message = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            return record_download_state(
                dest_root, download_id, status="failed", error=message or type(exc).__name__,
                error_code=exc.code if isinstance(exc, StudioError) else None,
            )

        try:
            staging_parent = (model_store_dir or dest_root) / ".staging"
            staging_parent.mkdir(parents=True, exist_ok=True)
            if is_link_metadata(staging_parent.lstat()):
                raise StudioError("DF618", "Unsafe Hugging Face staging directory")
            if any(reason == "gguf" for _, reason, _, _ in chosen):
                # Final gate after cache reuse, because free capacity can change since browsing.
                available = free_disk_bytes(staging_parent)
                if available is not None and sum(size for _, _, _, size in chosen) > available:
                    raise StudioError("DF618", "Insufficient free space for the selected GGUF transfer")
            staging_dir = Path(tempfile.mkdtemp(prefix=staging_prefix(dest_root, download_id), dir=staging_parent))
            if is_link_metadata(staging_dir.lstat()):
                raise StudioError("DF618", "Unsafe Hugging Face staging directory")
        except (OSError, StudioError) as exc:
            record_failure(exc)
            raise
        last_check = last_progress = 0.0
        cancelled = False
        sample_time = time.monotonic()
        sample_bytes = retries = 0
        speed = 0.0

        def cancel_check() -> bool:
            nonlocal last_check, cancelled
            now = time.monotonic()
            if now - last_check >= 0.25:
                last_check = now
                cancelled = any(
                    row["download_id"] == download_id and row["status"] == "cancelled"
                    for row in list_downloads(dest_root)
                )
            return cancelled

        def on_retry(attempt: int) -> None:
            nonlocal retries
            retries += 1
            row = record_download_state(
                dest_root, download_id, status="downloading", retry_count=retries, retry_attempt=attempt,
            )
            if row["status"] == "cancelled":
                raise StudioError("DF618", "Hugging Face download cancelled")

        def on_progress(size: int, total: int | None, *, finished: bool = False) -> None:
            nonlocal last_progress, sample_time, sample_bytes, speed
            now = time.monotonic()
            if not finished and size != total and now - last_progress < 0.5:
                return
            last_progress = now
            done = HF_MAX_REPOSITORY_BYTES - remaining_bytes + size
            target = total if len(chosen) == 1 and total is not None else expected_total
            if finished and len(downloaded_files) + 1 == len(chosen):
                target = done
            if done != sample_bytes and now > sample_time:
                rate = max(0, done - sample_bytes) / (now - sample_time)
                speed = 0.75 * speed + 0.25 * rate if speed else rate
                sample_time, sample_bytes = now, done
            eta = round(max(0, target - done) / speed) if target is not None and speed else None
            row = record_download_state(
                dest_root, download_id, status="downloading", file=rf, downloaded_bytes=done,
                total_bytes=target, speed_bps=round(speed), eta_seconds=eta, retry_attempt=0,
            )
            if row["status"] == "cancelled":
                raise StudioError("DF618", "Hugging Face download cancelled")

        def on_verifying(size: int) -> None:
            on_progress(size, size, finished=True)
            if record_download_state(dest_root, download_id, status="verifying")["status"] == "cancelled":
                raise StudioError("DF618", "Hugging Face download cancelled")

        downloaded_files: list[dict[str, Any]] = []
        base_models: set[str] = set()
        security_report: dict[str, Any] = {"passed": True, "blocked": False, "findings": [], "scanned_files": 0}
        try:
            remaining_bytes = HF_MAX_REPOSITORY_BYTES
            for rf, reason, lfs_oid, expected_size in chosen:
                rel_posix = _validate_rfilename(rf)
                last_progress = 0.0
                dest_file = contained_destination(staging_dir, rel_posix.as_posix())
                info = self._download_one_file(
                    repo_id=clean_repo,
                    revision=pinned_rev,
                    kind=kind,
                    rfilename=rel_posix.as_posix(),
                    dest_path=dest_file,
                    expected_lfs_oid=lfs_oid,
                    max_bytes=min(
                        remaining_bytes,
                        HF_MAX_FILE_BYTES if kind == "dataset" or reason == "gguf" or rf.lower().endswith(".safetensors")
                        else HF_MAX_METADATA_BYTES,
                    ),
                    on_progress=on_progress, on_retry=on_retry, on_verifying=on_verifying,
                    managed_staging=True,
                    cancel_check=cancel_check,
                )
                if reason == "gguf":
                    if expected_size and expected_size != info["size"]:
                        raise StudioError("DF618", "Truncated Hugging Face GGUF")
                    try:
                        with dest_file.open("rb") as stream:
                            base_models.update(_layout(stream, info["size"], standalone=not gguf_shard_group(rf)))
                    except ValueError as exc:
                        raise StudioError("DF618", "Incomplete or unsupported Hugging Face GGUF") from exc
                remaining_bytes -= info["size"]
                downloaded_files.append(info)

            if kind == "model":
                security_report = assert_model_artifact_safe(staging_dir)
            else:
                security_report = {
                    "passed": True,
                    "blocked": False,
                    "scanned_files": len(downloaded_files),
                    "findings": [],
                }

            total_bytes = sum(int(item["size"]) for item in downloaded_files)
            manifest = {
                "repo_id": clean_repo,
                "kind": kind,
                "revision": pinned_rev,
                "local_dir": str(final_dir),
                "files": downloaded_files,
                "skipped_files": skipped,
                "total_bytes": total_bytes,
                "security_report": security_report,
                "pulled_at": utc_now_iso(),
            }
            if any(reason == "gguf" for _, reason, _, _ in chosen):
                manifest["gguf_origin"] = {
                    "version": 1, "source": "hub", "base_models": sorted(base_models)[:16],
                }
            (staging_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            lock_id = hashlib.sha256(str(final_dir.resolve()).encode()).hexdigest()
            with LocalFileLock((model_store_dir or Path(dest_root)) / ".locks" / f"pull-{lock_id}.lock", timeout=120):
                row = record_download_state(
                    dest_root, download_id, status="finalizing", downloaded_bytes=total_bytes, total_bytes=total_bytes,
                )
                if row["status"] == "cancelled":
                    raise StudioError("DF618", "Hugging Face download cancelled")
                backup_dir = staging_dir.with_name(staging_dir.name + ".previous")
                if final_dir.exists():
                    os.replace(final_dir, backup_dir)
                try:
                    os.replace(staging_dir, final_dir)
                except BaseException:
                    if backup_dir.exists():
                        os.replace(backup_dir, final_dir)
                    raise
                shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception as exc:
            try:
                row = record_failure(exc)
                if row["status"] == "cancelled":
                    cancel_download(dest_root, download_id, model_store_dir=model_store_dir)
                    raise StudioError("DF618", "Hugging Face download cancelled") from exc
                raise
            finally:
                shutil.rmtree(staging_dir, ignore_errors=True)
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        record_download_state(dest_root, download_id, status="completed")

        manifest_path = final_dir / "manifest.json"
        manifest["manifest_path"] = str(manifest_path)
        return manifest

    def _stream_lfs_upload(
        self,
        *,
        upload_url: str,
        item: _PreparedUploadFile,
        extra_headers: Mapping[str, str],
    ) -> None:
        include_auth = _origin(upload_url) in self._auth_origins
        headers = {str(k): str(v) for k, v in extra_headers.items()}
        headers["Content-Length"] = str(item.size)
        if item.path is not None:
            with item.path.open("rb") as fh, self._open_request(
                upload_url,
                method="PUT",
                data=fh,
                headers=headers,
                include_auth=include_auth,
            ) as resp:
                resp.read(HF_MAX_JSON_BYTES + 1)
        else:
            with self._open_request(
                upload_url,
                method="PUT",
                data=item.raw_bytes or b"",
                headers=headers,
                include_auth=include_auth,
            ) as resp:
                resp.read(HF_MAX_JSON_BYTES + 1)

    def push(
        self,
        repo_id: str,
        files: Sequence[tuple[str, Path | bytes]],
        *,
        private: bool = True,
        branch: str = "main",
        commit_message: str = "Upload artifact from DataForge",
    ) -> dict[str, Any]:
        """Create/reuse a Hub model repo and push files (with LFS streaming) in a single commit."""
        if not self._token:
            raise StudioError("DF618", "Hugging Face access token is required to push artifacts")
        clean_repo = validate_hf_repo_id(repo_id)
        clean_branch = _validate_hf_branch(branch)
        if not files:
            raise StudioError("DF618", "No files provided to push")

        with tempfile.TemporaryDirectory(prefix="dataforge-hf-upload-") as raw_snapshot:
            snapshot_root = Path(raw_snapshot).resolve()
            snapshots = []
            destinations = set()
            for name, source in files:
                relative = _validate_rfilename(name).as_posix()
                key = destination_key(relative)
                if key in destinations:
                    raise StudioError("DF618", "Duplicate normalized upload destination")
                destinations.add(key)
                destination = contained_destination(snapshot_root, relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if isinstance(source, (bytes, bytearray)):
                        destination.write_bytes(source)
                    else:
                        snapshot_artifact(Path(source), destination)
                except (OSError, ValueError) as exc:
                    raise StudioError("DF618", f"Cannot safely snapshot upload source: {exc}") from exc
                snapshots.append((relative, destination))
            assert_model_artifact_safe(snapshot_root)
            prepared = [_prepare_upload_file(name, source) for name, source in snapshots]
            return self._push_prepared(clean_repo, clean_branch, prepared, private=private, commit_message=commit_message)

    def _push_prepared(
        self, clean_repo: str, clean_branch: str, prepared: Sequence[_PreparedUploadFile],
        *, private: bool, commit_message: str,
    ) -> dict[str, Any]:

        parts = clean_repo.split("/")
        create_payload: dict[str, Any] = {
            "type": "model",
            "name": parts[-1],
            "private": bool(private),
        }
        if len(parts) == 2:
            create_payload["organization"] = parts[0]
        created = self._request_json("/api/repos/create", method="POST", payload=create_payload, allow_conflict=True)

        encoded_repo = "/".join(urllib.parse.quote(seg, safe="") for seg in parts)
        actual_private = bool(private)
        if isinstance(created, Mapping) and created.get("already_exists"):
            info = self._request_json(f"/api/models/{encoded_repo}")
            if not isinstance(info, Mapping) or type(info.get("private")) is not bool:
                raise StudioError("DF618", "Cannot verify existing Hugging Face repository visibility")
            actual_private = info["private"]
            if private and not actual_private:
                raise StudioError("DF618", "Private upload refused: existing Hugging Face repository is public")
        encoded_branch = urllib.parse.quote(clean_branch, safe="")
        preupload_req = {
            "files": [
                {"path": item.rfilename, "sample": item.sample_b64, "size": item.size}
                for item in prepared
            ]
        }
        preupload_resp = self._request_json(
            f"/api/models/{encoded_repo}/preupload/{encoded_branch}",
            method="POST",
            payload=preupload_req,
        )
        mode_by_path: dict[str, str] = {}
        if isinstance(preupload_resp, Mapping):
            for entry in preupload_resp.get("files", []):
                if isinstance(entry, Mapping) and entry.get("path"):
                    mode_by_path[str(entry["path"])] = str(entry.get("uploadMode") or "regular")

        lfs_items = [item for item in prepared if mode_by_path.get(item.rfilename) == "lfs"]
        regular_items = [item for item in prepared if mode_by_path.get(item.rfilename) != "lfs"]

        if lfs_items:
            batch_resp = self._request_json(
                f"/{encoded_repo}.git/info/lfs/objects/batch",
                method="POST",
                payload={
                    "operation": "upload",
                    "transfers": ["basic"],
                    "objects": [{"oid": item.sha256, "size": item.size} for item in lfs_items],
                },
                content_type="application/vnd.git-lfs+json",
            )
            objects_by_oid: dict[str, Mapping[str, Any]] = {}
            if isinstance(batch_resp, Mapping):
                for obj in batch_resp.get("objects", []):
                    if isinstance(obj, Mapping) and obj.get("oid"):
                        objects_by_oid[str(obj["oid"])] = obj

            for item in lfs_items:
                obj = objects_by_oid.get(item.sha256)
                if not obj:
                    continue
                if isinstance(obj.get("error"), Mapping):
                    err_msg = redact_secret_text(str(obj["error"].get("message") or "LFS upload rejected"))
                    raise StudioError("DF099", f"Hugging Face LFS error for {item.rfilename}: {err_msg}")
                actions = obj.get("actions") if isinstance(obj.get("actions"), Mapping) else {}
                upload_action = actions.get("upload") if isinstance(actions.get("upload"), Mapping) else None
                if upload_action and upload_action.get("href"):
                    raw_hdrs = upload_action.get("header") if isinstance(upload_action.get("header"), Mapping) else {}
                    self._stream_lfs_upload(
                        upload_url=str(upload_action["href"]),
                        item=item,
                        extra_headers={str(k): str(v) for k, v in raw_hdrs.items()},
                    )
                verify_action = actions.get("verify") if isinstance(actions.get("verify"), Mapping) else None
                if verify_action and verify_action.get("href"):
                    verify_url = str(verify_action["href"])
                    self._request_json(
                        verify_url,
                        method="POST",
                        payload={"oid": item.sha256, "size": item.size},
                        include_auth=(_origin(verify_url) in self._auth_origins),
                    )

        clean_summary = redact_secret_text(str(commit_message or "Upload artifact from DataForge").strip())
        ndjson_lines = [
            json.dumps(
                {
                    "key": "header",
                    "value": {"summary": clean_summary, "description": "Published by DataForge Studio"},
                },
                ensure_ascii=False,
            )
        ]
        for item in regular_items:
            raw_content = item.raw_bytes if item.raw_bytes is not None else item.path.read_bytes()  # type: ignore[union-attr]
            ndjson_lines.append(
                json.dumps(
                    {
                        "key": "file",
                        "value": {
                            "content": base64.b64encode(raw_content).decode("ascii"),
                            "path": item.rfilename,
                            "encoding": "base64",
                        },
                    },
                    ensure_ascii=False,
                )
            )
        for item in lfs_items:
            ndjson_lines.append(
                json.dumps(
                    {
                        "key": "lfsFile",
                        "value": {
                            "path": item.rfilename,
                            "algo": "sha256",
                            "oid": item.sha256,
                            "size": item.size,
                        },
                    },
                    ensure_ascii=False,
                )
            )

        commit_body = ("\n".join(ndjson_lines) + "\n").encode("utf-8")
        commit_resp = self._request_json(
            f"/api/models/{encoded_repo}/commit/{encoded_branch}",
            method="POST",
            raw_body=commit_body,
            content_type="application/x-ndjson",
        )
        commit_oid = ""
        commit_url = ""
        if isinstance(commit_resp, Mapping):
            commit_oid = str(commit_resp.get("commitOid") or "")
            commit_url = str(commit_resp.get("commitUrl") or "")

        return {
            "repo_id": clean_repo,
            "repo_url": f"{self.base_url}/{clean_repo}",
            "commit_url": commit_url or f"{self.base_url}/{clean_repo}/tree/{clean_branch}",
            "commit_oid": commit_oid,
            "branch": clean_branch,
            "private": actual_private,
            "uploaded_files": [item.rfilename for item in prepared],
            "lfs_files": [item.rfilename for item in lfs_items],
            "total_bytes": sum(item.size for item in prepared),
        }
