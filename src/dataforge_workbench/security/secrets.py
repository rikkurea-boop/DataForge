"""OS Keychain storage, RAM zeroizing wrappers, and legacy `.secrets/` migration."""

from __future__ import annotations

import base64
import contextlib
import ctypes
import hashlib
import os
import re
import secrets as std_secrets
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

DEFAULT_KEYCHAIN_SERVICE = "com.dataforge.desktop"
SECRET_COLAB_TOKEN = "colab_oauth_token"
SECRET_GOOGLE_OAUTH_CLIENT = "google_oauth_client"
SECRET_HF_TOKEN = "hf_token"
WINDOWS_CREDENTIAL_MAX_BYTES = 2560
STANDARD_SECRET_SLOTS = (
    SECRET_COLAB_TOKEN,
    SECRET_GOOGLE_OAUTH_CLIENT,
    SECRET_HF_TOKEN,
)

_ACCOUNT_PART_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_SSH_SLOT_RE = re.compile(r"^ssh_key:[A-Za-z0-9_.-]{1,80}$")
_LEGACY_FILE_MAP = {
    SECRET_COLAB_TOKEN: "colab_token.json",
    SECRET_GOOGLE_OAUTH_CLIENT: "google_oauth_client.json",
    SECRET_HF_TOKEN: "hf_token.secret",
}
_SECRET_TEXT_PATTERNS = (
    re.compile(r"(ya29\.|1//)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"\bhf_[A-Za-z0-9_-]{6,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
)
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_AUTHORIZATION_VALUE = re.compile(
    r"""(?i)(\bauthorization["']?\s*[:=]\s*(["'])?(?:bearer|basic)\s+)(?(2)[^\s"']+|\S+)"""
)
# Bare Basic requires a base64-like token. Preserve the common phrase "bearer of".
_BARE_AUTH_VALUE = re.compile(
    r"(?i)(\bbearer\s+)(?!of\b)[A-Za-z0-9\-._~+/=]+"
    r"|(\bbasic\s+)(?=[A-Za-z0-9+/=]{12})[A-Za-z0-9+/]+={0,2}(?![A-Za-z0-9\-._~+/=])"
)
_CREDENTIAL_FIELD = re.compile(
    r"""(?i)(?<![\w-])((?:client_secret|access_token|refresh_token|api_key|password|hf_token|"""
    r"""x-colab-runtime-proxy-token)["']?\s*[:=]\s*)"""
    r"""(?:(")(?:[^"\\]|\\[\s\S])*(?:"|\Z)|(')(?:[^'\\]|\\[\s\S])*(?:'|\Z)|"""
    r"""(?!\[REDACTED(?:_[A-Z_]+)?\])[^\s"',;}\]]+)"""
)
_PAYLOAD_PREFIX = "dfsec1:"
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")


def ssh_key_slot(host_id: str) -> str:
    """Return a validated Keychain slot identifier for an SSH host profile."""
    if not isinstance(host_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", host_id) or host_id.startswith("-"):
        raise ValueError("Invalid SSH host_id")
    return f"ssh_key:{host_id}"


def is_allowed_secret_slot(slot: str) -> bool:
    """Return True when ``slot`` matches the fixed Keychain slot allowlist."""
    cleaned = str(slot or "").strip()
    return cleaned in STANDARD_SECRET_SLOTS or bool(_SSH_SLOT_RE.fullmatch(cleaned))


def validate_secret_slot(slot: str) -> str:
    """Validate and return a canonical Keychain slot identifier."""
    cleaned = str(slot or "").strip()
    if not is_allowed_secret_slot(cleaned):
        raise ValueError(
            "Unsupported secret slot; expected colab_oauth_token, google_oauth_client, hf_token, or ssh_key:<host_id>"
        )
    return cleaned


def encoded_payload_byte_size(value: str) -> int:
    """Return UTF-8 byte length of the Keychain-encoded ``dfsec1:`` payload."""
    return len(_encode_payload(value).encode("utf-8"))


def check_windows_keychain_compatibility(
    slot: str, value: str
) -> tuple[int, bool, str | None]:
    """Check whether ``value`` fits inside Windows Credential Manager's 2560-byte limit."""
    encoded_bytes = encoded_payload_byte_size(value)
    if encoded_bytes <= WINDOWS_CREDENTIAL_MAX_BYTES:
        return encoded_bytes, True, None
    hint = (
        " Use an Ed25519 SSH key instead of RSA 4096-bit for Windows Credential Manager compatibility."
        if str(slot or "").startswith("ssh_key:")
        else ""
    )
    warning = (
        f"Secret payload ({encoded_bytes} encoded bytes) exceeds Windows Credential Manager "
        f"{WINDOWS_CREDENTIAL_MAX_BYTES}-byte limit.{hint}"
    )
    return encoded_bytes, False, warning


def redact_secret_text(text: str) -> str:
    """Strip common credential patterns from logs or error messages."""
    cleaned = _PRIVATE_KEY_BLOCK.sub("[REDACTED_PRIVATE_KEY]", str(text or ""))
    cleaned = _AUTHORIZATION_VALUE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _BARE_AUTH_VALUE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _CREDENTIAL_FIELD.sub(r"\1\2\3[REDACTED]\2\3", cleaned)
    for pattern in _SECRET_TEXT_PATTERNS:
        cleaned = pattern.sub("[REDACTED_TOKEN]", cleaned)
    return cleaned


def _validate_identifier(value: str, label: str) -> str:
    cleaned = str(value or "").strip()
    if not _ACCOUNT_PART_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {label} identifier for secret backend")
    return cleaned


class SecretValue:
    """Mutable secret holder that suppresses log formatting and zeroizes RAM on release."""

    def __init__(self, value: str | bytes | bytearray | memoryview) -> None:
        if isinstance(value, str):
            raw = value.encode("utf-8")
        elif isinstance(value, (bytes, bytearray, memoryview)):
            raw = bytes(value)
        else:
            raise TypeError("SecretValue expects str or bytes-like input")
        self._buf = bytearray(raw)
        self._zeroized = False

    def __len__(self) -> int:
        return len(self._buf)

    def __bool__(self) -> bool:
        return bool(self._buf) and not self._zeroized

    def __repr__(self) -> str:
        return "[REDACTED]"

    def __str__(self) -> str:
        return "[REDACTED]"

    def __format__(self, _spec: str) -> str:
        return "[REDACTED]"

    def reveal_bytes(self) -> bytes:
        """Return raw bytes while active (caller must not persist returned copy)."""
        if self._zeroized:
            raise ValueError("SecretValue has already been zeroized")
        return bytes(self._buf)

    def reveal_str(self) -> str:
        """Return UTF-8 text while active."""
        return self.reveal_bytes().decode("utf-8")

    def zeroize(self) -> None:
        """Overwrite backing buffer bytes with zeros and clear length."""
        if self._zeroized:
            return
        n = len(self._buf)
        if n > 0:
            arr = (ctypes.c_char * n).from_buffer(self._buf)
            try:
                ctypes.memset(ctypes.addressof(arr), 0, n)
            finally:
                del arr
            for i in range(len(self._buf)):
                self._buf[i] = 0
            self._buf.clear()
        self._zeroized = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.zeroize()

    def __del__(self) -> None:
        with contextlib.suppress(BufferError, OSError, ValueError):
            self.zeroize()


@contextlib.contextmanager
def _secret_parent(path: Path):
    metadata = path.parent.lstat()
    if stat.S_ISLNK(metadata.st_mode) or (
        getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    ):
        raise OSError("Refusing symlinked secret directory")
    if os.name != "posix":
        yield None
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    root_fd = os.open(path.parent.parent, flags)
    try:
        fd = os.open(path.parent.name, flags, dir_fd=root_fd)
        try:
            yield fd
        finally:
            os.close(fd)
    finally:
        os.close(root_fd)


def _secret_file_location(path: Path, parent_fd: int | None) -> tuple[str, dict[str, Any]]:
    return (str(path), {}) if parent_fd is None else (path.name, {"dir_fd": parent_fd})


def _open_secret_file(path: Path, parent_fd: int | None, flags: int) -> int:
    name, kwargs = _secret_file_location(path, parent_fd)
    before = os.stat(name, follow_symlinks=False, **kwargs)
    if not stat.S_ISREG(before.st_mode):
        raise OSError("Refusing non-regular secret file")
    fd = os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), **kwargs)
    opened = os.fstat(fd)
    if not stat.S_ISREG(opened.st_mode) or (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
        os.close(fd)
        raise OSError("Secret file changed during open")
    return fd


def secure_wipe_file(path: Path) -> bool:
    """Wipe through a no-follow descriptor and unlink relative to the pinned parent."""
    try:
        with _secret_parent(path) as parent_fd:
            name, kwargs = _secret_file_location(path, parent_fd)
            metadata = os.stat(name, follow_symlinks=False, **kwargs)
            if stat.S_ISLNK(metadata.st_mode):
                os.unlink(name, **kwargs)
                return True
            if not stat.S_ISREG(metadata.st_mode):
                return False
            if metadata.st_nlink > 1:
                raise OSError("Refusing to wipe hard-linked secret file")
            fd = _open_secret_file(path, parent_fd, os.O_RDWR)
            with os.fdopen(fd, "r+b") as fh:
                opened = os.fstat(fh.fileno())
                if opened.st_nlink > 1:
                    raise OSError("Refusing to wipe hard-linked secret file")
                remaining = opened.st_size
                chunk = b"\x00" * min(remaining, 65536)
                while remaining > 0:
                    written = fh.write(chunk[:remaining])
                    if not written:
                        raise OSError("Short write wiping secret file")
                    remaining -= written
                fh.flush()
                os.fsync(fh.fileno())
            os.unlink(name, **kwargs)
            return True
    except FileNotFoundError:
        return False


@runtime_checkable
class SecretBackend(Protocol):
    backend_name: str

    def get(self, service: str, account: str) -> str | None: ...
    def set(self, service: str, account: str, value: str) -> None: ...
    def delete(self, service: str, account: str) -> bool: ...


def _encode_payload(value: str) -> str:
    b64 = base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii")
    return f"{_PAYLOAD_PREFIX}{b64}"


def _decode_payload(raw: str) -> str:
    text = raw.strip()
    if text.startswith("0x") and _HEX_RE.fullmatch(text[2:]):
        text = text[2:]
    if len(text) >= len(_PAYLOAD_PREFIX) * 2 and len(text) % 2 == 0 and _HEX_RE.fullmatch(text):
        try:
            decoded_hex = bytes.fromhex(text).decode("utf-8")
            if decoded_hex.startswith(_PAYLOAD_PREFIX):
                text = decoded_hex
        except (ValueError, UnicodeDecodeError):
            pass
    if text.startswith(_PAYLOAD_PREFIX):
        encoded = text[len(_PAYLOAD_PREFIX) :]
        return base64.urlsafe_b64decode(encoded.encode("ascii")).decode("utf-8")
    return raw


class MacOSKeychainBackend:
    """macOS Keychain backend powered by `/usr/bin/security` with stdin-only secret passing."""

    backend_name = "macos_keychain"

    def __init__(
        self,
        *,
        security_bin: str = "/usr/bin/security",
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.security_bin = security_bin
        self._runner = runner

    def is_available(self) -> bool:
        return sys.platform == "darwin" and os.path.isfile(self.security_bin)

    def get(self, service: str, account: str) -> str | None:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        proc = self._runner(
            [self.security_bin, "find-generic-password", "-s", svc, "-a", acc, "-w"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            return None
        return _decode_payload(proc.stdout.rstrip("\r\n"))

    def set(self, service: str, account: str, value: str) -> None:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        with SecretValue(value) as sec:
            hex_payload = _encode_payload(sec.reveal_str()).encode("ascii").hex()
        # Pass the secret strictly over stdin interactive mode so `ps` argv never observes it.
        cmd_script = f'add-generic-password -U -s "{svc}" -a "{acc}" -X {hex_payload}\n'
        proc = self._runner(
            [self.security_bin, "-i"],
            input=cmd_script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise OSError(f"macOS Keychain write failed (rc={proc.returncode})")

    def delete(self, service: str, account: str) -> bool:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        proc = self._runner(
            [self.security_bin, "delete-generic-password", "-s", svc, "-a", acc],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        return proc.returncode == 0


class LinuxSecretServiceBackend:
    """Linux Secret Service backend via `secret-tool` (libsecret) with stdin-only secrets."""

    backend_name = "linux_secret_service"

    def __init__(
        self,
        *,
        secret_tool_bin: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.secret_tool_bin = secret_tool_bin or shutil.which("secret-tool") or "secret-tool"
        self._runner = runner

    def is_available(self) -> bool:
        return sys.platform.startswith("linux") and bool(shutil.which(self.secret_tool_bin))

    def _run(self, action: str, service: str, account: str, *, legacy: bool = False) -> subprocess.CompletedProcess[str]:
        attrs = ["service", service, "account", account] if legacy else [
            "service", service, "username", account, "target", "default",
        ]
        return self._runner(
            [self.secret_tool_bin, action, *attrs],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", check=False,
        )

    def get(self, service: str, account: str) -> str | None:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        proc = self._run("lookup", svc, acc)
        if proc.returncode == 0:
            return _decode_payload(proc.stdout.rstrip("\r\n"))
        if proc.returncode != 1:
            raise OSError("Linux secret-tool lookup failed")
        legacy = self._run("lookup", svc, acc, legacy=True)
        if legacy.returncode == 1:
            return None
        if legacy.returncode != 0:
            raise OSError("Linux legacy secret-tool lookup failed")
        value = _decode_payload(legacy.stdout.rstrip("\r\n"))
        self.set(svc, acc, value)
        verified = self._run("lookup", svc, acc)
        if verified.returncode != 0 or _decode_payload(verified.stdout.rstrip("\r\n")) != value:
            raise OSError("Keyring migration readback mismatch")
        if self._run("clear", svc, acc, legacy=True).returncode not in (0, 1):
            raise OSError("Linux legacy secret-tool delete failed")
        return value

    def set(self, service: str, account: str, value: str) -> None:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        with SecretValue(value) as sec:
            payload = _encode_payload(sec.reveal_str())
        proc = self._runner(
            [self.secret_tool_bin, "store", "--label", f"DataForge ({acc})",
             "service", svc, "username", acc, "target", "default", "application", "rust-keyring"],
            input=payload, capture_output=True, text=True, encoding="utf-8", check=False,
        )
        if proc.returncode != 0:
            raise OSError(f"Linux secret-tool write failed (rc={proc.returncode})")

    def delete(self, service: str, account: str) -> bool:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        deleted = False
        errors = []
        for legacy in (False, True):
            try:
                proc = self._run("clear", svc, acc, legacy=legacy)
                if proc.returncode not in (0, 1):
                    raise OSError("Linux secret-tool delete failed")
                deleted |= proc.returncode == 0
            except OSError as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
        return deleted


class _WinFileTime(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _WinCredentialW(ctypes.Structure):
    _fields_ = [
        ("Flags", ctypes.c_uint32),
        ("Type", ctypes.c_uint32),
        ("TargetName", ctypes.c_wchar_p),
        ("Comment", ctypes.c_wchar_p),
        ("LastWritten", _WinFileTime),
        ("CredentialBlobSize", ctypes.c_uint32),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", ctypes.c_uint32),
        ("AttributeCount", ctypes.c_uint32),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", ctypes.c_wchar_p),
        ("UserName", ctypes.c_wchar_p),
    ]


class WindowsCredentialBackend:
    """Windows Credential Manager backend via ctypes advapi32 (no external deps)."""

    backend_name = "windows_credential_manager"
    MAX_CREDENTIAL_BLOB_BYTES = 2560  # CRED_MAX_CREDENTIAL_BLOB_SIZE (5 * 512)
    _CRED_TYPE_GENERIC = 1
    _CRED_PERSIST_LOCAL_MACHINE = 2

    def __init__(
        self,
        *,
        advapi32: Any | None = None,
        force_available: bool | None = None,
    ) -> None:
        self._advapi32 = advapi32
        self._force_available = force_available

    def is_available(self) -> bool:
        if self._force_available is not None:
            return bool(self._force_available)
        if self._advapi32 is not None:
            return True
        return os.name == "nt" and hasattr(ctypes, "WinDLL")

    def _get_advapi32(self) -> Any:
        if self._advapi32 is not None:
            return self._advapi32
        dll = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
        dll.CredReadW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(_WinCredentialW)),
        ]
        dll.CredReadW.restype = ctypes.c_int
        dll.CredWriteW.argtypes = [
            ctypes.POINTER(_WinCredentialW),
            ctypes.c_uint32,
        ]
        dll.CredWriteW.restype = ctypes.c_int
        dll.CredDeleteW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        dll.CredDeleteW.restype = ctypes.c_int
        dll.CredFree.argtypes = [ctypes.c_void_p]
        dll.CredFree.restype = None
        self._advapi32 = dll
        return dll

    @staticmethod
    def _target(service: str, account: str) -> str:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        return f"{svc}/{acc}"

    def _read(self, target: str, encoding: str) -> str | None:
        advapi32 = self._get_advapi32()
        p_cred = ctypes.POINTER(_WinCredentialW)()
        ok = advapi32.CredReadW(target, self._CRED_TYPE_GENERIC, 0, ctypes.byref(p_cred))
        if not ok:
            err = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else 0
            if err not in (0, 1168):  # ERROR_NOT_FOUND
                raise OSError(f"CredReadW failed (winerror={err})")
            return None
        try:
            cred = p_cred.contents
            size = int(cred.CredentialBlobSize)
            raw = ctypes.string_at(cred.CredentialBlob, size) if size and cred.CredentialBlob else b""
            return _decode_payload(raw.decode(encoding))
        finally:
            advapi32.CredFree(p_cred)

    def get(self, service: str, account: str) -> str | None:
        if not self.is_available():
            return None
        target = self._target(service, account)
        value = self._read(target, "utf-8")
        if value is not None:
            return value
        legacy_target = f"{account}.{service}"
        value = self._read(legacy_target, "utf-16-le")
        if value is not None:
            self.set(service, account, value)
            if self._read(target, "utf-8") != value:
                raise OSError("Keyring migration readback mismatch")
            self._delete_target(legacy_target)
        return value

    def set(self, service: str, account: str, value: str) -> None:
        if not self.is_available():
            raise OSError("Windows Credential Manager unavailable on non-Windows host")
        target = self._target(service, account)
        user_name = _validate_identifier(account, "account")
        with SecretValue(value) as sec:
            blob_bytes = _encode_payload(sec.reveal_str()).encode("utf-8")
        if len(blob_bytes) > self.MAX_CREDENTIAL_BLOB_BYTES:
            raise ValueError(
                f"Secret payload ({len(blob_bytes)} bytes) exceeds Windows Credential Manager limit ({self.MAX_CREDENTIAL_BLOB_BYTES} bytes)"
            )
        blob_arr = (ctypes.c_ubyte * len(blob_bytes))(*blob_bytes)
        try:
            blob_ptr = (
                ctypes.cast(blob_arr, ctypes.POINTER(ctypes.c_ubyte))
                if len(blob_bytes) > 0
                else None
            )
            cred = _WinCredentialW(
                Flags=0,
                Type=self._CRED_TYPE_GENERIC,
                TargetName=target,
                Comment=None,
                LastWritten=_WinFileTime(0, 0),
                CredentialBlobSize=len(blob_bytes),
                CredentialBlob=blob_ptr,
                Persist=self._CRED_PERSIST_LOCAL_MACHINE,
                AttributeCount=0,
                Attributes=None,
                TargetAlias=None,
                UserName=user_name,
            )
            advapi32 = self._get_advapi32()
            ok = advapi32.CredWriteW(ctypes.byref(cred), 0)
            if not ok:
                err = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else 0
                raise OSError(f"CredWriteW failed (winerror={err})")
        finally:
            if len(blob_bytes) > 0:
                ctypes.memset(ctypes.addressof(blob_arr), 0, len(blob_bytes))

    def _delete_target(self, target: str) -> bool:
        deleted = self._get_advapi32().CredDeleteW(target, self._CRED_TYPE_GENERIC, 0)
        if not deleted:
            err = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else 0
            if err not in (0, 1168):
                raise OSError(f"CredDeleteW failed (winerror={err})")
        return bool(deleted)

    def delete(self, service: str, account: str) -> bool:
        if not self.is_available():
            return False
        target = self._target(service, account)
        deleted = False
        errors = []
        for entry in (target, f"{account}.{service}"):
            try:
                deleted |= self._delete_target(entry)
            except OSError as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
        return deleted


def _restrict_windows_secret_acl(path: Path, *, directory: bool = False) -> None:
    """Replace inherited/public grants with a protected owner-only Windows DACL."""
    from .windows_acl import restrict_windows_secret_acl

    restrict_windows_secret_acl(path, directory=directory)


class FileFallbackSecretBackend:
    """Strict 0700/0600 workspace `.secrets/` backend used for fallback or hermetic tests."""

    backend_name = "file_fallback"

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)
        self.secrets_dir = self.workspace / ".secrets"

    def slot_path(self, account: str) -> Path:
        slot = account.split(":", 1)[1] if ":" in account else account
        if slot in _LEGACY_FILE_MAP:
            return self.secrets_dir / _LEGACY_FILE_MAP[slot]
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", slot).strip("._-") or "secret"
        return self.secrets_dir / f"{safe}.secret"

    def get(self, service: str, account: str) -> str | None:
        _validate_identifier(service, "service")
        _validate_identifier(account, "account")
        target = self.slot_path(account)
        try:
            with _secret_parent(target) as parent_fd:
                fd = _open_secret_file(target, parent_fd, os.O_RDONLY)
                with os.fdopen(fd, "r", encoding="utf-8") as fh:
                    return fh.read()
        except OSError:
            return None

    def set(self, service: str, account: str, value: str) -> None:
        _validate_identifier(service, "service")
        _validate_identifier(account, "account")
        target = self.slot_path(account)
        if target.parent.is_symlink():
            raise OSError("Refusing to write secrets into symlinked directory")
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "nt":
            _restrict_windows_secret_acl(target.parent, directory=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{std_secrets.token_hex(6)}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        raw_bytes = value.encode("utf-8")
        with _secret_parent(target) as parent_fd:
            if parent_fd is not None:
                os.fchmod(parent_fd, 0o700)
            tmp_name, kwargs = _secret_file_location(tmp, parent_fd)
            fd = os.open(tmp_name, flags, 0o600, **kwargs)
            try:
                with os.fdopen(fd, "wb") as fh:
                    if os.name == "nt":
                        _restrict_windows_secret_acl(tmp)
                    fh.write(raw_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                if parent_fd is None:
                    os.replace(tmp, target)
                else:
                    os.replace(tmp.name, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp_name, **kwargs)

    def delete(self, service: str, account: str) -> bool:
        _validate_identifier(service, "service")
        _validate_identifier(account, "account")
        target = self.slot_path(account)
        try:
            return secure_wipe_file(target)
        except OSError:
            return False


class InMemorySecretBackend:
    """Ephemeral in-memory backend for isolated unit tests."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def get(self, service: str, account: str) -> str | None:
        return self._store.get((service, account))

    def set(self, service: str, account: str, value: str) -> None:
        _validate_identifier(service, "service")
        _validate_identifier(account, "account")
        self._store[(service, account)] = value

    def delete(self, service: str, account: str) -> bool:
        return self._store.pop((service, account), None) is not None


def _select_backend(workspace: Path, backend: SecretBackend | None) -> SecretBackend:
    if backend is not None:
        return backend
    mode = str(os.environ.get("DATAFORGE_SECRET_BACKEND") or "auto").strip().lower()
    if mode in {"file", "file_fallback"}:
        return FileFallbackSecretBackend(workspace)
    if mode == "memory":
        return InMemorySecretBackend()
    if mode == "auto" and os.environ.get("PYTEST_CURRENT_TEST"):
        # Keep pytest hermetic so unit tests never mutate the host login keychain.
        return FileFallbackSecretBackend(workspace)
    if sys.platform == "darwin":
        mac = MacOSKeychainBackend()
        if mac.is_available() or mode == "keychain":
            return mac
    elif sys.platform.startswith("linux"):
        lin = LinuxSecretServiceBackend()
        if lin.is_available() or mode == "keychain":
            return lin
    elif os.name == "nt":
        win = WindowsCredentialBackend()
        if win.is_available() or mode == "keychain":
            return win
    return FileFallbackSecretBackend(workspace)


class WorkspaceSecretVault:
    """Workspace-scoped secret store supporting OS Keychain and safe legacy migration."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        backend: SecretBackend | None = None,
        service: str = DEFAULT_KEYCHAIN_SERVICE,
    ) -> None:
        self.workspace = Path(workspace)
        self.service = _validate_identifier(service, "service")
        try:
            resolved = str(self.workspace.resolve())
        except OSError:
            resolved = str(self.workspace)
        self.workspace_id = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
        self.backend = _select_backend(self.workspace, backend)

    @property
    def backend_name(self) -> str:
        return self.backend.backend_name

    def account_key(self, slot: str) -> str:
        cleaned = _validate_identifier(slot, "slot")
        return f"{self.workspace_id}:{cleaned}"

    def set_text(self, slot: str, value: str) -> None:
        account = self.account_key(slot)
        self.backend.set(self.service, account, value)

    def get_secret(self, slot: str) -> SecretValue | None:
        account = self.account_key(slot)
        raw = self.backend.get(self.service, account)
        if raw is None:
            return None
        return SecretValue(raw)

    def has_secret(self, slot: str) -> bool:
        """Return True when ``slot`` exists without retaining the plaintext secret."""
        sec = self.get_secret(slot)
        if sec is None:
            return False
        sec.zeroize()
        return True

    def set_json(self, slot: str, payload: dict[str, Any]) -> None:
        self.set_text(slot, json_dumps_compact(payload))

    def get_json(self, slot: str) -> dict[str, Any] | None:
        sec = self.get_secret(slot)
        if sec is None:
            return None
        import json

        try:
            with sec:
                loaded = json.loads(sec.reveal_str())
        except (ValueError, json.JSONDecodeError):
            return None
        return dict(loaded) if isinstance(loaded, dict) else None

    def delete(self, slot: str) -> bool:
        account = self.account_key(slot)
        return self.backend.delete(self.service, account)

    def migrate_legacy_file(self, slot: str, legacy_path: str | Path) -> bool:
        """Migrate an unencrypted `.secrets/` file into Keychain, wiping the file only after readback."""
        if self.backend.backend_name == FileFallbackSecretBackend.backend_name:
            return False
        path = Path(legacy_path)
        try:
            with _secret_parent(path) as parent_fd:
                fd = _open_secret_file(path, parent_fd, os.O_RDONLY)
                with os.fdopen(fd, "r", encoding="utf-8") as fh:
                    raw_text = fh.read()
        except OSError:
            return False
        if not raw_text.strip():
            return False
        with SecretValue(raw_text) as sec:
            self.set_text(slot, sec.reveal_str())
            verified = self.get_secret(slot)
            if verified is None:
                return False
            with verified:
                if verified.reveal_str() != sec.reveal_str():
                    return False
        secure_wipe_file(path)
        return True


def json_dumps_compact(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, indent=2) + "\n"
