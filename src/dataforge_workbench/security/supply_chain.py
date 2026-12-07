"""Pure-stdlib AI model supply-chain verification (safetensors-only, Commit-SHA, pickle & SSTI guards)."""

from __future__ import annotations

import contextlib
import io
import json
import pickletools
import re
import stat
import struct
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .paths import (
    artifact_tree_entries,
    destination_key,
    external_relative_path,
    is_link_metadata,
    reject_link_ancestors,
    open_artifact_file,
)

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
UNSAFE_WEIGHT_EXTENSIONS = frozenset(
    {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".dill"}
)
DANGEROUS_PICKLE_MODULES = frozenset(
    {
        "os",
        "posix",
        "nt",
        "subprocess",
        "builtins",
        "__builtin__",
        "eval",
        "exec",
        "importlib",
        "sys",
        "socket",
        "http",
        "urllib",
        "ctypes",
        "shutil",
        "marshal",
        "runpy",
        "webbrowser",
        "pty",
        "commands",
        "operator",
        "pickle",
        "codecs",
    }
)
_SSTI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "dunder_introspection",
        re.compile(
            r"__(?:class|mro|subclasses|globals|builtins|import|init|dict|code|bases|reduce|reduce_ex|getattr|getattribute|loader|spec|wrapped)__"
        ),
    ),
    ("jinja_attr_filter", re.compile(r"\|\s*attr\s*\(")),
    (
        "jinja_filter_attr",
        re.compile(r"\|\s*(?:map|selectattr|rejectattr)\s*\("),
    ),
    (
        "obfuscated_dunder",
        re.compile(r"['\"]__[a-z_]*['\"]\s*[~+]\s*['\"][a-z_]*__['\"]", re.IGNORECASE),
    ),
    ("jinja_globals", re.compile(r"\b(?:cycler|joiner|namespace|lipsum)\b\s*(?:\.|\[|\()")),
    ("code_exec_call", re.compile(r"\b(?:os\.popen|os\.system|subprocess\.\w+|eval\s*\(|exec\s*\(|__import__\s*\()")),
)
_JINJA_ATTR_ARG = re.compile(r"['\"](?:attr|__\w+__)")
_MAX_PICKLE_SCAN_BYTES = 16 * 1024 * 1024
_MAX_GGUF_STR_BYTES = 256 * 1024
_MAX_GGUF_KV_ENTRIES = 4096

MAX_ARCHIVE_MEMBERS = 10_000
MAX_ARCHIVE_EXPANDED_BYTES = 128 * 1024 ** 3
MAX_ARCHIVE_METADATA_BYTES = 1024 * 1024


def safe_zip_members(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = zf.infolist()
    if len(members) > MAX_ARCHIVE_MEMBERS:
        raise ValueError("Archive member count exceeds limit")
    total = 0
    destinations = set()
    for member in members:
        key = destination_key(member.filename)
        if key in destinations:
            raise ValueError("Duplicate normalized archive destination")
        destinations.add(key)
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))):
            raise ValueError("Special archive members are forbidden")
        total += member.file_size
        if member.file_size < 0 or total > MAX_ARCHIVE_EXPANDED_BYTES:
            raise ValueError("Archive expanded size exceeds limit")
    return members


def _bounded_zip_read(zf, info, limit):
    if info.file_size > limit:
        raise ValueError("Archive metadata exceeds limit")
    with zf.open(info) as source:
        raw = source.read(limit + 1)
    if len(raw) > limit or len(raw) != info.file_size:
        raise ValueError("Archive metadata size mismatch or limit exceeded")
    return raw


@dataclass(frozen=True)
class ModelSecurityPolicy:
    """Default-strict supply-chain security policy for weights and model downloads."""

    safetensors_only: bool = True
    trust_remote_code: bool = False
    require_pinned_revision: bool = False
    scan_chat_template: bool = True
    max_safetensors_header_bytes: int = 100 * 1024 * 1024


@dataclass(frozen=True)
class SecurityFinding:
    """Single static-analysis finding on a model or checkpoint artifact."""

    severity: str  # CRITICAL | HIGH | MEDIUM
    code: str
    file: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "file": self.file,
            "message": self.message,
        }


def validate_hf_revision(revision: str | None, *, required: bool = False) -> str | None:
    """Require Hugging Face revisions to be immutable 40-char lowercase Git Commit SHAs."""
    from dataforge_workbench.studio.models import StudioError

    if revision is None or not str(revision).strip():
        if required:
            raise StudioError("DF618", "Pinned 40-character Hugging Face Commit-SHA revision is required")
        return None
    clean = str(revision).strip()
    if not _SHA40_RE.fullmatch(clean):
        raise StudioError(
            "DF618",
            "model_revision must be a 40-character lowercase hexadecimal Hugging Face Commit-SHA",
        )
    return clean


def scan_chat_template_ssti(template: str, *, source: str = "chat_template") -> list[SecurityFinding]:
    """Detect Jinja2 SSTI / CVE-2024-34359 gadget chains in chat_template strings."""
    text = str(template or "")
    if not text:
        return []
    if len(text) > MAX_ARCHIVE_METADATA_BYTES:
        return [SecurityFinding("CRITICAL", "TEMPLATE_SIZE_LIMIT", source, "Chat template exceeds inspection limit")]
    findings: list[SecurityFinding] = []
    for label, pattern in _SSTI_PATTERNS:
        if label == "jinja_filter_attr":
            # The first opening in each ')' span covers all later openings, once.
            matched = any((opening := pattern.search(span)) and _JINJA_ATTR_ARG.search(span, opening.end())
                          for span in text.split(")"))
        else:
            matched = pattern.search(text)
        if matched:
            findings.append(
                SecurityFinding(
                    severity="CRITICAL",
                    code="CHAT_TEMPLATE_SSTI",
                    file=source,
                    message=f"Unsafe Jinja2 template expression detected ({label})",
                )
            )
    return findings


def scan_pickle_bytes(raw: bytes, *, source: str) -> list[SecurityFinding]:
    """Statically inspect pickle opcodes via stdlib `pickletools` without executing code."""
    findings: list[SecurityFinding] = []
    seen_globals: set[str] = set()
    recent_strings: list[str] = []
    try:
        for opcode, arg, _pos in pickletools.genops(raw):
            name = opcode.name
            if name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "SHORT_BINSTRING", "BINSTRING"}:
                if isinstance(arg, str):
                    recent_strings.append(arg)
                    if len(recent_strings) > 6:
                        recent_strings.pop(0)
            elif name == "GLOBAL" and isinstance(arg, str):
                mod = arg.split(" ", 1)[0].split(".", 1)[0].strip()
                if mod in DANGEROUS_PICKLE_MODULES and arg not in seen_globals:
                    seen_globals.add(arg)
                    findings.append(
                        SecurityFinding(
                            severity="CRITICAL",
                            code="DANGEROUS_PICKLE_OPCODE",
                            file=source,
                            message=f"Dangerous pickle GLOBAL reference '{arg}'",
                        )
                    )
            elif name == "STACK_GLOBAL":
                cand_mod = recent_strings[-2].split(".", 1)[0].strip() if len(recent_strings) >= 2 else ""
                cand_attr = recent_strings[-1] if recent_strings else ""
                joined = f"{cand_mod}.{cand_attr}".strip(".")
                if cand_mod in DANGEROUS_PICKLE_MODULES and joined not in seen_globals:
                    seen_globals.add(joined)
                    findings.append(
                        SecurityFinding(
                            severity="CRITICAL",
                            code="DANGEROUS_PICKLE_OPCODE",
                            file=source,
                            message=f"Dangerous pickle STACK_GLOBAL reference '{joined}'",
                        )
                    )
            elif name in {"INST", "OBJ", "EXT1", "EXT2", "EXT4"}:
                findings.append(
                    SecurityFinding(
                        severity="HIGH",
                        code="SUSPICIOUS_PICKLE_OPCODE",
                        file=source,
                        message=f"Executable pickle opcode {name} detected",
                    )
                )
    except (ValueError, IndexError, EOFError, struct.error) as exc:
        findings.append(
            SecurityFinding(
                severity="HIGH",
                code="MALFORMED_PICKLE_STREAM",
                file=source,
                message=f"Unable to parse pickle opcodes safely: {exc}",
            )
        )
    return findings


_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}
_MAX_GGUF_SCALAR_ARRAY_LEN = 1_048_576
_MAX_GGUF_STRING_ARRAY_LEN = 512_000


def _skip_gguf_string_raw(fh: Any, file_size: int) -> None:
    raw_len = fh.read(8)
    if len(raw_len) < 8:
        raise ValueError("truncated GGUF string length")
    str_len = struct.unpack("<Q", raw_len)[0]
    if fh.tell() + str_len > file_size:
        raise ValueError("GGUF string exceeds file size")
    fh.seek(str_len, 1)


def _read_gguf_string(fh: Any, *, file_size: int | None = None) -> str:
    raw_len = fh.read(8)
    if len(raw_len) < 8:
        raise ValueError("truncated GGUF string length")
    str_len = struct.unpack("<Q", raw_len)[0]
    if file_size is not None and fh.tell() + str_len > file_size:
        raise ValueError("GGUF string exceeds file size")
    if str_len > _MAX_GGUF_STR_BYTES:
        raise ValueError(f"GGUF string exceeds metadata inspection limit ({str_len} bytes)")
    data = fh.read(str_len)
    if len(data) < str_len:
        raise ValueError("truncated GGUF string bytes")
    return data.decode("utf-8", errors="replace")


def _skip_gguf_value(fh: Any, val_type: int, *, file_size: int, depth: int = 0) -> None:
    if depth > 4:
        raise ValueError("excessive GGUF array nesting")
    if val_type in _GGUF_SCALAR_SIZES:
        step = _GGUF_SCALAR_SIZES[val_type]
        if fh.tell() + step > file_size:
            raise ValueError("truncated GGUF scalar metadata")
        fh.seek(step, 1)
        return
    if val_type == 8:  # GGUF_TYPE_STRING
        _skip_gguf_string_raw(fh, file_size)
        return
    if val_type == 9:  # GGUF_TYPE_ARRAY
        hdr = fh.read(12)
        if len(hdr) < 12:
            raise ValueError("truncated GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type in _GGUF_SCALAR_SIZES:
            if count > _MAX_GGUF_SCALAR_ARRAY_LEN:
                raise ValueError("GGUF scalar array exceeds metadata inspection limit")
            total_bytes = _GGUF_SCALAR_SIZES[elem_type] * count
            if fh.tell() + total_bytes > file_size:
                raise ValueError("GGUF scalar array exceeds file size")
            fh.seek(total_bytes, 1)
            return
        if elem_type == 8:
            if count > _MAX_GGUF_STRING_ARRAY_LEN:
                raise ValueError("GGUF string array exceeds metadata inspection limit")
            for _ in range(count):
                _skip_gguf_string_raw(fh, file_size)
            return
        if elem_type == 9:
            if count > 16384:
                raise ValueError("GGUF nested array exceeds bounded metadata inspection limit")
            for _ in range(count):
                _skip_gguf_value(fh, elem_type, file_size=file_size, depth=depth + 1)
            return
        raise ValueError(f"unknown GGUF array element type {elem_type}")
    raise ValueError(f"unknown GGUF metadata type {val_type}")


def scan_gguf_metadata(path: Path) -> list[SecurityFinding]:
    """Inspect GGUF header KV metadata for unsafe chat_template payloads (fail-closed)."""
    findings: list[SecurityFinding] = []
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            magic = fh.read(4)
            if magic != b"GGUF":
                findings.append(
                    SecurityFinding(
                        severity="CRITICAL",
                        code="INVALID_GGUF_MAGIC",
                        file=path.name,
                        message="File claims .gguf extension without GGUF magic header",
                    )
                )
                return findings
            hdr = fh.read(20)
            if len(hdr) < 20:
                findings.append(
                    SecurityFinding(
                        severity="CRITICAL",
                        code="MALFORMED_GGUF_METADATA",
                        file=path.name,
                        message="Truncated GGUF header",
                    )
                )
                return findings
            version, _tensor_count, kv_count = struct.unpack("<IQQ", hdr)
            if version not in {2, 3} or kv_count > _MAX_GGUF_KV_ENTRIES:
                findings.append(
                    SecurityFinding(
                        severity="CRITICAL",
                        code="MALFORMED_GGUF_METADATA",
                        file=path.name,
                        message=f"Unsupported GGUF version ({version}) or excessive KV count ({kv_count})",
                    )
                )
                return findings
            for _ in range(kv_count):
                key = _read_gguf_string(fh, file_size=file_size)
                raw_type = fh.read(4)
                if len(raw_type) < 4:
                    raise ValueError("truncated GGUF value type")
                val_type = struct.unpack("<I", raw_type)[0]
                if val_type == 8:
                    raw_len = fh.read(8)
                    if len(raw_len) < 8:
                        raise ValueError("truncated GGUF string length")
                    str_len = struct.unpack("<Q", raw_len)[0]
                    if fh.tell() + str_len > file_size:
                        raise ValueError("GGUF string exceeds file size")
                    if "template" in key.lower():
                        if str_len > _MAX_GGUF_STR_BYTES:
                            findings.append(
                                SecurityFinding(
                                    severity="CRITICAL",
                                    code="OVERSIZED_CHAT_TEMPLATE",
                                    file=f"{path.name}:{key}",
                                    message=f"GGUF template metadata exceeds inspection limit ({str_len} bytes)",
                                )
                            )
                            fh.seek(str_len, 1)
                        else:
                            data = fh.read(str_len)
                            if len(data) < str_len:
                                raise ValueError("truncated GGUF template string bytes")
                            str_val = data.decode("utf-8", errors="replace")
                            findings.extend(
                                scan_chat_template_ssti(str_val, source=f"{path.name}:{key}")
                            )
                    else:
                        fh.seek(str_len, 1)
                else:
                    _skip_gguf_value(fh, val_type, file_size=file_size)
    except (ValueError, struct.error, OSError) as exc:
        findings.append(
            SecurityFinding(
                severity="CRITICAL",
                code="MALFORMED_GGUF_METADATA",
                file=path.name,
                message=f"Malformed or unreadable GGUF metadata: {exc}",
            )
        )
    return findings


def _check_safetensors_stream(
    fh: Any,
    *,
    file_size: int,
    display_name: str,
    max_header_bytes: int,
) -> list[SecurityFinding]:
    findings: list[SecurityFinding] = []
    try:
        prefix = fh.read(8)
        if len(prefix) < 8:
            findings.append(
                SecurityFinding(
                    severity="CRITICAL",
                    code="INVALID_SAFETENSORS_HEADER",
                    file=display_name,
                    message="File too small to be a valid .safetensors header",
                )
            )
            return findings
        if prefix.startswith(b"PK\x03\x04"):
            findings.append(
                SecurityFinding(
                    severity="CRITICAL",
                    code="DISGUISED_ZIP_IN_SAFETENSORS",
                    file=display_name,
                    message="ZIP/PyTorch archive disguised with .safetensors extension",
                )
            )
            return findings
        if prefix[0] == 0x80 and prefix[1] in {2, 3, 4, 5}:
            findings.append(
                SecurityFinding(
                    severity="CRITICAL",
                    code="DISGUISED_PICKLE_IN_SAFETENSORS",
                    file=display_name,
                    message="Pickle stream disguised with .safetensors extension",
                )
            )
            return findings
        header_len = int.from_bytes(prefix, "little", signed=False)
        if header_len == 0 or header_len > max_header_bytes or header_len > max(0, file_size - 8):
            findings.append(
                SecurityFinding(
                    severity="CRITICAL",
                    code="INVALID_SAFETENSORS_HEADER",
                    file=display_name,
                    message=f"Invalid .safetensors header length ({header_len})",
                )
            )
            return findings
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            findings.append(
                SecurityFinding(
                    severity="CRITICAL",
                    code="INVALID_SAFETENSORS_HEADER",
                    file=display_name,
                    message=f"Truncated .safetensors header ({len(raw_header)} < {header_len})",
                )
            )
            return findings
        parsed = json.loads(raw_header.decode("utf-8"))
        if not isinstance(parsed, dict):
            findings.append(
                SecurityFinding(
                    severity="CRITICAL",
                    code="INVALID_SAFETENSORS_HEADER",
                    file=display_name,
                    message="Malformed .safetensors header: header is not a JSON object",
                )
            )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        findings.append(
            SecurityFinding(
                severity="CRITICAL",
                code="INVALID_SAFETENSORS_HEADER",
                file=display_name,
                message=f"Malformed .safetensors header: {exc}",
            )
        )
    return findings


def _check_safetensors_file(path: Path, max_header_bytes: int) -> list[SecurityFinding]:
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            return _check_safetensors_stream(
                fh,
                file_size=file_size,
                display_name=path.name,
                max_header_bytes=max_header_bytes,
            )
    except OSError as exc:
        return [
            SecurityFinding(
                severity="CRITICAL",
                code="INVALID_SAFETENSORS_HEADER",
                file=path.name,
                message=f"Malformed .safetensors header: {exc}",
            )
        ]


def _scan_chat_template_json_obj(data: object, display_name: str) -> list[SecurityFinding]:
    findings: list[SecurityFinding] = []
    if not isinstance(data, dict):
        return findings
    tmpl = data.get("chat_template")
    if isinstance(tmpl, str):
        findings.extend(scan_chat_template_ssti(tmpl, source=display_name))
    elif isinstance(tmpl, list):
        for entry in tmpl:
            if isinstance(entry, dict) and isinstance(entry.get("template"), str):
                findings.extend(
                    scan_chat_template_ssti(
                        entry["template"],
                        source=f"{display_name}:{entry.get('name', 'default')}",
                    )
                )
    return findings


def _check_tokenizer_json(path: Path, display_name: str) -> list[SecurityFinding]:
    try:
        data = json.loads(_read_model_metadata(path))
    except (OSError, ValueError, RecursionError):
        return [SecurityFinding("CRITICAL", "INVALID_MODEL_METADATA", display_name, "Model metadata is unreadable, invalid or exceeds inspection limit")]
    return _scan_chat_template_json_obj(data, display_name)


def _read_model_metadata(path: Path) -> str:
    with open_artifact_file(path) as stream:
        raw = stream.read(MAX_ARCHIVE_METADATA_BYTES + 1)
    if len(raw) > MAX_ARCHIVE_METADATA_BYTES:
        raise ValueError("Model metadata exceeds inspection limit")
    return raw.decode("utf-8")


def _scan_unsafe_weight_bytes(raw: bytes, *, source: str) -> list[SecurityFinding]:
    if raw.startswith(b"PK\x03\x04"):
        findings: list[SecurityFinding] = []
        with contextlib.suppress(zipfile.BadZipFile), zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if (
                    info.filename.lower().endswith((".pkl", ".pickle"))
                    and info.file_size <= _MAX_PICKLE_SCAN_BYTES
                ):
                    with zf.open(info, "r") as member_fh:
                        findings.extend(
                            scan_pickle_bytes(
                                member_fh.read(),
                                source=f"{source}:{info.filename}",
                            )
                        )
        return findings
    return scan_pickle_bytes(raw, source=source)


def _check_zip_archive(path: Path, policy: ModelSecurityPolicy) -> list[SecurityFinding]:
    findings: list[SecurityFinding] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            has_safetensors = False
            for info in safe_zip_members(zf):
                norm = info.filename.replace("\\", "/")
                try:
                    posix = external_relative_path(info.filename)
                except ValueError:
                    findings.append(
                        SecurityFinding(
                            severity="CRITICAL",
                            code="ZIP_PATH_TRAVERSAL",
                            file=norm,
                            message="Unsafe archive member path traversal detected",
                        )
                    )
                    continue
                if info.is_dir():
                    continue
                suffix = posix.suffix.lower()
                if suffix == ".safetensors":
                    with zf.open(info, "r") as member_fh:
                        member_findings = _check_safetensors_stream(
                            member_fh,
                            file_size=info.file_size,
                            display_name=norm,
                            max_header_bytes=policy.max_safetensors_header_bytes,
                        )
                    if member_findings:
                        findings.extend(member_findings)
                    else:
                        has_safetensors = True
                elif suffix in UNSAFE_WEIGHT_EXTENSIONS:
                    findings.append(
                        SecurityFinding(
                            severity="CRITICAL",
                            code="UNSAFE_PICKLE_FORMAT",
                            file=norm,
                            message=f"Unsafe serialized weight member '{norm}' inside archive",
                        )
                    )
                    if info.file_size <= _MAX_PICKLE_SCAN_BYTES:
                        with zf.open(info, "r") as member_fh:
                            findings.extend(scan_pickle_bytes(member_fh.read(_MAX_PICKLE_SCAN_BYTES + 1), source=norm))
                elif suffix == ".py" and not policy.trust_remote_code:
                    findings.append(
                        SecurityFinding(
                            severity="HIGH",
                            code="REMOTE_CODE_FILE_PRESENT",
                            file=norm,
                            message=f"Python code file '{norm}' found inside model archive",
                        )
                    )
                elif policy.scan_chat_template and posix.name in {"tokenizer_config.json", "chat_template.json"}:
                    try:
                        cfg = json.loads(_bounded_zip_read(zf, info, MAX_ARCHIVE_METADATA_BYTES).decode("utf-8"))
                        findings.extend(_scan_chat_template_json_obj(cfg, f"{path.name}:{norm}"))
                    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                        raise ValueError("Invalid model metadata") from None
                elif (
                    policy.scan_chat_template
                    and suffix in {".jinja", ".j2"}
                ):
                    try:
                        findings.extend(
                            scan_chat_template_ssti(
                                _bounded_zip_read(zf, info, _MAX_GGUF_STR_BYTES).decode("utf-8"),
                                source=f"{path.name}:{norm}",
                            )
                        )
                    except UnicodeDecodeError:
                        raise ValueError("Invalid chat template encoding") from None
            if policy.safetensors_only and not has_safetensors:
                findings.append(
                    SecurityFinding(
                        severity="HIGH",
                        code="NO_SAFETENSORS_IN_ARCHIVE",
                        file=path.name,
                        message="Archive contains no .safetensors tensor payload",
                    )
                )
    except (ValueError, zipfile.BadZipFile) as exc:
        findings.append(
            SecurityFinding(
                severity="CRITICAL",
                code="ZIP_PATH_TRAVERSAL" if "Unsafe external relative path" in str(exc) else "CORRUPT_ARCHIVE",
                file=path.name,
                message=f"Corrupt archive: {exc}",
            )
        )
    return findings


def scan_model_artifact(
    path: str | Path,
    *,
    policy: ModelSecurityPolicy | None = None,
) -> dict[str, Any]:
    """Run pure-stdlib supply-chain static checks on a weight file, archive, or checkpoint dir."""
    active_policy = policy or ModelSecurityPolicy()
    target = Path(path)
    findings: list[SecurityFinding] = []
    scanned_files = 0

    try:
        reject_link_ancestors(target)
        linked = False
    except ValueError:
        linked = True
    except OSError:
        linked = False

    if linked:
        findings.append(
            SecurityFinding(
                severity="CRITICAL",
                code="UNSAFE_SYMLINK_IN_ARTIFACT",
                file=str(target.name),
                message="Symlinked model artifact path is not permitted",
            )
        )
    elif not target.exists():
        findings.append(
            SecurityFinding(
                severity="CRITICAL",
                code="ARTIFACT_NOT_FOUND",
                file=str(target.name),
                message=f"Artifact path does not exist: {target.name}",
            )
        )
    elif target.is_file():
        scanned_files = 1
        suffix = target.suffix.lower()
        if suffix in UNSAFE_WEIGHT_EXTENSIONS:
            if active_policy.safetensors_only:
                findings.append(
                    SecurityFinding(
                        severity="CRITICAL",
                        code="UNSAFE_PICKLE_FORMAT",
                        file=target.name,
                        message=f"Unsafe pickle-based weight format '{suffix}' blocked by safetensors-only policy",
                    )
                )
            if target.stat().st_size <= _MAX_PICKLE_SCAN_BYTES:
                findings.extend(
                    _scan_unsafe_weight_bytes(target.read_bytes(), source=target.name)
                )
        elif suffix == ".safetensors":
            findings.extend(_check_safetensors_file(target, active_policy.max_safetensors_header_bytes))
        elif suffix == ".zip":
            findings.extend(_check_zip_archive(target, active_policy))
        elif suffix == ".gguf":
            findings.extend(scan_gguf_metadata(target))
        else:
            findings.append(
                SecurityFinding(
                    severity="CRITICAL",
                    code="UNSUPPORTED_MODEL_FORMAT",
                    file=target.name,
                    message=f"Unsupported model artifact format '{suffix or target.name}'",
                )
            )
    elif target.is_dir():
        for item in artifact_tree_entries(target):
            if is_link_metadata(item.lstat()):
                rel = str(item.relative_to(target))
                findings.append(
                    SecurityFinding(
                        severity="CRITICAL",
                        code="UNSAFE_SYMLINK_IN_ARTIFACT",
                        file=rel,
                        message=f"Symlink '{rel}' is not permitted inside model artifact",
                    )
                )
                continue
            if not item.is_file():
                continue
            scanned_files += 1
            rel = str(item.relative_to(target))
            suffix = item.suffix.lower()
            if suffix in UNSAFE_WEIGHT_EXTENSIONS:
                if active_policy.safetensors_only:
                    findings.append(
                        SecurityFinding(
                            severity="CRITICAL",
                            code="UNSAFE_PICKLE_FORMAT",
                            file=rel,
                            message=f"Unsafe pickle-based weight file '{rel}' blocked by safetensors-only policy",
                        )
                    )
                if item.stat().st_size <= _MAX_PICKLE_SCAN_BYTES:
                    findings.extend(
                        _scan_unsafe_weight_bytes(item.read_bytes(), source=rel)
                    )
            elif suffix == ".safetensors":
                findings.extend(_check_safetensors_file(item, active_policy.max_safetensors_header_bytes))
            elif suffix == ".gguf":
                findings.extend(scan_gguf_metadata(item))
            elif suffix == ".py" and not active_policy.trust_remote_code:
                findings.append(
                    SecurityFinding(
                        severity="HIGH",
                        code="REMOTE_CODE_FILE_PRESENT",
                        file=rel,
                        message=f"Custom model Python module '{rel}' requires trust_remote_code=False isolation",
                    )
                )
            elif active_policy.scan_chat_template:
                if item.name in {"tokenizer_config.json", "chat_template.json"}:
                    findings.extend(_check_tokenizer_json(item, rel))
                elif suffix in {".jinja", ".j2"}:
                    try:
                        findings.extend(
                            scan_chat_template_ssti(
                                _read_model_metadata(item), source=rel
                            )
                        )
                    except (OSError, ValueError):
                        findings.append(SecurityFinding("CRITICAL", "INVALID_MODEL_METADATA", rel, "Chat template is unreadable, invalid or exceeds inspection limit"))

    blocked = any(f.severity == "CRITICAL" for f in findings)
    return {
        "passed": not blocked,
        "blocked": blocked,
        "policy": asdict(active_policy),
        "scanned_files": scanned_files,
        "findings": [f.to_dict() for f in findings],
    }


def assert_model_artifact_safe(
    path: str | Path,
    *,
    policy: ModelSecurityPolicy | None = None,
) -> dict[str, Any]:
    """Verify a model/weight artifact passes supply-chain checks or raise DF618."""
    from dataforge_workbench.studio.models import StudioError

    report = scan_model_artifact(path, policy=policy)
    if report["blocked"]:
        first = report["findings"][0] if report["findings"] else {"message": "Security policy check failed"}
        raise StudioError(
            "DF618",
            f"Blocked unsafe model artifact ({first.get('code', 'POLICY')}): {first.get('message')}",
        )
    return report
