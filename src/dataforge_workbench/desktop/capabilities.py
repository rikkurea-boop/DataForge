from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from dataforge_workbench.documents.docling import fingerprint_artifact_tree
from dataforge_workbench.media.asr import model_fingerprint
from dataforge_workbench.media.errors import MediaFailure
from dataforge_workbench.media.ffmpeg import FFmpegConfig, FFmpegRuntime
from dataforge_workbench.plugins.registry import application_support_dir

_PATH_KEYS = {"docling_artifacts", "asr_model"}
_CAPABILITY_PLUGINS = {
    "documents": "dataforge-plugin-documents",
    "media": "dataforge-plugin-media",
    "asr": "dataforge-plugin-asr",
}
_EXPECTED_PACKAGES = {
    "documents": {"docling": "2.129.0"},
    "asr": {"faster-whisper": "1.2.1", "ctranslate2": "4.8.2", "av": "18.1.0"},
}
_MAX_PACKAGE_METADATA_BYTES = 1024 * 1024


class CapabilityRegistry:
    """Shared local capability view used by Settings, diagnostics and import routing."""

    def __init__(self, storage_root: Path | None = None) -> None:
        self.storage_root = Path(storage_root or application_support_dir() / "plugins")
        self.settings_path = self.storage_root / "capability-settings.json"

    def paths(self) -> dict[str, str | None]:
        try:
            value = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {key: None for key in _PATH_KEYS}
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return {key: None for key in _PATH_KEYS}
        if not isinstance(value, dict) or set(value) - _PATH_KEYS:
            return {key: None for key in _PATH_KEYS}
        return {
            key: value.get(key) if isinstance(value.get(key), str) else None
            for key in _PATH_KEYS
        }

    def set_path(self, key: str, value: str) -> None:
        if key not in _PATH_KEYS or not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError("invalid capability path")
        path = Path(value)
        if path.is_symlink() or not path.is_dir():
            raise ValueError("capability path is not a regular directory")
        if key == "docling_artifacts":
            fingerprint = fingerprint_artifact_tree(path)
        else:
            try:
                fingerprint = model_fingerprint(path)
            except MediaFailure:
                fingerprint = None
        if fingerprint is None:
            raise ValueError("capability assets failed validation")
        settings = self.paths()
        settings[key] = str(path.resolve())
        self._write_settings(settings)

    def runtime_environment(self, capability: str) -> Path:
        if capability not in _CAPABILITY_PLUGINS:
            raise ValueError("unknown capability")
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        return self.storage_root / "capability-environments" / capability / version

    def site_packages(self, capability: str) -> Path | None:
        environment = self.runtime_environment(capability)
        site_packages = environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
        if self.storage_root.is_symlink():
            return None
        current = site_packages
        while current != self.storage_root and self.storage_root in current.parents:
            if current.is_symlink():
                return None
            current = current.parent
        lock_path = environment / "dataforge-capability.lock"
        if (
            not site_packages.is_dir()
            or lock_path.is_symlink()
            or not lock_path.is_file()
            or lock_path.stat().st_size > 1024 * 1024
            or not _packages_match(
                site_packages, _EXPECTED_PACKAGES[capability], lock_path
            )
        ):
            return None
        return site_packages

    def snapshot(self) -> list[dict[str, Any]]:
        paths = self.paths()
        document_environment = self.site_packages("documents")
        document_fingerprint = (
            fingerprint_artifact_tree(Path(paths["docling_artifacts"]))
            if paths["docling_artifacts"]
            else None
        )
        media_runtime = _ffmpeg_runtime()
        asr_environment = self.site_packages("asr")
        asr_fingerprint = _safe_model_fingerprint(paths["asr_model"])
        result = [
            {
                "id": "documents",
                "state": (
                    "READY" if document_environment and document_fingerprint
                    else "ASSETS_REQUIRED" if document_environment
                    else "NOT_INSTALLED"
                ),
                "formats": [".pdf", ".docx", ".pptx"],
                "ocr_enabled": False,
                "reason": None if document_environment and document_fingerprint else "assets_required" if document_environment else "runtime_required",
                "diagnostic_code": None if document_environment and document_fingerprint else "DF231",
                "fingerprint": document_fingerprint,
            },
            {
                "id": "media",
                "state": "READY" if media_runtime is not None else "RUNTIME_REQUIRED",
                "formats": [".wav", ".mp3", ".m4a", ".flac", ".mp4", ".mov", ".mkv", ".webm"],
                "ocr_enabled": False,
                "reason": None if media_runtime is not None else "ffmpeg_required",
                "diagnostic_code": None if media_runtime is not None else "DF201",
                "fingerprint": media_runtime.fingerprint if media_runtime else None,
            },
            {
                "id": "asr",
                "state": (
                    "READY" if asr_environment and asr_fingerprint
                    else "MODEL_REQUIRED" if asr_environment
                    else "RUNTIME_REQUIRED"
                ),
                "formats": [],
                "ocr_enabled": False,
                "reason": (
                    "model_required" if asr_environment and not asr_fingerprint
                    else None if asr_environment else "runtime_required"
                ),
                "diagnostic_code": None if asr_fingerprint else "DF211" if asr_environment else "DF210",
                "fingerprint": asr_fingerprint,
            },
            {
                "id": "text",
                "state": "READY",
                "formats": [".txt", ".md"],
                "ocr_enabled": False,
                "reason": None,
                "diagnostic_code": None,
                "fingerprint": None,
            },
            {
                "id": "subtitle",
                "state": "READY",
                "formats": [".srt", ".vtt", ".ass", ".ssa"],
                "ocr_enabled": False,
                "reason": None,
                "diagnostic_code": None,
                "fingerprint": None,
            },
        ]
        return result

    def profiles(self, suffix: str) -> list[dict[str, Any]]:
        if suffix in {".txt", ".md"}:
            return [{"id": "text", "available": True, "reason": None}]
        if suffix in {".srt", ".vtt", ".ass", ".ssa"}:
            return [{"id": "subtitle", "available": True, "reason": None}]
        states = {item["id"]: item for item in self.snapshot()}
        if suffix in {".pdf", ".docx", ".pptx"}:
            status = states["documents"]
            return [{"id": "document", "available": status["state"] == "READY", "reason": status["reason"] or (None if status["state"] == "READY" else "optional_runtime_unavailable")}]
        if suffix in {".wav", ".mp3", ".m4a", ".flac", ".mp4", ".mov", ".mkv", ".webm"}:
            media_ready = states["media"]["state"] == "READY"
            asr_ready = states["asr"]["state"] == "READY"
            return [{"id": "media", "available": media_ready and asr_ready, "reason": None if media_ready and asr_ready else states["asr"]["reason"] or states["media"]["reason"]}]
        return []

    def runtime_options(self, profile: str) -> dict[str, Any]:
        paths = self.paths()
        if profile == "document":
            return {"document_policy": "docling", "docling_artifacts": paths["docling_artifacts"]}
        if profile == "media":
            ffmpeg = FFmpegConfig()
            return {
                "ffmpeg": ffmpeg.ffmpeg_executable,
                "ffprobe": ffmpeg.ffprobe_executable,
                "asr_model": paths["asr_model"],
                "asr_device": "cpu",
                "compute_type": "int8",
            }
        return {}

    def worker_site_packages(self, profile: str) -> list[str]:
        capabilities = {"document": ("documents",), "media": ("asr",)}.get(profile, ())
        paths = []
        for capability in capabilities:
            site_packages = self.site_packages(capability)
            if site_packages is None:
                raise ValueError("capability runtime unavailable")
            paths.append(str(site_packages))
        return paths

    def _write_settings(self, value: dict[str, str | None]) -> None:
        self.storage_root.mkdir(parents=True, exist_ok=True)
        if self.settings_path.is_symlink():
            raise ValueError("capability settings is a symlink")
        raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
        temporary = self.storage_root / f".capability-settings-{uuid4().hex}.tmp"
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IRUSR | stat.S_IWUSR)
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.settings_path)
        finally:
            temporary.unlink(missing_ok=True)


def _packages_match(
    site_packages: Path, expected: dict[str, str], lock_path: Path
) -> bool:
    found: dict[str, str] = {}
    try:
        for entry in site_packages.glob("*.dist-info/METADATA"):
            if (
                entry.is_symlink()
                or entry.parent.is_symlink()
                or not entry.is_file()
                or entry.stat().st_size > _MAX_PACKAGE_METADATA_BYTES
            ):
                continue
            fields = {}
            for line in entry.read_text(encoding="utf-8").splitlines():
                if ": " in line:
                    key, value = line.split(": ", 1)
                    if key in {"Name", "Version"}:
                        fields[key] = value
            if set(fields) == {"Name", "Version"}:
                found[fields["Name"].lower().replace("_", "-")] = fields["Version"]
        locked: dict[str, str] = {}
        for line in lock_path.read_text(encoding="utf-8").splitlines():
            name, separator, version = line.partition("==")
            if (
                not separator
                or not name
                or not version
                or any(character.isspace() for character in line)
            ):
                return False
            key = name.lower().replace("_", "-")
            if key in locked:
                return False
            locked[key] = version
    except (OSError, UnicodeDecodeError):
        return False
    return (
        all(found.get(name.lower().replace("_", "-")) == version for name, version in expected.items())
        and found == locked
    )


def _ffmpeg_runtime():
    try:
        return FFmpegRuntime.discover(FFmpegConfig())
    except Exception:  # noqa: BLE001 - optional tool errors are represented as unavailable.
        return None


def _valid_model(value: str) -> bool:
    try:
        model_fingerprint(Path(value))
        return True
    except (MediaFailure, OSError, ValueError):
        return False


def _safe_model_fingerprint(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return model_fingerprint(Path(value))
    except (MediaFailure, OSError, ValueError):
        return None
