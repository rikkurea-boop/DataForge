from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .manifest import load_manifest
from .models import HEALTH_STATES, PluginError, PluginInfo, PluginManifest


class PluginRegistry:
    def __init__(
        self,
        *,
        storage_root: Path | None = None,
        manifest_roots: list[Path] | None = None,
        dataforge_version: str = "0.6.0",
    ) -> None:
        self.storage_root = Path(storage_root or application_support_dir() / "plugins")
        self.path = self.storage_root / "registry.json"
        self.manifest_roots = manifest_roots or [
            Path(__file__).parent / "builtin",
            self.storage_root / "installed",
        ]
        self.dataforge_version = dataforge_version
        self._manifests: dict[str, PluginManifest] = {}
        self._verified_ids: set[str] = set()
        self._errors: dict[str, str] = {}
        self._state_invalid = False
        self._developer_mode = False
        self._state = self._read_state()
        self.discover()

    def discover(self) -> tuple[PluginInfo, ...]:
        manifests: dict[str, PluginManifest] = {}
        verified_ids: set[str] = set()
        errors: dict[str, str] = {}
        for root in self.manifest_roots:
            try:
                paths = sorted(root.glob("*/dataforge-plugin.toml"))
            except OSError:
                continue
            for path in paths:
                try:
                    manifest = load_manifest(path, dataforge_version=self.dataforge_version)
                    if manifest.plugin_id in manifests:
                        raise PluginError("manifest_invalid")
                    manifests[manifest.plugin_id] = manifest
                    if root.resolve() == (Path(__file__).parent / "builtin").resolve():
                        verified_ids.add(manifest.plugin_id)
                except PluginError as exc:
                    errors[path.parent.name] = exc.code
        self._manifests = manifests
        self._verified_ids = verified_ids
        self._errors = errors
        return self.list()

    def list(self) -> tuple[PluginInfo, ...]:
        return tuple(self.info(plugin_id) for plugin_id in sorted(self._manifests))

    def info(self, plugin_id: str) -> PluginInfo:
        manifest = self._manifests.get(plugin_id)
        if manifest is None:
            raise PluginError("unavailable")
        if self._state_invalid:
            return PluginInfo(manifest, "FAILED", False, "FAILED", "UNVERIFIED")
        default_enabled = plugin_id in self._verified_ids
        entry = self._state.get(plugin_id, {"enabled": default_enabled, "health": "UNKNOWN"})
        enabled = entry.get("enabled") is True
        health = entry.get("health") if isinstance(entry.get("health"), str) else "UNKNOWN"
        trust_class = (
            "DATAFORGE_VERIFIED" if plugin_id in self._verified_ids else
            "COMMUNITY" if manifest.source == "community" else
            "LOCAL_DEVELOPMENT" if manifest.source == "local" else "UNVERIFIED"
        )
        trusted_revision = entry.get("trusted_revision")
        repository_url = entry.get("repository_url")
        installed_revision = entry.get("installed_revision")
        is_verified = plugin_id in self._verified_ids
        revision_trusted = is_verified or (
            self._developer_mode
            and trusted_revision == (installed_revision or manifest.revision)
            and isinstance(trusted_revision, str)
            and entry.get("trusted_repository_url") == repository_url
            and isinstance(repository_url, str)
        )
        status = (
            "BLOCKED_BY_TRUST" if not revision_trusted else
            "DISABLED" if not enabled else
            health if health != "UNKNOWN" else "ENABLED"
        )
        return PluginInfo(
            manifest=manifest,
            state=status,
            enabled=enabled,
            health=health,
            trust_class=trust_class,
            trusted_revision=trusted_revision if isinstance(trusted_revision, str) else None,
            trusted_repository_url=(
                entry.get("trusted_repository_url")
                if isinstance(entry.get("trusted_repository_url"), str)
                else None
            ),
            repository_url=repository_url if isinstance(repository_url, str) else None,
            runtime_dir=entry.get("runtime_dir"),
            environment_dir=entry.get("environment_dir"),
            manifest_sha256=entry.get("manifest_sha256"),
            tree_sha256=entry.get("tree_sha256"),
            dependency_lock_sha256=entry.get("dependency_lock_sha256"),
            installed_at=entry.get("installed_at"),
            installed_revision=installed_revision,
            capability_health=entry.get("capability_health") if isinstance(entry.get("capability_health"), dict) else None,
        )

    def state(self, plugin_id: str) -> str:
        return self.info(plugin_id).state

    def set_enabled(self, plugin_id: str, enabled: bool) -> None:
        if self._state_invalid or plugin_id not in self._manifests or not isinstance(enabled, bool):
            raise PluginError("unavailable")
        if enabled:
            self.validate_enable(plugin_id)
        current = dict(self._state.get(plugin_id, {
            "enabled": plugin_id in self._verified_ids, "health": "UNKNOWN"
        }))
        current["enabled"] = enabled
        if not enabled:
            current["health"] = "DISABLED"
        elif current.get("health") == "DISABLED":
            current["health"] = "UNKNOWN"
        self._state[plugin_id] = current
        self._write_state()

    def validate_enable(self, plugin_id: str) -> None:
        if self._state_invalid or plugin_id not in self._manifests:
            raise PluginError("unavailable")
        manifest = self._manifests[plugin_id]
        current = self._state.get(plugin_id, {})
        if plugin_id not in self._verified_ids and not (
            self._developer_mode
            and current.get("trusted_revision") == (current.get("installed_revision") or manifest.revision)
            and current.get("trusted_repository_url") == current.get("repository_url")
        ):
            raise PluginError("permission_denied")

    @property
    def developer_mode(self) -> bool:
        return self._developer_mode

    def set_developer_mode(self, enabled: bool) -> None:
        if self._state_invalid or not isinstance(enabled, bool):
            raise PluginError("unavailable")
        self._developer_mode = enabled
        self._write_state()

    def register_installed_plugin(
        self,
        plugin_id: str,
        *,
        repository_url: str,
        revision: str,
        runtime_dir: str,
        environment_dir: str,
        manifest_sha256: str,
        tree_sha256: str,
        dependency_lock_sha256: str,
        installed_at: str,
    ) -> None:
        manifest = self._manifests.get(plugin_id)
        runtime = Path(runtime_dir)
        environment = Path(environment_dir)
        expected_runtime = self.storage_root / "installed" / plugin_id
        expected_environment = self.storage_root / "environments" / plugin_id / revision
        manifest_path = runtime / "dataforge-plugin.toml"
        if (
            self._state_invalid
            or manifest is None
            or plugin_id in self._verified_ids
            or not all(
                isinstance(value, str) and value
                for value in (
                    repository_url, revision, runtime_dir, environment_dir,
                    manifest_sha256, tree_sha256, dependency_lock_sha256, installed_at,
                )
            )
            or re.fullmatch(r"[0-9a-f]{40,64}", revision) is None
            or not _canonical_https_repository(repository_url)
            or runtime.absolute() != expected_runtime.absolute()
            or environment.absolute() != expected_environment.absolute()
            or not runtime.is_dir()
            or not environment.is_dir()
            or _has_symlink_component(runtime)
            or _has_symlink_component(environment)
            or _contains_symlinks(runtime)
            or manifest_path.is_symlink()
            or not manifest_path.is_file()
            or hashlib.sha256(manifest_path.read_bytes()).hexdigest() != manifest_sha256
            or re.fullmatch(r"[0-9a-f]{64}", manifest_sha256) is None
            or re.fullmatch(r"[0-9a-f]{64}", tree_sha256) is None
            or re.fullmatch(r"[0-9a-f]{64}", dependency_lock_sha256) is None
            or _tree_sha256(runtime) != tree_sha256
            or not (environment / "dataforge-plugin.lock").is_file()
            or hashlib.sha256((environment / "dataforge-plugin.lock").read_bytes()).hexdigest()
            != dependency_lock_sha256
        ):
            raise PluginError("manifest_invalid")
        current = dict(self._state.get(plugin_id, {"enabled": False, "health": "UNKNOWN"}))
        if current.get("repository_url") not in {None, repository_url}:
            current.pop("trusted_revision", None)
            current.pop("trusted_repository_url", None)
        current.update(
            enabled=False,
            health="UNKNOWN",
            trust_class="UNVERIFIED",
            trusted_revision=None,
            trusted_repository_url=None,
            installed_revision=revision,
            repository_url=repository_url,
            runtime_dir=runtime_dir,
            environment_dir=environment_dir,
            manifest_sha256=manifest_sha256,
            tree_sha256=tree_sha256,
            dependency_lock_sha256=dependency_lock_sha256,
            installed_at=installed_at,
        )
        self._state[plugin_id] = current
        self._write_state()

    def trust_revision(self, plugin_id: str, repository_url: str, revision: str) -> None:
        manifest = self._manifests.get(plugin_id)
        current = self._state.get(plugin_id, {})
        if (
            self._state_invalid
            or manifest is None
            or not self._developer_mode
            or not isinstance(revision, str)
            or revision != current.get("installed_revision", manifest.revision)
            or not isinstance(repository_url, str)
            or current.get("repository_url") != repository_url
            or plugin_id in self._verified_ids
        ):
            raise PluginError("permission_denied")
        current = dict(current)
        current["trusted_revision"] = revision
        current["trusted_repository_url"] = repository_url
        current["enabled"] = False
        current["health"] = "UNKNOWN"
        self._state[plugin_id] = current
        self._write_state()

    def remove_plugin(self, plugin_id: str) -> None:
        info = self.info(plugin_id)
        if plugin_id in self._verified_ids or re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", plugin_id) is None:
            raise PluginError("permission_denied")
        runtime = self.storage_root / "installed" / plugin_id
        environment = self.storage_root / "environments" / plugin_id / info.revision
        if (
            info.runtime_dir != str(runtime)
            or info.environment_dir != str(environment)
            or _has_symlink_component(runtime)
            or _has_symlink_component(environment)
            or not runtime.is_dir()
            or not environment.is_dir()
        ):
            raise PluginError("manifest_invalid")
        try:
            shutil.rmtree(runtime)
            shutil.rmtree(environment)
        except OSError:
            raise PluginError("operation_failed") from None
        self._state.pop(plugin_id, None)
        self._write_state()
        self.discover()

    def verify_installed_plugin(self, plugin_id: str) -> tuple[Path, Path]:
        info = self.info(plugin_id)
        if info.manifest.runtime_type != "python":
            raise PluginError("unavailable")
        runtime = Path(info.runtime_dir or "")
        environment = Path(info.environment_dir or "")
        expected_runtime = self.storage_root / "installed" / plugin_id
        expected_environment = (
            self.storage_root / "environments" / plugin_id / info.revision
        )
        manifest_path = runtime / "dataforge-plugin.toml"
        try:
            valid = (
                runtime.absolute() == expected_runtime.absolute()
                and environment.absolute() == expected_environment.absolute()
                and runtime.is_dir()
                and environment.is_dir()
                and not _has_symlink_component(runtime)
                and not _has_symlink_component(environment)
                and not _contains_symlinks(runtime)
                and not manifest_path.is_symlink()
                and manifest_path.is_file()
                and hashlib.sha256(manifest_path.read_bytes()).hexdigest() == info.manifest_sha256
                and _tree_sha256(runtime) == info.tree_sha256
                and hashlib.sha256((environment / "dataforge-plugin.lock").read_bytes()).hexdigest()
                == info.dependency_lock_sha256
                and load_manifest(manifest_path, dataforge_version=self.dataforge_version) == info.manifest
            )
        except (OSError, PluginError):
            valid = False
        if not valid:
            raise PluginError("manifest_invalid")
        return runtime, environment

    def set_health(
        self,
        plugin_id: str,
        health: str,
        *,
        capability_health: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        if self._state_invalid or plugin_id not in self._manifests or health not in {
            "READY", "DEGRADED", "MISSING_DEPENDENCY", "NEEDS_DOWNLOAD", "FAILED", "INCOMPATIBLE", "UNKNOWN", "DISABLED"
        }:
            raise PluginError("unavailable")
        current = dict(self._state.get(plugin_id, {"enabled": True}))
        current["health"] = health
        if capability_health is not None:
            normalized_caps = _normalize_capability_health(capability_health)
            if normalized_caps is None:
                raise PluginError("health_failed")
            current["capability_health"] = normalized_caps
        else:
            current.pop("capability_health", None)
        self._state[plugin_id] = current
        self._write_state()

    def is_capability_ready(self, plugin_id: str, capability: str) -> bool:
        if plugin_id not in self._manifests:
            return False
        info = self.info(plugin_id)
        if not info.enabled or info.state in {
            "FAILED", "INCOMPATIBLE", "MISSING_DEPENDENCY", "NEEDS_DOWNLOAD",
            "BLOCKED_BY_TRUST", "DISABLED",
        }:
            return False
        if capability not in info.manifest.capabilities:
            return False
        if info.capability_health and capability in info.capability_health:
            return info.capability_health[capability].get("state") in {"healthy", "degraded"}
        return True

    def resolve_optional(self, capability: str) -> PluginManifest | None:
        for manifest in self._manifests.values():
            if self.is_capability_ready(manifest.plugin_id, capability):
                return manifest
        return None

    def resolve(self, capability: str) -> PluginManifest:
        manifest = self.resolve_optional(capability)
        if manifest is None:
            raise PluginError("unavailable")
        return manifest

    def _read_state(self) -> dict[str, dict[str, Any]]:
        try:
            info = self.path.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                self._state_invalid = True
                return {}
            if info.st_size > 1024 * 1024:
                self._state_invalid = True
                return {}
            with self.path.open("r", encoding="utf-8") as stream:
                value = json.load(stream, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
        except FileNotFoundError:
            return {}
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
            self._state_invalid = True
            return {}
        if not isinstance(value, dict):
            self._state_invalid = True
            return {}
        version = value.get("schema_version")
        if version == "dataforge.plugin-registry.v2":
            if set(value) != {"schema_version", "developer_mode", "plugins"} or not isinstance(value.get("developer_mode"), bool):
                self._state_invalid = True
                return {}
            self._developer_mode = value["developer_mode"]
        elif version == "dataforge.plugin-registry.v1":
            if set(value) != {"schema_version", "plugins"}:
                self._state_invalid = True
                return {}
        else:
            self._state_invalid = True
            return {}
        plugins = value.get("plugins")
        if (
            not isinstance(plugins, dict)
            or len(plugins) > 256
        ):
            self._state_invalid = True
            return {}
        allowed_health = {
            "READY", "DEGRADED", "MISSING_DEPENDENCY", "NEEDS_DOWNLOAD", "FAILED",
            "INCOMPATIBLE", "UNKNOWN", "DISABLED",
        }
        if any(
            not isinstance(key, str)
            or not isinstance(entry, dict)
            or not {"enabled", "health"} <= set(entry)
            or set(entry) - {
                "enabled", "health", "trust_class", "trusted_revision", "repository_url",
                "trusted_repository_url", "runtime_dir", "environment_dir",
                "manifest_sha256", "tree_sha256", "dependency_lock_sha256", "installed_at",
                "installed_revision", "capability_health",
            }
            or not isinstance(entry["enabled"], bool)
            or not isinstance(entry["health"], str)
            or entry["health"] not in allowed_health
            or (
                "capability_health" in entry
                and entry["capability_health"] is not None
                and _normalize_capability_health(entry["capability_health"]) is None
            )
            or not isinstance(entry.get("trust_class", "UNVERIFIED"), str)
            or entry.get("trust_class", "UNVERIFIED") not in {
                "DATAFORGE_VERIFIED", "COMMUNITY", "LOCAL_DEVELOPMENT", "UNVERIFIED"
            }
            or any(
                name in entry and entry[name] is not None and not isinstance(entry[name], str)
                for name in (
                    "trusted_revision", "repository_url", "runtime_dir", "environment_dir",
                    "trusted_repository_url", "manifest_sha256", "installed_at",
                    "tree_sha256", "dependency_lock_sha256", "installed_revision",
                )
            )
            or (
                entry.get("installed_revision") is not None
                and re.fullmatch(r"[0-9a-f]{40,64}", entry["installed_revision"]) is None
            )
            for key, entry in plugins.items()
        ):
            self._state_invalid = True
            return {}
        return plugins

    def _write_state(self) -> None:
        self.storage_root.mkdir(parents=True, exist_ok=True)
        if self.storage_root.is_symlink():
            raise PluginError("manifest_invalid")
        payload = json.dumps(
            {
                "schema_version": "dataforge.plugin-registry.v2",
                "developer_mode": self._developer_mode,
                "plugins": self._state,
            },
            ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
        fd, raw_path = tempfile.mkstemp(prefix="registry.", suffix=".tmp", dir=self.storage_root)
        temp = Path(raw_path)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.path)
        finally:
            temp.unlink(missing_ok=True)


def application_support_dir() -> Path:
    home = Path.home()
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", home / "AppData" / "Roaming")) / "DataForge"
    if sys_platform() == "darwin":
        return home / "Library" / "Application Support" / "DataForge"
    return Path(os.environ.get("XDG_DATA_HOME", home / ".local" / "share")) / "dataforge"


def sys_platform() -> str:
    import sys

    return sys.platform


def _normalize_capability_health(value: object) -> dict[str, dict[str, str]] | None:
    if not isinstance(value, Mapping):
        return None
    normalized: dict[str, dict[str, str]] = {}
    for cap, info in value.items():
        if not isinstance(cap, str) or not cap or not isinstance(info, Mapping):
            return None
        state = info.get("state")
        if not isinstance(state, str) or state not in HEALTH_STATES:
            return None
        entry: dict[str, str] = {"state": state}
        if "reason" in info and info["reason"] is not None:
            if not isinstance(info["reason"], str):
                return None
            entry["reason"] = info["reason"]
        normalized[cap] = entry
    return normalized


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite JSON value")


def _canonical_https_repository(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme == "https"
            and parsed.hostname is not None
            and parsed.hostname.isascii()
            and parsed.hostname == parsed.hostname.lower()
            and parsed.username is None
            and parsed.password is None
            and parsed.port in {None, 443}
            and parsed.query == ""
            and parsed.fragment == ""
            and parsed.netloc in {parsed.hostname, f"{parsed.hostname}:443"}
            and parsed.path.startswith("/")
            and ".." not in parsed.path.split("/")
            and not any(char.isspace() or ord(char) < 32 for char in value)
            and value == f"https://{parsed.netloc}{parsed.path.rstrip('/') or '/'}"
        )
    except ValueError:
        return False


def _has_symlink_component(path: Path) -> bool:
    current = path.absolute()
    while current != current.parent:
        try:
            if current.is_symlink():
                return True
        except OSError:
            return True
        current = current.parent
    return False


def _contains_symlinks(root: Path) -> bool:
    try:
        return any(path.is_symlink() for path in root.rglob("*"))
    except OSError:
        return True


def _tree_sha256(root: Path) -> str | None:
    digest = hashlib.sha256()
    total = 0
    count = 0
    try:
        for directory, names, files in os.walk(root, followlinks=False):
            names.sort()
            files.sort()
            if any((Path(directory) / name).is_symlink() for name in names):
                return None
            for name in files:
                path = Path(directory) / name
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    return None
                count += 1
                total += info.st_size
                if count > 5000 or total > 128 * 1024 * 1024:
                    return None
                relative = path.relative_to(root).as_posix().encode("utf-8")
                digest.update(len(relative).to_bytes(4, "big"))
                digest.update(relative)
                digest.update((info.st_mode & 0o111).to_bytes(2, "big"))
                digest.update(info.st_size.to_bytes(8, "big"))
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(65536), b""):
                        digest.update(chunk)
        return digest.hexdigest()
    except (OSError, ValueError, OverflowError):
        return None
