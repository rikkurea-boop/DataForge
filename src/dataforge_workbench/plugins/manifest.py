from __future__ import annotations

import re
import tomllib
from pathlib import Path

from dataforge_workbench.security.paths import open_artifact_file

from .models import (
    CAPABILITIES,
    FORBIDDEN_PERMISSIONS,
    NETWORK_POSTURES,
    PERMISSIONS,
    PLUGIN_API_VERSION,
    PluginError,
    PluginManifest,
)

_FIELDS = frozenset(
    {
        "id", "name", "version", "plugin_api", "description", "author", "license",
        "entrypoint", "capabilities", "permissions", "platforms",
        "dataforge_compatibility", "source", "revision", "dependencies", "health_check",
    }
)
_OPTIONAL_FIELDS = frozenset({"runtime", "network_posture"})
_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_ENTRYPOINT = re.compile(r"^builtin\.[a-z0-9_]+$")
_PYTHON_ENTRYPOINT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")
_DEPENDENCY = re.compile(r"^[A-Za-z0-9_.-]+==[A-Za-z0-9][A-Za-z0-9.+!-]*$")
_CONSTRAINT = re.compile(r"^(>=|>|<=|<|==)(\d+\.\d+\.\d+)$")


def load_manifest(path: str | Path, *, dataforge_version: str = "0.7.0") -> PluginManifest:
    try:
        with open_artifact_file(Path(path)) as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise PluginError("manifest_invalid")
        document = tomllib.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        raise PluginError("manifest_invalid") from None
    if set(document) != {"plugin"} or not isinstance(document["plugin"], dict):
        raise PluginError("manifest_invalid")
    value = document["plugin"]
    if not (_FIELDS <= set(value) <= _FIELDS | _OPTIONAL_FIELDS):
        raise PluginError("manifest_invalid")

    for key in _FIELDS - {"plugin_api", "capabilities", "permissions", "platforms", "dependencies"}:
        if not isinstance(value[key], str) or not value[key] or "\x00" in value[key]:
            raise PluginError("manifest_invalid")
    if not _ID.fullmatch(value["id"]) or not _VERSION.fullmatch(value["version"]):
        raise PluginError("manifest_invalid")
    runtime = value.get("runtime", {"type": "builtin"})
    if not isinstance(runtime, dict) or set(runtime) != {"type"}:
        raise PluginError("manifest_invalid")
    runtime_type = runtime["type"]
    if runtime_type not in {"builtin", "python"}:
        raise PluginError("unavailable")
    if (
        not isinstance(value["entrypoint"], str)
        or (runtime_type == "builtin" and not _ENTRYPOINT.fullmatch(value["entrypoint"]))
        or (runtime_type == "python" and not _PYTHON_ENTRYPOINT.fullmatch(value["entrypoint"]))
    ):
        raise PluginError("manifest_invalid")
    if isinstance(value["plugin_api"], bool) or not isinstance(value["plugin_api"], int):
        raise PluginError("manifest_invalid")
    if value["plugin_api"] != PLUGIN_API_VERSION:
        raise PluginError("api_incompatible")

    capabilities = _string_array(value["capabilities"])
    permissions = _string_array(value["permissions"])
    platforms = _string_array(value["platforms"])
    dependencies = _string_array(value["dependencies"])
    if (
        not capabilities or not set(capabilities) <= CAPABILITIES
        or not set(permissions) <= PERMISSIONS
        or set(permissions) & FORBIDDEN_PERMISSIONS
        or not platforms
        or any(not _DEPENDENCY.fullmatch(item) for item in dependencies)
    ):
        raise PluginError("manifest_invalid")
    if value["source"] not in {"builtin", "community", "local"}:
        raise PluginError("manifest_invalid")
    network_posture = value.get("network_posture", "none")
    if not isinstance(network_posture, str) or network_posture not in NETWORK_POSTURES:
        raise PluginError("manifest_invalid")
    if not _compatible(value["dataforge_compatibility"], dataforge_version):
        raise PluginError("manifest_invalid")

    return PluginManifest(
        plugin_id=value["id"], name=value["name"], version=value["version"],
        plugin_api=value["plugin_api"], description=value["description"],
        author=value["author"], license=value["license"], entrypoint=value["entrypoint"],
        capabilities=capabilities, permissions=permissions, platforms=platforms,
        dataforge_compatibility=value["dataforge_compatibility"], source=value["source"],
        revision=value["revision"], dependencies=dependencies, health_check=value["health_check"],
        runtime_type=runtime_type, network_posture=network_posture,
    )


def _string_array(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise PluginError("manifest_invalid")
    items = tuple(value)
    if len(set(items)) != len(items):
        raise PluginError("manifest_invalid")
    return items


def _compatible(specification: str, version: str) -> bool:
    parts = specification.split(",")
    if not parts or any(not _CONSTRAINT.fullmatch(part.strip()) for part in parts):
        return False
    current = tuple(int(item) for item in version.split("."))
    for part in parts:
        match = _CONSTRAINT.fullmatch(part.strip())
        assert match is not None
        operator, raw = match.groups()
        expected = tuple(int(item) for item in raw.split("."))
        valid = {
            ">=": current >= expected,
            ">": current > expected,
            "<=": current <= expected,
            "<": current < expected,
            "==": current == expected,
        }[operator]
        if not valid:
            return False
    return True
