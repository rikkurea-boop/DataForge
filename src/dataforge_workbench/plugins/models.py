from __future__ import annotations

from dataclasses import dataclass

PLUGIN_API_VERSION = 1
PLUGIN_PROTOCOL = "dataforge.plugin.v1"

CAPABILITIES = frozenset(
    {
        "source.file", "source.url.inspect", "source.url.direct-file",
        "source.url.web", "source.url.media", "extract.text",
        "extract.document", "extract.media", "asr", "transform", "qa", "export",
        "train", "evaluate", "synthesize", "gpu_compute",
    }
)
NETWORK_POSTURES = frozenset({"none", "optional", "required"})
ASYNC_JOB_STATES = frozenset({"pending", "running", "succeeded", "failed", "cancelled"})
HEALTH_STATES = frozenset({"healthy", "degraded", "unhealthy"})
PERMISSIONS = frozenset(
    {
        "network", "plugin_storage", "workspace.read", "workspace.write",
        "user_selected_file.read", "user_selected_directory.write", "ffmpeg",
        "model_download",
    }
)
FORBIDDEN_PERMISSIONS = frozenset(
    {"arbitrary_shell", "filesystem_unrestricted", "subprocess_unrestricted"}
)
PLUGIN_DIAGNOSTICS = {
    "manifest_invalid": "DF900",
    "api_incompatible": "DF901",
    "permission_denied": "DF902",
    "unavailable": "DF903",
    "health_failed": "DF904",
    "process_start_failed": "DF905",
    "process_crashed": "DF906",
    "protocol_invalid": "DF907",
    "timeout": "DF908",
    "cancelled": "DF909",
    "operation_failed": "DF910",
    "url_unsupported": "DF911",
}


class PluginError(Exception):
    def __init__(self, kind: str, *, detail: str | None = None) -> None:
        self.kind = kind if kind in PLUGIN_DIAGNOSTICS else "operation_failed"
        self.code = PLUGIN_DIAGNOSTICS[self.kind]
        self.detail = detail
        super().__init__(self.code)


@dataclass(frozen=True)
class PluginManifest:
    plugin_id: str
    name: str
    version: str
    plugin_api: int
    description: str
    author: str
    license: str
    entrypoint: str
    capabilities: tuple[str, ...]
    permissions: tuple[str, ...]
    platforms: tuple[str, ...]
    dataforge_compatibility: str
    source: str
    revision: str
    dependencies: tuple[str, ...]
    health_check: str
    runtime_type: str = "builtin"
    network_posture: str = "none"


@dataclass(frozen=True)
class PluginInfo:
    manifest: PluginManifest
    state: str
    enabled: bool
    health: str
    trust_class: str = "UNVERIFIED"
    trusted_revision: str | None = None
    trusted_repository_url: str | None = None
    repository_url: str | None = None
    runtime_dir: str | None = None
    environment_dir: str | None = None
    manifest_sha256: str | None = None
    tree_sha256: str | None = None
    dependency_lock_sha256: str | None = None
    installed_at: str | None = None
    installed_revision: str | None = None
    capability_health: dict[str, dict[str, str]] | None = None

    @property
    def revision(self) -> str:
        return self.installed_revision or self.manifest.revision
