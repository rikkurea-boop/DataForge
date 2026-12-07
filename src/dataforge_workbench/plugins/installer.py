from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from functools import lru_cache
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from dataforge_workbench.security.paths import contained_destination, destination_key

from .manifest import load_manifest
from .models import PluginError, PluginManifest
from .registry import PluginRegistry, _canonical_https_repository, _tree_sha256
from .url_transport import PublicHttpClient

if TYPE_CHECKING:
    from dataforge_workbench.desktop.capabilities import CapabilityRegistry

_MAX_REPOSITORY_BYTES = 128 * 1024 * 1024
_MAX_REPOSITORY_FILES = 5000
_GIT_TIMEOUT = 60.0
_PIP_TIMEOUT = 1800.0
_MAX_LOCK_BYTES = 1024 * 1024
_MAX_METADATA_FILE_BYTES = 1024 * 1024
_MAX_INSTALLED_PACKAGES = 4096
_MAX_PACKAGE_OUTPUT_BYTES = 8192
_MAX_INSTALL_STREAM_CHARS = 1500
_MAX_INSTALL_DETAIL_CHARS = 4096
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_AUTHORIZATION_HEADER = re.compile(
    r"(?im)(\bauthorization\b\s*[:=]\s*)(?:[A-Za-z][A-Za-z0-9_-]*\s+)?[^\s,;]+"
)
_COOKIE_HEADER = re.compile(r"(?im)(\b(?:set-cookie|cookie)\s*:\s*)[^\r\n]+")
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(token|access[_-]?token|password|passwd|secret|api[_-]?key|authorization|cookie)"
    r"(\s*[:=]\s*)[^\s,;&]+"
)
_SECRET_QUERY = re.compile(
    r"(?i)([?&](?:token|access[_-]?token|password|passwd|secret|api[_-]?key|key)=)[^&#\s]+"
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[^\s,;]+")
_URL_CREDENTIALS = re.compile(r"(?i)(https?://)[^/\s@]+@")
_CAPABILITY_DEPENDENCIES = {
    "documents": ("docling==2.129.0",),
    "asr": ("faster-whisper==1.2.1", "ctranslate2==4.8.2", "av==18.1.0"),
}


@dataclass(frozen=True)
class RepositoryInspection:
    repository_url: str
    revision: str
    manifest: PluginManifest
    manifest_sha256: str
    tree_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "repository_url": self.repository_url,
            "revision": self.revision,
            "manifest": asdict(self.manifest),
            "manifest_sha256": self.manifest_sha256,
            "tree_sha256": self.tree_sha256,
        }


class AdapterRequired(Exception):
    pass


class PluginInstaller:
    """Inspect pinned Git content and install only declared wheel dependencies."""

    def __init__(self, registry: PluginRegistry) -> None:
        self.registry = registry
        self.root = registry.storage_root

    def inspect(self, repository_url: str) -> RepositoryInspection:
        if not _canonical_https_repository(repository_url):
            raise PluginError("manifest_invalid")
        git = shutil.which("git")
        if git is None:
            raise PluginError("unavailable")
        output = _git_capture(
            git, ["ls-remote", repository_url, "HEAD"], limit=4096
        )
        rows = output.decode("ascii", errors="strict").splitlines()
        if len(rows) != 1:
            raise PluginError("manifest_invalid")
        fields = rows[0].split("\t")
        if len(fields) != 2 or fields[1] != "HEAD" or not _is_revision(fields[0]):
            raise PluginError("manifest_invalid")
        return self._inspect_revision(git, repository_url, fields[0])

    def install(
        self,
        *,
        repository_url: str,
        revision: str,
        manifest_sha256: str,
        tree_sha256: str,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, object]:
        if not _canonical_https_repository(repository_url) or not _is_revision(revision):
            raise PluginError("manifest_invalid")
        git = shutil.which("git")
        if git is None:
            raise PluginError("unavailable")
        if progress is not None:
            progress("PREPARING")
        with tempfile.TemporaryDirectory(prefix="dataforge-plugin-inspect-") as raw:
            candidate = self._extract_revision(
                git, repository_url, revision, Path(raw) / "repo.git", Path(raw) / "tree",
                progress=progress,
            )
            if progress is not None:
                progress("VERIFYING")
            inspection = self._read_inspection(repository_url, revision, candidate)
            if (
                inspection.manifest_sha256 != manifest_sha256
                or inspection.tree_sha256 != tree_sha256
                or inspection.manifest.plugin_id in self.registry._verified_ids
                or inspection.manifest.plugin_id in {info.manifest.plugin_id for info in self.registry.list()}
            ):
                raise PluginError("manifest_invalid")
            plugin_id = inspection.manifest.plugin_id
            runtime = self.root / "installed" / plugin_id
            environment = self.root / "environments" / plugin_id / revision
            if runtime.exists() or environment.exists():
                raise PluginError("unavailable")
            environment.parent.mkdir(parents=True, exist_ok=True)
            candidate_target = self.root / "staging" / f"{plugin_id}-{revision}"
            candidate_target.parent.mkdir(parents=True, exist_ok=True)
            if candidate_target.exists():
                raise PluginError("unavailable")
            os.replace(candidate, candidate_target)
            environment_created = False
            runtime_created = False
            try:
                if progress is not None:
                    progress("PREPARING")
                environment.mkdir()
                environment_created = True
                site_packages = _plugin_site_packages(environment)
                if inspection.manifest.dependencies:
                    _run_pip(
                        site_packages,
                        list(inspection.manifest.dependencies),
                        progress=progress,
                    )
                if progress is not None:
                    progress("VERIFYING")
                lock = _installed_package_lock(site_packages)
                lock_path = environment / "dataforge-plugin.lock"
                lock_path.write_bytes(lock)
                runtime.parent.mkdir(parents=True, exist_ok=True)
                os.replace(candidate_target, runtime)
                runtime_created = True
                self.registry.discover()
                self.registry.register_installed_plugin(
                    plugin_id,
                    repository_url=repository_url,
                    revision=revision,
                    runtime_dir=str(runtime),
                    environment_dir=str(environment),
                    manifest_sha256=inspection.manifest_sha256,
                    tree_sha256=inspection.tree_sha256,
                    dependency_lock_sha256=hashlib.sha256(lock).hexdigest(),
                    installed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )
                result = self.registry_plugin(plugin_id)
                if progress is not None:
                    progress("READY")
                return result
            except BaseException:
                shutil.rmtree(candidate_target, ignore_errors=True)
                if runtime_created:
                    shutil.rmtree(runtime, ignore_errors=True)
                if environment_created:
                    shutil.rmtree(environment, ignore_errors=True)
                self.registry.discover()
                raise

    def install_capability(
        self,
        capability: str,
        *,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, object]:
        """Install only a first-party, pinned optional runtime into its own venv."""
        operation = "validate_capability"
        try:
            dependencies = _CAPABILITY_DEPENDENCIES.get(capability)
            if dependencies is None:
                raise PluginError("unavailable")
            plugin_id = {"documents": "dataforge-plugin-documents", "asr": "dataforge-plugin-asr"}[capability]
            manifest = self.registry._manifests.get(plugin_id)
            if manifest is None or manifest.source != "builtin" or manifest.dependencies != dependencies:
                raise PluginError("manifest_invalid")
            from dataforge_workbench.state.locks import LocalFileLock, StateBusyError

            lock_path = self.root / "capability-environments" / f".{capability}.install.lock"
            lock = LocalFileLock(lock_path)
            operation = "acquire_install_lock"
            try:
                lock.acquire()
            except StateBusyError:
                raise PluginError("unavailable") from None
            try:
                operation = "install_capability"
                return self._install_capability_locked(
                    capability, dependencies, progress=progress
                )
            finally:
                lock.release()
        except PluginError as exc:
            if exc.detail is not None:
                raise
            detail = (
                f"capability={capability}; stage=PREPARING; operation={operation}; "
                f"diagnostic={exc.code}; cleanup=not_started"
            )
            raise PluginError(exc.kind, detail=detail) from None

    def _install_capability_locked(
        self,
        capability: str,
        dependencies: tuple[str, ...],
        *,
        progress: Callable[[str], None] | None,
    ) -> dict[str, object]:
        from dataforge_workbench.desktop.capabilities import CapabilityRegistry

        phase = "PREPARING"
        operation = "inspect_environment"
        staging_root: Path | None = None
        staging: Path | None = None
        destination: Path | None = None
        backup: Path | None = None

        def report(state: str) -> None:
            nonlocal phase, operation
            phase = state
            operation = {
                "PREPARING": "prepare_environment",
                "DOWNLOADING": "download",
                "INSTALLING": "install",
                "VERIFYING": "verify",
                "READY": "publish_environment",
            }.get(state, "install_capability")
            if progress is not None:
                progress(state)

        try:
            report("PREPARING")
            manager = CapabilityRegistry(self.root)
            destination = manager.runtime_environment(capability)
            if capability == "asr":
                _recover_capability_environment(manager, capability, destination)
            if manager.site_packages(capability) is not None:
                return {"capability": capability, "state": "READY"}
            replace_existing = destination.exists() or destination.is_symlink()
            if replace_existing and (
                capability != "asr"
                or not _capability_environment_matches_lock(manager.storage_root, destination)
            ):
                raise PluginError("unavailable")

            staging_root = self.root / "capability-environments" / ".staging"
            operation = "prepare_staging_root"
            staging_root.mkdir(parents=True, exist_ok=True)
            _clean_capability_staging(staging_root)
            staging = staging_root / f"dataforge-capability-{capability}-{os.getpid()}-{time.time_ns()}"
            staging.mkdir()
            operation = "create_site_packages"
            site_packages = _plugin_site_packages(staging)
            _run_pip(
                site_packages,
                list(dependencies),
                capability=capability,
                progress=report,
            )
            report("VERIFYING")
            operation = "read_installed_package_inventory"
            frozen = _installed_package_lock(site_packages, capability_diagnostics=True)
            operation = "write_capability_lock"
            (staging / "dataforge-capability.lock").write_bytes(frozen)
            operation = "verify_capability_lock"
            if not _capability_packages_match(
                site_packages, dependencies, staging / "dataforge-capability.lock"
            ):
                raise PluginError(
                    "operation_failed",
                    detail=(
                        "verification_category=capability_lock; "
                        "failure=installed inventory does not match its lock"
                    ),
                )
            operation = "prepare_publish_destination"
            destination.parent.mkdir(parents=True, exist_ok=True)
            phase = "PUBLISHING"
            operation = "publish_environment"
            if replace_existing:
                backup = destination.parent / f"dataforge-capability-{capability}-previous"
                if backup.exists() or backup.is_symlink():
                    raise PluginError("unavailable")
                os.replace(destination, backup)
            os.replace(staging, destination)
            staging = None
            if backup is not None:
                _remove_managed_staging(backup, destination.parent)
                backup = None
            report("READY")
            return {
                "capability": capability,
                "state": "READY",
                "dependency_lock_sha256": hashlib.sha256(frozen).hexdigest(),
            }
        except BaseException as exc:
            cleanup = "not_started"
            cleanup_code: str | None = None
            if backup is not None and destination is not None:
                try:
                    if backup.exists() and not destination.exists():
                        os.replace(backup, destination)
                    backup = None
                except OSError:
                    cleanup = "failed"
                    cleanup_code = "DF910"
            if staging is not None and staging_root is not None:
                try:
                    _remove_managed_staging(staging, staging_root)
                    if cleanup != "failed":
                        cleanup = "complete"
                except PluginError as cleanup_exc:
                    cleanup = "failed"
                    cleanup_code = cleanup_exc.code
                except OSError:
                    cleanup = "failed"
                    cleanup_code = "DF910"
            if not isinstance(exc, Exception):
                raise
            code = exc.code if isinstance(exc, PluginError) else "DF910"
            kind = exc.kind if isinstance(exc, PluginError) else "operation_failed"
            body = exc.detail if isinstance(exc, PluginError) else None
            if body:
                body = _sanitize_package_output(
                    body.encode("utf-8", errors="replace"),
                    limit=_MAX_INSTALL_DETAIL_CHARS,
                )
            else:
                category = (
                    f"verification_category={operation}"
                    if phase == "VERIFYING"
                    else "failure_category=installer"
                )
                body = f"{category}; error_type={type(exc).__name__}"
            prefix = (
                f"capability={capability}; stage={phase}; operation={operation}; "
                f"diagnostic={code}; cleanup={cleanup}"
                + (f"; cleanup_diagnostic={cleanup_code}" if cleanup_code else "")
            )
            available = max(0, _MAX_INSTALL_DETAIL_CHARS - len(prefix) - 1)
            detail = f"{prefix}\n{body[-available:]}" if available else prefix[:_MAX_INSTALL_DETAIL_CHARS]
            raise PluginError(kind, detail=detail) from None

    def registry_plugin(self, plugin_id: str) -> dict[str, object]:
        info = self.registry.info(plugin_id)
        return {
            "manifest": asdict(info.manifest),
            "revision": info.revision,
            "state": info.state,
            "enabled": info.enabled,
            "health": info.health,
            "trust_class": info.trust_class,
            "trusted_revision": info.trusted_revision,
            "repository_url": info.repository_url,
            "manifest_sha256": info.manifest_sha256,
            "tree_sha256": info.tree_sha256,
            "dependency_lock_sha256": info.dependency_lock_sha256,
            "installed_at": info.installed_at,
        }

    def _inspect_revision(
        self, git: str, repository_url: str, revision: str
    ) -> RepositoryInspection:
        with tempfile.TemporaryDirectory(prefix="dataforge-plugin-inspect-") as raw:
            root = Path(raw)
            tree = self._extract_revision(git, repository_url, revision, root / "repo.git", root / "tree")
            return self._read_inspection(repository_url, revision, tree)

    def _extract_revision(
        self,
        git: str,
        repository_url: str,
        revision: str,
        repository: Path,
        destination: Path,
        *,
        progress: Callable[[str], None] | None = None,
    ) -> Path:
        repository.mkdir()
        _git_capture(git, ["init", "--bare", str(repository)], limit=4096)
        if progress is not None:
            progress("DOWNLOADING")
        _git_capture(
            git,
            ["-C", str(repository), "fetch", "--depth=1", "--no-tags", repository_url, revision],
            limit=4096,
        )
        actual = _git_capture(
            git, ["-C", str(repository), "rev-parse", "FETCH_HEAD"], limit=256
        ).decode("ascii", errors="strict").strip()
        if actual != revision:
            raise PluginError("manifest_invalid")
        archive = _git_archive(git, repository, revision)
        _extract_archive(archive, destination)
        return destination

    def _read_inspection(
        self, repository_url: str, revision: str, tree: Path
    ) -> RepositoryInspection:
        manifest_path = tree / "dataforge-plugin.toml"
        try:
            if (
                manifest_path.is_symlink()
                or not manifest_path.is_file()
                or manifest_path.stat().st_size > 1024 * 1024
            ):
                raise FileNotFoundError
            manifest_bytes = manifest_path.read_bytes()
            manifest = load_manifest(
                manifest_path, dataforge_version=self.registry.dataforge_version
            )
        except FileNotFoundError:
            raise AdapterRequired from None
        if manifest.source != "community":
            raise PluginError("manifest_invalid")
        tree_hash = _tree_sha256(tree)
        if tree_hash is None:
            raise PluginError("manifest_invalid")
        return RepositoryInspection(
            repository_url=repository_url,
            revision=revision,
            manifest=manifest,
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            tree_sha256=tree_hash,
        )


def _is_revision(value: str) -> bool:
    return len(value) in {40, 64} and all(char in "0123456789abcdef" for char in value)


def _subprocess_env() -> dict[str, str]:
    return {
        "HOME": str(Path.home()),
        "PATH": os.environ.get("PATH", ""),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_INPUT": "1",
        "PIP_DEFAULT_TIMEOUT": "30",
        "PIP_RETRIES": "0",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


@lru_cache(maxsize=8)
def _require_git_dns_pinning(git: str) -> None:
    try:
        result = subprocess.run([git, "help", "--config"], stdin=subprocess.DEVNULL,
            capture_output=True, env=_subprocess_env(), timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise PluginError("operation_failed") from None
    if result.returncode or b"http.curloptResolve" not in result.stdout.splitlines():
        raise PluginError("unavailable")


def _git_capture(git: str, arguments: list[str], *, limit: int) -> bytes:
    repository = Path(arguments[arguments.index("-C") + 1]) if "fetch" in arguments and "-C" in arguments else None
    network_options = []
    for argument in arguments:
        if not argument.startswith("https://"):
            continue
        if not _canonical_https_repository(argument):
            raise PluginError("manifest_invalid")
        _require_git_dns_pinning(git)
        parsed = urlsplit(argument)
        address = PublicHttpClient()._addresses(parsed.hostname, 443, time.monotonic() + _GIT_TIMEOUT)[0]
        address = f"[{address}]" if ":" in address else address
        network_options.extend(["-c", f"http.curloptResolve={parsed.hostname}:443:{address}"])
    command = [
        git,
        "-c", "core.hooksPath=/dev/null",
        "-c", "credential.helper=",
        "-c", "protocol.allow=never",
        "-c", "protocol.https.allow=always",
        "-c", "http.followRedirects=false",
        "-c", "http.proxy=",
        "-c", "http.sslVerify=true",
        *network_options,
        *arguments,
    ]
    process = None
    try:
        with tempfile.TemporaryFile() as output:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.DEVNULL, env=_subprocess_env(), start_new_session=(os.name != "nt"))
            deadline = time.monotonic() + _GIT_TIMEOUT
            while process.poll() is None:
                _check_git_repository_budget(repository)
                if os.fstat(output.fileno()).st_size > limit or time.monotonic() >= deadline:
                    raise PluginError("operation_failed")
                time.sleep(0.025)
            output.seek(0)
            _check_git_repository_budget(repository)
            raw = output.read(limit + 1)
            if process.returncode != 0 or len(raw) > limit:
                raise PluginError("operation_failed")
            return raw
    except (OSError, subprocess.TimeoutExpired):
        raise PluginError("operation_failed") from None
    finally:
        if process is not None:
            if process.poll() is None:
                if os.name != "nt":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except OSError:
                        process.kill()
                else:
                    with contextlib.suppress(OSError, subprocess.SubprocessError):
                        subprocess.run(
                            ["taskkill.exe", "/F", "/T", "/PID", str(process.pid)],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            check=False,
                        )
                    process.kill()
            process.wait()


def _check_git_repository_budget(repository: Path | None) -> None:
    if repository is None:
        return
    count = total = 0
    for directory, dirs, files in os.walk(repository, followlinks=False):
        count += len(dirs) + len(files)
        if count > _MAX_REPOSITORY_FILES:
            raise PluginError("operation_failed")
        for name in files:
            try:
                total += (Path(directory) / name).lstat().st_size
            except FileNotFoundError:
                continue
            if total > _MAX_REPOSITORY_BYTES:
                raise PluginError("operation_failed")


def _git_archive(git: str, repository: Path, revision: str) -> Path:
    archive = repository.parent / "source.tar"
    try:
        with archive.open("xb") as output:
            process = subprocess.Popen(
                [git, "-c", "core.hooksPath=/dev/null", "-C", str(repository), "archive", "--format=tar", revision],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                env=_subprocess_env(),
            )
            deadline = time.monotonic() + _GIT_TIMEOUT
            while process.poll() is None:
                if archive.stat().st_size > _MAX_REPOSITORY_BYTES or time.monotonic() >= deadline:
                    process.kill()
                    process.wait()
                    raise PluginError("operation_failed")
                time.sleep(0.025)
        if process.returncode != 0 or archive.stat().st_size > _MAX_REPOSITORY_BYTES:
            raise PluginError("operation_failed")
        return archive
    except (OSError, subprocess.TimeoutExpired):
        raise PluginError("operation_failed") from None


def _extract_archive(archive: Path, destination: Path) -> None:
    destination.mkdir()
    destinations = set()
    count = 0
    total = 0
    try:
        with tarfile.open(archive, mode="r|") as stream:
            for member in stream:
                count += 1
                if count > _MAX_REPOSITORY_FILES:
                    raise PluginError("manifest_invalid")
                try:
                    key = destination_key(member.name)
                    if key in destinations:
                        raise ValueError("Duplicate normalized archive destination")
                    destinations.add(key)
                    target = contained_destination(destination, member.name)
                except ValueError:
                    raise PluginError("manifest_invalid") from None
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise PluginError("manifest_invalid")
                total += member.size
                if count > _MAX_REPOSITORY_FILES or total > _MAX_REPOSITORY_BYTES:
                    raise PluginError("manifest_invalid")
                target.parent.mkdir(parents=True, exist_ok=True)
                source = stream.extractfile(member)
                if source is None:
                    raise PluginError("manifest_invalid")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=65536)
                target.chmod(0o755 if member.mode & 0o111 else 0o644)
    except (OSError, tarfile.TarError, PluginError):
        shutil.rmtree(destination, ignore_errors=True)
        raise PluginError("manifest_invalid") from None


def _clean_capability_staging(root: Path) -> None:
    if root.is_symlink() or not root.is_dir():
        raise PluginError("manifest_invalid")
    for path in root.iterdir():
        if not path.name.startswith("dataforge-capability-"):
            continue
        _remove_managed_staging(path, root)


def _capability_packages_match(
    site_packages: Path, dependencies: tuple[str, ...], lock_path: Path
) -> bool:
    from dataforge_workbench.desktop.capabilities import _packages_match

    expected = {
        package.partition("==")[0]: package.partition("==")[2]
        for package in dependencies
    }
    return _packages_match(site_packages, expected, lock_path)


def _capability_environment_matches_lock(storage_root: Path, environment: Path) -> bool:
    if storage_root.is_symlink() or environment.is_symlink() or not environment.is_dir():
        return False
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_packages = environment / "lib" / version / "site-packages"
    current = site_packages
    while current != storage_root and storage_root in current.parents:
        if current.is_symlink():
            return False
        current = current.parent
    lock_path = environment / "dataforge-capability.lock"
    try:
        if (
            not site_packages.is_dir()
            or lock_path.is_symlink()
            or not lock_path.is_file()
            or lock_path.stat().st_size > _MAX_LOCK_BYTES
        ):
            return False
        return _installed_package_lock(
            site_packages, capability_diagnostics=True
        ) == lock_path.read_bytes()
    except (OSError, PluginError):
        return False


def _recover_capability_environment(
    manager: CapabilityRegistry, capability: str, destination: Path
) -> None:
    backup = destination.parent / f"dataforge-capability-{capability}-previous"
    if not backup.exists() and not backup.is_symlink():
        return
    if not _capability_environment_matches_lock(manager.storage_root, backup):
        raise PluginError("unavailable")
    if destination.exists() or destination.is_symlink():
        if manager.site_packages(capability) is None:
            raise PluginError("unavailable")
        _remove_managed_staging(backup, destination.parent)
        return
    os.replace(backup, destination)


def _remove_managed_staging(path: Path, root: Path) -> None:
    try:
        if (
            path.is_symlink()
            or path.parent.resolve() != root.resolve()
            or not path.name.startswith("dataforge-capability-")
        ):
            raise PluginError("manifest_invalid")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    except OSError:
        raise PluginError("operation_failed") from None


def _plugin_site_packages(environment: Path) -> Path:
    site_packages = (
        environment
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    site_packages.mkdir(parents=True)
    return site_packages


def _installed_package_lock(
    site_packages: Path, *, capability_diagnostics: bool = False
) -> bytes:
    packages: dict[str, str] = {}

    def inventory_error(
        reason: str,
        *,
        entry: Path | None = None,
        exc: Exception | None = None,
        package_count: int | None = None,
        validation_failure: str | None = None,
    ) -> PluginError:
        if not capability_diagnostics:
            return PluginError("operation_failed")
        parts = [
            "verification_category=installed_package_inventory",
            f"metadata_operation={reason}",
        ]
        if package_count is not None:
            parts.append(f"package_count={package_count}")
        if validation_failure is not None:
            parts.append(f"validation_failure={validation_failure}")
            if validation_failure == "metadata_file_too_large":
                parts.append(f"limit_bytes={_MAX_METADATA_FILE_BYTES}")
        if entry is not None:
            distribution = entry.parent.name.removesuffix(".dist-info")
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,255}", distribution):
                parts.append(f"distribution={distribution}")
        if exc is not None:
            parts.append(f"error_type={type(exc).__name__}")
            if isinstance(exc, UnicodeDecodeError):
                message = "package metadata is not valid UTF-8"
            elif isinstance(exc, OSError) and exc.strerror:
                message = exc.strerror
            else:
                message = str(exc)
            message = message.replace(str(site_packages), "<capability-site-packages>")
            if entry is not None:
                message = message.replace(str(entry), "<package-metadata>")
            safe_message = _sanitize_package_output(
                message.encode("utf-8", errors="replace"), limit=512
            )
            safe_message = " ".join(safe_message.replace(";", ",").split())
            if safe_message:
                parts.append(f"error_text={safe_message}")
        return PluginError("operation_failed", detail="; ".join(parts))

    try:
        entries = sorted(site_packages.glob("*.dist-info/METADATA"))
    except Exception as exc:
        if not capability_diagnostics and not isinstance(exc, (OSError, UnicodeDecodeError)):
            raise
        raise inventory_error("enumerate_metadata", exc=exc) from None
    if len(entries) > _MAX_INSTALLED_PACKAGES:
        raise inventory_error("limit_package_count", package_count=len(entries))
    for entry in entries:
        try:
            if entry.is_symlink():
                validation_failure = "metadata_file_is_symlink"
            elif entry.parent.is_symlink():
                validation_failure = "metadata_directory_is_symlink"
            elif not entry.is_file():
                validation_failure = "metadata_not_regular_file"
            elif entry.stat().st_size > _MAX_METADATA_FILE_BYTES:
                validation_failure = "metadata_file_too_large"
            else:
                validation_failure = None
        except Exception as exc:
            if not capability_diagnostics and not isinstance(exc, (OSError, UnicodeDecodeError)):
                raise
            raise inventory_error("inspect_metadata_file", entry=entry, exc=exc) from None
        if validation_failure is not None:
            raise inventory_error(
                "validate_metadata_file",
                entry=entry,
                validation_failure=validation_failure,
            )
        try:
            lines = entry.read_text(encoding="utf-8").splitlines()
        except Exception as exc:
            if not capability_diagnostics and not isinstance(exc, (OSError, UnicodeDecodeError)):
                raise
            raise inventory_error("read_metadata", entry=entry, exc=exc) from None
        metadata: dict[str, str] = {}
        for line in lines:
            if ": " in line:
                key, value = line.split(": ", 1)
                if key in {"Name", "Version"}:
                    metadata[key] = value
        if set(metadata) != {"Name", "Version"}:
            raise inventory_error("validate_metadata_headers", entry=entry)
        name, version = metadata["Name"], metadata["Version"]
        if re.fullmatch(r"[A-Za-z0-9_.-]{1,256}", name) is None:
            raise inventory_error("validate_package_name", entry=entry)
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+!-]{0,255}", version) is None:
            raise inventory_error("validate_package_version", entry=entry)
        key = name.lower().replace("_", "-")
        if key in packages:
            raise inventory_error("reject_duplicate_package", entry=entry)
        packages[key] = f"{name}=={version}"
    lock = "".join(f"{packages[key]}\n" for key in sorted(packages)).encode("utf-8")
    if len(lock) > _MAX_LOCK_BYTES:
        raise inventory_error("limit_lock_size")
    return lock


def _run_pip(
    site_packages: Path,
    dependencies: list[str],
    *,
    capability: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> None:
    if not dependencies:
        return
    environment_root = site_packages.parents[2]
    wheelhouse = environment_root / ".wheelhouse"
    if wheelhouse.exists() or wheelhouse.is_symlink():
        raise PluginError("unavailable")
    wheelhouse.mkdir()
    deadline = time.monotonic() + _PIP_TIMEOUT
    try:
        for operation, target, state in (
            ("download", wheelhouse, "DOWNLOADING"),
            ("install", site_packages, "INSTALLING"),
        ):
            if progress is not None:
                progress(state)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PluginError("operation_failed")
            _run_package_worker(
                operation,
                environment_root,
                target,
                wheelhouse,
                dependencies,
                capability if operation == "install" else None,
                timeout=remaining,
                diagnostic_context=capability,
                stage=state,
            )
    finally:
        if wheelhouse.is_symlink() or wheelhouse.parent.resolve() != environment_root.resolve():
            raise PluginError("manifest_invalid")
        shutil.rmtree(wheelhouse)


def _run_package_worker(
    operation: str,
    environment_root: Path,
    target: Path,
    wheelhouse: Path,
    dependencies: list[str],
    capability: str | None,
    *,
    timeout: float,
    diagnostic_context: str | None = None,
    stage: str = "INSTALLING",
) -> None:
    environment = _subprocess_env()
    environment["PIP_CONFIG_FILE"] = os.devnull
    if not getattr(sys, "frozen", False):
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        command = [sys.executable, "-m", "dataforge_workbench.desktop", "--package-worker"]
    else:
        command = [sys.executable, "--package-worker"]
    request = json.dumps(
        {
            "operation": operation,
            "environment": str(environment_root),
            "target": str(target),
            "requirements": dependencies,
            "capability": capability,
        },
        separators=(",", ":"),
    ).encode("utf-8") + b"\n"
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            cwd=environment_root,
            shell=False,
        )
    except OSError as exc:
        detail = (
            _package_failure_detail(stage, operation, "start-failed", stderr=type(exc).__name__)
            if diagnostic_context is not None
            else None
        )
        raise PluginError("operation_failed", detail=detail) from None

    captured: dict[str, tuple[bytes, bool]] = {
        "stdout": (b"", False),
        "stderr": (b"", False),
    }

    def drain(name: str, stream) -> None:
        output = bytearray()
        truncated = False
        try:
            while chunk := stream.read(4096):
                output.extend(chunk)
                if len(output) > _MAX_PACKAGE_OUTPUT_BYTES:
                    del output[:-_MAX_PACKAGE_OUTPUT_BYTES]
                    truncated = True
        except OSError:
            pass
        finally:
            stream.close()
            captured[name] = (bytes(output), truncated)

    readers = [
        threading.Thread(target=drain, args=("stdout", process.stdout), daemon=True),
        threading.Thread(target=drain, args=("stderr", process.stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()
    try:
        try:
            process.stdin.write(request)
        except BrokenPipeError:
            pass
        finally:
            process.stdin.close()
        try:
            returncode = process.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            returncode = None
            timed_out = True
    except OSError as exc:
        process.kill()
        process.wait()
        detail = (
            _package_failure_detail(stage, operation, "io-failed", stderr=type(exc).__name__)
            if diagnostic_context is not None
            else None
        )
        raise PluginError("operation_failed", detail=detail) from None
    finally:
        for reader in readers:
            reader.join(timeout=2)

    if timed_out or returncode != 0:
        result = "timeout" if timed_out else returncode
        detail = (
            _package_failure_detail(
                stage,
                operation,
                result,
                stdout=captured["stdout"][0],
                stderr=captured["stderr"][0],
                stdout_truncated=captured["stdout"][1],
                stderr_truncated=captured["stderr"][1],
            )
            if diagnostic_context is not None
            else None
        )
        raise PluginError("operation_failed", detail=detail)


def _package_failure_detail(
    stage: str,
    operation: str,
    result: int | str,
    *,
    stdout: bytes = b"",
    stderr: bytes = b"",
    stdout_truncated: bool = False,
    stderr_truncated: bool = False,
) -> str:
    outcome = f"exit_code={result}" if isinstance(result, int) else f"result={result}"
    header = f"failure_category=subprocess; stage={stage}; operation={operation}; {outcome}"
    streams = [
        (label, raw, truncated)
        for label, raw, truncated in (
            ("stdout", stdout, stdout_truncated),
            ("stderr", stderr, stderr_truncated),
        )
        if raw
    ]
    if not streams:
        return f"{header}\nNo installer output was captured."

    labels_size = sum(len(label) + 2 for label, _, _ in streams)
    separators_size = len(streams)
    output_budget = _MAX_INSTALL_DETAIL_CHARS - len(header) - labels_size - separators_size
    base_limit, remainder = divmod(output_budget, len(streams))
    parts = [header]
    for index, (label, raw, truncated) in enumerate(streams):
        limit = base_limit + (1 if index < remainder else 0)
        parts.append(
            f"{label}: {_sanitize_package_output(raw, limit=limit, truncated=truncated)}"
        )
    return "\n".join(parts)


def _sanitize_package_output(
    raw: bytes,
    *,
    limit: int = _MAX_INSTALL_STREAM_CHARS,
    truncated: bool = False,
) -> str:
    text = raw.decode("utf-8", errors="replace")
    if truncated:
        _, separator, text = text.partition("\n")
        text = (
            "[leading truncated output line omitted]\n" + text
            if separator
            else "[truncated output line omitted]"
        )
    text = _ANSI_ESCAPE.sub("", text)
    text = _URL_CREDENTIALS.sub(r"\1<redacted>@", text)
    text = _SECRET_QUERY.sub(r"\1<redacted>", text)
    text = _AUTHORIZATION_HEADER.sub(r"\1<redacted>", text)
    text = _COOKIE_HEADER.sub(r"\1<redacted>", text)
    text = _BEARER_TOKEN.sub("Bearer <redacted>", text)
    text = _SECRET_ASSIGNMENT.sub(r"\1\2<redacted>", text)
    home = str(Path.home())
    if home:
        text = text.replace(home, "~")
    text = "".join(character for character in text if character in "\n\t" or ord(character) >= 32)
    return text[-limit:]
