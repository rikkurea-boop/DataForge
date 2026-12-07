from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event

import pytest

import dataforge_workbench.plugins.installer as installer_module
import dataforge_workbench.plugins.registry as registry_module
from dataforge_workbench.desktop.capabilities import CapabilityRegistry
from dataforge_workbench.plugins.host import PluginHost
from dataforge_workbench.plugins.installer import AdapterRequired, PluginInstaller
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.plugins.registry import PluginRegistry

REVISION = "a" * 40
REPOSITORY_URL = "https://example.invalid/controlled/plugin"


def _archive(path: Path, *, plugin_api: int = 1, include_manifest: bool = True) -> None:
    manifest = (
        "[plugin]\n"
        'id = "controlled-repository-plugin"\n'
        'name = "Controlled fixture"\n'
        'version = "1.0.0"\n'
        f"plugin_api = {plugin_api}\n"
        'description = "Test fixture"\n'
        'author = "DataForge"\n'
        'license = "MIT"\n'
        'entrypoint = "sample_plugin:handle"\n'
        'capabilities = ["transform"]\n'
        'permissions = ["plugin_storage"]\n'
        'platforms = ["macos-arm64"]\n'
        'dataforge_compatibility = ">=0.1.0,<1.0.0"\n'
        'source = "community"\n'
        f'revision = "{REVISION}"\n'
        'dependencies = []\n'
        'health_check = "health"\n'
        "\n[plugin.runtime]\n"
        'type = "python"\n'
    )
    source = (
        "from pathlib import Path\n"
        "Path(__import__('os').environ['PLUGIN_MARKER']).write_text('ran')\n"
        "def handle(operation, payload):\n"
        "    return {'state': 'healthy'} if operation == 'health' else payload\n"
    )
    with tarfile.open(path, "w") as archive:
        for name, content in [
            ("dataforge-plugin.toml", manifest),
            ("sample_plugin.py", source),
        ] if include_manifest else [("README.md", "adapter required")]:
            encoded = content.encode()
            member = tarfile.TarInfo(name)
            member.size = len(encoded)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(encoded))


def _mock_git(monkeypatch, archive: Path) -> None:
    monkeypatch.setattr(installer_module.shutil, "which", lambda _name: "/usr/bin/git")

    def capture(_git: str, args: list[str], *, limit: int) -> bytes:
        if args == ["ls-remote", REPOSITORY_URL, "HEAD"]:
            return f"{REVISION}\tHEAD\n".encode()
        if "rev-parse" in args:
            return f"{REVISION}\n".encode()
        assert limit >= 256
        return b"ok"

    monkeypatch.setattr(installer_module, "_git_capture", capture)
    monkeypatch.setattr(installer_module, "_git_archive", lambda *_args: archive)


def test_inspect_and_install_pin_revision_without_executing_plugin(tmp_path: Path, monkeypatch) -> None:
    source_archive = tmp_path / "fixture.tar"
    _archive(source_archive)
    _mock_git(monkeypatch, source_archive)
    registry = PluginRegistry(storage_root=tmp_path / "plugins")
    installer = PluginInstaller(registry)
    marker = tmp_path / "plugin-executed"
    monkeypatch.setenv("PLUGIN_MARKER", str(marker))

    inspection = installer.inspect(REPOSITORY_URL)
    installed = installer.install(
        repository_url=inspection.repository_url,
        revision=inspection.revision,
        manifest_sha256=inspection.manifest_sha256,
        tree_sha256=inspection.tree_sha256,
    )

    assert inspection.revision == REVISION
    assert inspection.manifest.permissions == ("plugin_storage",)
    assert installed["state"] == "BLOCKED_BY_TRUST"
    assert installed["enabled"] is False
    assert installed["dependency_lock_sha256"]
    assert marker.exists() is False
    runtime, environment = registry.verify_installed_plugin("controlled-repository-plugin")
    assert runtime.is_dir() and environment.is_dir()


def test_incompatible_repository_api_is_rejected_before_execution(tmp_path: Path, monkeypatch) -> None:
    source_archive = tmp_path / "incompatible.tar"
    _archive(source_archive, plugin_api=2)
    _mock_git(monkeypatch, source_archive)
    marker = tmp_path / "plugin-executed"
    monkeypatch.setenv("PLUGIN_MARKER", str(marker))

    with pytest.raises(PluginError) as error:
        PluginInstaller(PluginRegistry(storage_root=tmp_path / "plugins")).inspect(REPOSITORY_URL)

    assert error.value.code == "DF901"
    assert not marker.exists()


def test_generic_repository_is_classified_as_adapter_required(tmp_path: Path, monkeypatch) -> None:
    source_archive = tmp_path / "generic.tar"
    _archive(source_archive, include_manifest=False)
    _mock_git(monkeypatch, source_archive)

    with pytest.raises(AdapterRequired):
        PluginInstaller(PluginRegistry(storage_root=tmp_path / "plugins")).inspect(REPOSITORY_URL)


@pytest.mark.usefixtures("community_plugin_worker_on_windows")
def test_local_git_repository_round_trips_exact_commit_through_install_and_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "dataforge-plugin.toml").write_text(
        "[plugin]\n"
        'id = "controlled-local-git-plugin"\n'
        'name = "Controlled local Git plugin"\n'
        'version = "1.0.0"\n'
        "plugin_api = 1\n"
        'description = "Local acceptance fixture"\n'
        'author = "DataForge"\n'
        'license = "MIT"\n'
        'entrypoint = "sample_plugin:handle"\n'
        'capabilities = ["transform"]\n'
        'permissions = ["plugin_storage"]\n'
        'platforms = ["macos-arm64"]\n'
        'dataforge_compatibility = ">=0.1.0,<1.0.0"\n'
        'source = "community"\n'
        'revision = "release-1.0.0"\n'
        "dependencies = []\n"
        'health_check = "health"\n'
        "\n[plugin.runtime]\n"
        'type = "python"\n',
        encoding="utf-8",
    )
    (source / "sample_plugin.py").write_text(
        "def handle(operation, payload):\n"
        "    return {'state': 'healthy'} if operation == 'health' else payload\n",
        encoding="utf-8",
    )
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", str(source)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(source), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(source), "config", "user.name", "DataForge Test"], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(["git", "-C", str(source), "commit", "-m", "fixture"], check=True, capture_output=True)
    revision = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subprocess.run(["git", "clone", "--bare", str(source), str(remote)], check=True, capture_output=True)
    repository_url = remote.as_uri()

    monkeypatch.setattr(installer_module, "_canonical_https_repository", lambda _url: True)
    monkeypatch.setattr(registry_module, "_canonical_https_repository", lambda _url: True)

    def local_git_capture(git: str, arguments: list[str], *, limit: int) -> bytes:
        result = subprocess.run(
            [git, "-c", "protocol.file.allow=always", *arguments],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=installer_module._GIT_TIMEOUT,
            check=False,
        )
        if result.returncode != 0 or len(result.stdout) > limit:
            raise PluginError("operation_failed")
        return result.stdout

    monkeypatch.setattr(installer_module, "_git_capture", local_git_capture)
    registry = PluginRegistry(storage_root=tmp_path / "plugins")
    installer = PluginInstaller(registry)
    inspection = installer.inspect(repository_url)

    assert inspection.revision == revision
    assert inspection.manifest.revision == "release-1.0.0"
    installed = installer.install(
        repository_url=repository_url,
        revision=inspection.revision,
        manifest_sha256=inspection.manifest_sha256,
        tree_sha256=inspection.tree_sha256,
    )
    assert installed["revision"] == revision
    assert installed["manifest"]["revision"] == "release-1.0.0"
    assert installed["state"] == "BLOCKED_BY_TRUST"

    registry = PluginRegistry(storage_root=tmp_path / "plugins")
    info = registry.info("controlled-local-git-plugin")
    assert info.revision == revision
    assert info.manifest.revision == "release-1.0.0"
    registry.set_developer_mode(True)
    registry.trust_revision(info.manifest.plugin_id, repository_url, revision)
    host = PluginHost(registry)
    assert registry.info(info.manifest.plugin_id).enabled is False
    assert host.health(info.manifest.plugin_id) == {"state": "healthy"}
    with pytest.raises(PluginError):
        host.invoke(info.manifest.plugin_id, "process", {})
    registry.set_enabled(info.manifest.plugin_id, True)
    assert host.invoke(info.manifest.plugin_id, "process", {}) == {}

    registry.set_enabled(info.manifest.plugin_id, False)
    assert host.health(info.manifest.plugin_id) == {"state": "healthy"}
    with pytest.raises(PluginError):
        host.invoke(info.manifest.plugin_id, "process", {})
    registry.set_enabled(info.manifest.plugin_id, True)
    assert host.health(info.manifest.plugin_id) == {"state": "healthy"}

    runtime, environment = registry.verify_installed_plugin(info.manifest.plugin_id)
    registry.remove_plugin(info.manifest.plugin_id)
    assert not runtime.exists()
    assert not environment.exists()
    assert registry.info("dataforge-plugin-documents").state == "ENABLED"


def test_concurrent_capability_install_does_not_clean_active_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = PluginRegistry(storage_root=tmp_path / "plugins")
    installer = PluginInstaller(registry)
    staging_root = registry.storage_root / "capability-environments" / ".staging"
    active_staging = staging_root / "dataforge-capability-documents-active"
    cleanup_entered = Event()
    allow_cleanup_to_finish = Event()
    cleanup_calls = 0

    def controlled_cleanup(root: Path) -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1
        if cleanup_calls == 1:
            active_staging.mkdir(parents=True)
            cleanup_entered.set()
            assert allow_cleanup_to_finish.wait(timeout=5)
        else:
            shutil.rmtree(active_staging, ignore_errors=True)

    def install_locked(
        capability: str,
        dependencies: tuple[str, ...],
        *,
        progress,
    ) -> dict[str, object]:
        installer_module._clean_capability_staging(staging_root)
        return {"capability": capability, "state": "READY"}

    monkeypatch.setattr(installer_module, "_clean_capability_staging", controlled_cleanup)
    monkeypatch.setattr(installer, "_install_capability_locked", install_locked)

    with ThreadPoolExecutor(max_workers=1) as executor:
        first_install = executor.submit(installer.install_capability, "documents")
        assert cleanup_entered.wait(timeout=5)
        try:
            with pytest.raises(PluginError) as error:
                PluginInstaller(registry).install_capability("documents")
            assert error.value.code == "DF903"
            assert active_staging.is_dir()
            assert cleanup_calls == 1
        finally:
            allow_cleanup_to_finish.set()
        assert first_install.result(timeout=5) == {
            "capability": "documents",
            "state": "READY",
        }


def test_capability_install_cleans_failed_staging_and_allows_retry_without_touching_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_root = tmp_path / "support" / "plugins"
    registry = PluginRegistry(storage_root=storage_root)
    installer = PluginInstaller(registry)
    sidecar = tmp_path / "Contents" / "MacOS" / "dataforge-sidecar"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_bytes(b"packaged sidecar remains untouched")
    initial_sidecar = sidecar.read_bytes()
    attempts = 0

    def install_packages(
        site_packages: Path,
        _dependencies: list[str],
        *,
        capability: str | None = None,
        progress=None,
    ) -> None:
        nonlocal attempts
        assert capability == "documents"
        if progress is not None:
            progress("INSTALLING")
        attempts += 1
        if attempts == 1:
            (site_packages / "partial-install.marker").write_text("partial")
            raise PluginError("operation_failed", detail="stage=INSTALLING; exit_code=1")
        distribution = site_packages / "docling-2.129.0.dist-info"
        distribution.mkdir()
        (distribution / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: docling\nVersion: 2.129.0\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(installer_module, "_run_pip", install_packages)
    monkeypatch.setattr("dataforge_workbench.desktop.capabilities._ffmpeg_runtime", lambda: None)
    capabilities = CapabilityRegistry(storage_root)

    with pytest.raises(PluginError) as error:
        installer.install_capability("documents")
    assert error.value.code == "DF910"
    assert error.value.detail.startswith(
        "capability=documents; stage=INSTALLING; operation=install; "
        "diagnostic=DF910; cleanup=complete\n"
    )
    assert error.value.detail.endswith("stage=INSTALLING; exit_code=1")
    assert capabilities.site_packages("documents") is None
    staging = storage_root / "capability-environments" / ".staging"
    assert list(staging.iterdir()) == []
    assert sidecar.read_bytes() == initial_sidecar

    installed = installer.install_capability("documents")
    assert installed["state"] == "READY"
    assert installed["dependency_lock_sha256"]
    assert capabilities.site_packages("documents") is not None
    lock = capabilities.runtime_environment("documents") / "dataforge-capability.lock"
    assert lock.read_text(encoding="utf-8") == "docling==2.129.0\n"
    assert sidecar.read_bytes() == initial_sidecar


def _write_asr_runtime(site_packages: Path, av_version: str) -> bytes:
    for name, version in (
        ("av", av_version),
        ("faster-whisper", "1.2.1"),
        ("ctranslate2", "4.8.2"),
    ):
        distribution = site_packages / f"{name.replace('-', '_')}-{version}.dist-info"
        distribution.mkdir()
        (distribution / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            encoding="utf-8",
        )
    return installer_module._installed_package_lock(site_packages)


@pytest.mark.parametrize("interrupted_publish", [False, True])
def test_asr_capability_install_replaces_a_consistent_outdated_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted_publish: bool
) -> None:
    storage_root = tmp_path / "support" / "plugins"
    registry = PluginRegistry(storage_root=storage_root)
    installer = PluginInstaller(registry)
    capabilities = CapabilityRegistry(storage_root)
    destination = capabilities.runtime_environment("asr")
    old_site = destination / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    old_site.mkdir(parents=True)
    old_lock = _write_asr_runtime(old_site, "19.0.1")
    (destination / "dataforge-capability.lock").write_bytes(old_lock)
    if interrupted_publish:
        backup = destination.parent / "dataforge-capability-asr-previous"
        installer_module.os.replace(destination, backup)
    assert capabilities.site_packages("asr") is None

    def install_packages(site_packages: Path, dependencies: list[str], *, capability=None, progress=None) -> None:
        assert capability == "asr"
        assert dependencies == list(installer_module._CAPABILITY_DEPENDENCIES["asr"])
        if progress is not None:
            progress("INSTALLING")
        _write_asr_runtime(site_packages, "18.1.0")

    monkeypatch.setattr(installer_module, "_run_pip", install_packages)

    result = installer.install_capability("asr")

    assert result["state"] == "READY"
    assert capabilities.site_packages("asr") == old_site
    assert (destination / "dataforge-capability.lock").read_text(encoding="utf-8").splitlines() == [
        "av==18.1.0",
        "ctranslate2==4.8.2",
        "faster-whisper==1.2.1",
    ]
    assert list(destination.parent.glob("dataforge-capability-asr-previous")) == []
    assert list((storage_root / "capability-environments" / ".staging").iterdir()) == []


def test_asr_capability_install_restores_old_runtime_when_publish_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_root = tmp_path / "support" / "plugins"
    registry = PluginRegistry(storage_root=storage_root)
    installer = PluginInstaller(registry)
    capabilities = CapabilityRegistry(storage_root)
    destination = capabilities.runtime_environment("asr")
    old_site = destination / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    old_site.mkdir(parents=True)
    old_lock = _write_asr_runtime(old_site, "19.0.1")
    (destination / "dataforge-capability.lock").write_bytes(old_lock)

    def install_packages(site_packages: Path, *_args, **_kwargs) -> None:
        _write_asr_runtime(site_packages, "18.1.0")

    original_replace = installer_module.os.replace

    def fail_stage_publish(source, target) -> None:
        if Path(source).parent.name == ".staging" and Path(target) == destination:
            raise OSError("injected staging publish failure")
        original_replace(source, target)

    monkeypatch.setattr(installer_module, "_run_pip", install_packages)
    monkeypatch.setattr(installer_module.os, "replace", fail_stage_publish)

    with pytest.raises(PluginError):
        installer.install_capability("asr")

    assert old_site.is_dir()
    assert (destination / "dataforge-capability.lock").read_bytes() == old_lock
    assert installer_module._installed_package_lock(old_site) == old_lock
    assert list(destination.parent.glob("dataforge-capability-asr-previous")) == []
    assert list((storage_root / "capability-environments" / ".staging").iterdir()) == []


def test_asr_capability_install_does_not_replace_an_unverified_existing_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_root = tmp_path / "support" / "plugins"
    registry = PluginRegistry(storage_root=storage_root)
    installer = PluginInstaller(registry)
    destination = CapabilityRegistry(storage_root).runtime_environment("asr")
    site_packages = destination / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    site_packages.mkdir(parents=True)
    old_lock = _write_asr_runtime(site_packages, "19.0.1")
    (destination / "dataforge-capability.lock").write_bytes(b"tampered lock\n")
    install_called = False

    def unexpected_install(*_args, **_kwargs) -> None:
        nonlocal install_called
        install_called = True

    monkeypatch.setattr(installer_module, "_run_pip", unexpected_install)

    with pytest.raises(PluginError):
        installer.install_capability("asr")

    assert not install_called
    assert installer_module._installed_package_lock(site_packages) == old_lock
    assert (destination / "dataforge-capability.lock").read_bytes() == b"tampered lock\n"


def test_document_capability_install_does_not_replace_an_existing_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_root = tmp_path / "support" / "plugins"
    registry = PluginRegistry(storage_root=storage_root)
    installer = PluginInstaller(registry)
    destination = CapabilityRegistry(storage_root).runtime_environment("documents")
    site_packages = destination / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    distribution = site_packages / "docling-2.128.0.dist-info"
    distribution.mkdir(parents=True)
    (distribution / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: docling\nVersion: 2.128.0\n",
        encoding="utf-8",
    )
    old_lock = installer_module._installed_package_lock(site_packages)
    (destination / "dataforge-capability.lock").write_bytes(old_lock)
    install_called = False

    def unexpected_install(*_args, **_kwargs) -> None:
        nonlocal install_called
        install_called = True

    monkeypatch.setattr(installer_module, "_run_pip", unexpected_install)

    with pytest.raises(PluginError):
        installer.install_capability("documents")

    assert not install_called
    assert installer_module._installed_package_lock(site_packages) == old_lock
    assert (destination / "dataforge-capability.lock").read_bytes() == old_lock


def test_capability_worker_error_detail_is_bounded_sanitized_and_identifies_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = tmp_path / "runtime"
    environment.mkdir()
    secret = "token=do-not-show-this\nAuthorization: Basic do-not-show-basic"

    class FailedProcess:
        returncode = 17

        def __init__(self, *_args, **_kwargs) -> None:
            self.stdin = BytesIO()
            self.stdout = BytesIO(b"download started\n" + b"x" * 24000)
            self.stderr = BytesIO(b"pip failed\n" + b"y" * 24000 + b"\n" + secret.encode())

        def wait(self, timeout=None) -> int:
            return self.returncode

    monkeypatch.setattr(installer_module.subprocess, "Popen", FailedProcess)

    with pytest.raises(PluginError) as error:
        installer_module._run_package_worker(
            "download",
            environment,
            environment / ".wheelhouse",
            environment / ".wheelhouse",
            ["docling==2.129.0"],
            None,
            timeout=1,
            diagnostic_context="documents",
            stage="DOWNLOADING",
        )

    detail = error.value.detail
    assert error.value.code == "DF910"
    assert detail is not None
    assert "stage=DOWNLOADING" in detail
    assert "operation=download" in detail
    assert "exit_code=17" in detail
    assert len(detail) <= installer_module._MAX_INSTALL_DETAIL_CHARS
    assert "do-not-show-this" not in detail
    assert "do-not-show-basic" not in detail
    assert "token=<redacted>" in detail
    assert "Authorization: <redacted>" in detail


@pytest.mark.parametrize(
    ("failure_mode", "expected"),
    [
        ("malformed", "metadata_operation=validate_metadata_headers"),
        ("enumeration", "metadata_operation=enumerate_metadata"),
        ("metadata_symlink", "validation_failure=metadata_file_is_symlink"),
        ("parent_symlink", "validation_failure=metadata_directory_is_symlink"),
        ("not_regular", "validation_failure=metadata_not_regular_file"),
        (
            "oversized",
            f"validation_failure=metadata_file_too_large; limit_bytes={installer_module._MAX_METADATA_FILE_BYTES}",
        ),
        ("unreadable", "error_type=PermissionError"),
        ("safe_message", "error_text=metadata version cannot be parsed"),
        ("secret_message", "Authorization: <redacted>"),
    ],
)
def test_capability_inventory_failure_has_safe_verifying_evidence_and_cleans_staging(
    tmp_path, monkeypatch, failure_mode: str, expected: str
) -> None:
    registry = PluginRegistry(storage_root=tmp_path / "plugins")
    installer = PluginInstaller(registry)

    def install_packages(site_packages: Path, *_args, **_kwargs) -> None:
        if failure_mode == "enumeration":
            return
        distribution = site_packages / "docling-2.129.0.dist-info"
        distribution.mkdir()
        metadata = distribution / "METADATA"
        if failure_mode == "metadata_symlink":
            target = site_packages / "metadata-target"
            target.write_text(
                "Metadata-Version: 2.1\nName: docling\nVersion: 2.129.0\n",
                encoding="utf-8",
            )
            metadata.symlink_to(target)
        elif failure_mode == "parent_symlink":
            distribution.rmdir()
            target = site_packages / "real-dist-info"
            target.mkdir()
            (target / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: docling\nVersion: 2.129.0\n", encoding="utf-8"
            )
            distribution.symlink_to(target, target_is_directory=True)
        elif failure_mode == "not_regular":
            metadata.mkdir()
        elif failure_mode == "oversized":
            metadata.write_bytes(
                b"x" * (installer_module._MAX_METADATA_FILE_BYTES + 1)
            )
        else:
            metadata.write_text(
                "Name: docling\n" if failure_mode == "malformed" else
                "Metadata-Version: 2.1\nName: docling\nVersion: 2.129.0\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(installer_module, "_run_pip", install_packages)
    if failure_mode in {"enumeration", "unreadable", "safe_message", "secret_message"}:
        original_glob = Path.glob
        original_read_text = Path.read_text

        def fail_inventory_glob(path: Path, pattern: str):
            if failure_mode == "enumeration" and path.name == "site-packages":
                raise PermissionError(13, "Permission denied", str(path))
            return original_glob(path, pattern)

        def fail_metadata_read(path: Path, *args, **kwargs):
            if path.name == "METADATA":
                if failure_mode == "unreadable":
                    raise PermissionError(13, "Permission denied", str(path))
                if failure_mode == "safe_message":
                    raise RuntimeError("metadata version cannot be parsed")
                if failure_mode == "secret_message":
                    raise RuntimeError(
                        "Authorization: Bearer fake-diagnostic-secret; "
                        "token=fake-diagnostic-secret"
                    )
            return original_read_text(path, *args, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(Path, "glob", fail_inventory_glob)
            scoped.setattr(Path, "read_text", fail_metadata_read)
            with pytest.raises(PluginError) as failure:
                installer.install_capability("documents")
    else:
        with pytest.raises(PluginError) as failure:
            installer.install_capability("documents")

    detail = failure.value.detail
    assert failure.value.code == "DF910"
    assert "capability=documents" in detail
    assert "stage=VERIFYING" in detail
    assert "operation=read_installed_package_inventory" in detail
    assert "verification_category=installed_package_inventory" in detail
    assert expected in detail
    assert "cleanup=complete" in detail
    assert len(detail) <= installer_module._MAX_INSTALL_DETAIL_CHARS
    assert str(tmp_path) not in detail
    assert "fake-diagnostic-secret" not in detail
    if failure_mode == "secret_message":
        assert "<redacted>" in detail
    if failure_mode == "malformed":
        assert "distribution=docling-2.129.0" in detail
    if failure_mode in {"unreadable", "safe_message", "secret_message"}:
        assert "error_type=" in detail

    staging = registry.storage_root / "capability-environments" / ".staging"
    assert list(staging.iterdir()) == []
    capabilities = CapabilityRegistry(registry.storage_root)
    assert capabilities.site_packages("documents") is None
    assert capabilities.snapshot()[0]["state"] == "NOT_INSTALLED"


def test_installed_inventory_accepts_metadata_above_old_64k_limit(tmp_path) -> None:
    site_packages = tmp_path / "site-packages"
    metadata_path = site_packages / "pandas-3.0.6.dist-info" / "METADATA"
    metadata_path.parent.mkdir(parents=True)
    header = b"Metadata-Version: 2.1\nName: pandas\nVersion: 3.0.6\n"
    payload = header + b"#" * (65537 - len(header))
    metadata_path.write_bytes(payload)

    assert metadata_path.stat().st_size == 65537
    assert installer_module._installed_package_lock(
        site_packages, capability_diagnostics=True
    ) == b"pandas==3.0.6\n"


@pytest.mark.parametrize("member_name", ["../escape.py", "/absolute.py", "C:/outside.py"])
def test_archive_extraction_rejects_paths_outside_plugin_root(
    tmp_path: Path, member_name: str
) -> None:
    archive_path = tmp_path / "malformed.tar"
    with tarfile.open(archive_path, "w") as archive:
        payload = b"bad"
        member = tarfile.TarInfo(member_name)
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))

    with pytest.raises(PluginError):
        installer_module._extract_archive(archive_path, tmp_path / "extracted")

    assert not (tmp_path / "escape.py").exists()
    assert not (tmp_path / "outside.py").exists()
