from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from dataforge_workbench.plugins.registry import PluginRegistry, _tree_sha256

PLUGIN_ROOT = Path(__file__).parents[2] / "src" / "dataforge_workbench" / "plugins" / "builtin"


def _register_fixture(registry: PluginRegistry, tmp_path: Path, plugin_id: str) -> str:
    source = Path(__file__).parent / "fixtures" / plugin_id.removesuffix("-plugin")
    if not source.is_dir():
        source = Path(__file__).parent / "fixtures" / "sample"
    installed = registry.storage_root / "installed" / plugin_id
    installed.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, installed, dirs_exist_ok=True)
    manifest_path = installed / "dataforge-plugin.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8")
        .replace('source = "local"', 'source = "community"')
        .replace('revision = "test-fixture"', f'revision = "{hashlib.sha1(plugin_id.encode()).hexdigest()}"'),
        encoding="utf-8",
    )
    registry.manifest_roots = [registry.storage_root / "installed"]
    registry.discover()
    repository_url = f"https://example.invalid/{plugin_id}.git"
    revision = registry.info(plugin_id).manifest.revision
    environment = registry.storage_root / "environments" / plugin_id / revision
    environment.mkdir(parents=True, exist_ok=True)
    lock_path = environment / "dataforge-plugin.lock"
    lock_path.write_text("# isolated dependency lock\n", encoding="utf-8")
    registry.register_installed_plugin(
        plugin_id,
        repository_url=repository_url,
        revision=revision,
        runtime_dir=str(installed),
        environment_dir=str(environment),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        tree_sha256=_tree_sha256(installed) or "",
        dependency_lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        installed_at="2026-10-09T00:00:00Z",
    )
    return repository_url


def test_enabled_state_persists_across_registry_relaunch(tmp_path: Path) -> None:
    registry = PluginRegistry(storage_root=tmp_path, manifest_roots=[PLUGIN_ROOT])
    assert registry.resolve("source.url.web").plugin_id == "dataforge-plugin-web-content"

    registry.set_enabled("dataforge-plugin-web-content", False)
    relaunched = PluginRegistry(storage_root=tmp_path, manifest_roots=[PLUGIN_ROOT])

    assert relaunched.state("dataforge-plugin-web-content") == "DISABLED"
    assert relaunched.resolve_optional("source.url.web") is None
    assert relaunched.resolve("source.url.direct-file").plugin_id == "dataforge-plugin-direct-url"


def test_unknown_capability_is_not_routed(tmp_path: Path) -> None:
    registry = PluginRegistry(storage_root=tmp_path, manifest_roots=[PLUGIN_ROOT])

    assert registry.resolve_optional("source.url.media") is None


def test_external_plugin_is_blocked_until_exact_revision_is_trusted(tmp_path: Path) -> None:
    registry = PluginRegistry(
        storage_root=tmp_path / "registry",
        manifest_roots=[Path(__file__).parent / "fixtures"],
    )
    info = registry.info("sample-test-plugin")

    assert registry.developer_mode is False
    assert info.enabled is False
    assert info.state == "BLOCKED_BY_TRUST"
    assert info.trust_class == "LOCAL_DEVELOPMENT"

    registry.set_developer_mode(True)
    assert registry.info("sample-test-plugin").enabled is False
    assert registry.info("sample-test-plugin").state == "BLOCKED_BY_TRUST"

    repository_url = _register_fixture(registry, tmp_path, "sample-test-plugin")
    registry.trust_revision(
        "sample-test-plugin", repository_url,
        registry.info("sample-test-plugin").manifest.revision,
    )
    assert registry.info("sample-test-plugin").enabled is False
    assert registry.info("sample-test-plugin").state == "DISABLED"


def test_revision_change_invalidates_trust_and_requires_reapproval(tmp_path: Path) -> None:
    fixture_root = Path(__file__).parent / "fixtures"
    registry = PluginRegistry(
        storage_root=tmp_path / "registry",
        manifest_roots=[fixture_root],
    )
    registry.set_developer_mode(True)
    repository_url = _register_fixture(registry, tmp_path, "sample-test-plugin")
    first = registry.info("sample-test-plugin").manifest.revision
    registry.trust_revision("sample-test-plugin", repository_url, first)

    fixture = registry.storage_root / "installed" / "sample-test-plugin" / "dataforge-plugin.toml"
    runtime = fixture.parent
    (runtime / "sample_plugin.py").write_text(
        "def handle(operation, payload):\n    return {'state': 'new'}\n",
        encoding="utf-8",
    )
    next_revision = hashlib.sha1(b"new repository commit").hexdigest()
    environment = registry.storage_root / "environments" / "sample-test-plugin" / next_revision
    environment.mkdir(parents=True)
    lock_path = environment / "dataforge-plugin.lock"
    lock_path.write_text("# isolated dependency lock\n", encoding="utf-8")
    registry.register_installed_plugin(
        "sample-test-plugin",
        repository_url=repository_url,
        revision=next_revision,
        runtime_dir=str(runtime),
        environment_dir=str(environment),
        manifest_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        tree_sha256=_tree_sha256(runtime) or "",
        dependency_lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        installed_at="2026-10-09T00:01:00Z",
    )
    changed = registry.info("sample-test-plugin")

    assert changed.revision != first
    assert changed.enabled is False
    assert changed.state == "BLOCKED_BY_TRUST"


def test_turning_off_developer_mode_blocks_previously_trusted_plugin(tmp_path: Path) -> None:
    registry = PluginRegistry(
        storage_root=tmp_path / "registry",
        manifest_roots=[Path(__file__).parent / "fixtures"],
    )
    registry.set_developer_mode(True)
    repository_url = _register_fixture(registry, tmp_path, "sample-test-plugin")
    revision = registry.info("sample-test-plugin").manifest.revision
    registry.trust_revision("sample-test-plugin", repository_url, revision)
    registry.set_health("sample-test-plugin", "READY")
    registry.set_enabled("sample-test-plugin", True)
    assert registry.info("sample-test-plugin").state == "READY"

    registry.set_developer_mode(False)

    assert registry.info("sample-test-plugin").enabled is True
    assert registry.info("sample-test-plugin").state == "BLOCKED_BY_TRUST"


def test_manifest_claiming_builtin_source_is_not_verified(tmp_path: Path) -> None:
    fixture_root = tmp_path / "fixtures"
    shutil.copytree(Path(__file__).parent / "fixtures", fixture_root)
    manifest = fixture_root / "sample" / "dataforge-plugin.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace('source = "local"', 'source = "builtin"'),
        encoding="utf-8",
    )
    registry = PluginRegistry(
        storage_root=tmp_path / "registry",
        manifest_roots=[fixture_root],
    )

    assert registry.info("sample-test-plugin").trust_class != "DATAFORGE_VERIFIED"
    assert registry.info("sample-test-plugin").state == "BLOCKED_BY_TRUST"


def test_remove_plugin_deletes_only_managed_runtime_and_environment(tmp_path: Path) -> None:
    registry = PluginRegistry(
        storage_root=tmp_path / "registry",
        manifest_roots=[Path(__file__).parent / "fixtures"],
    )
    _register_fixture(registry, tmp_path, "sample-test-plugin")
    plugin_id = "sample-test-plugin"
    info = registry.info(plugin_id)
    runtime = Path(info.runtime_dir or "")
    environment = Path(info.environment_dir or "")
    historical = tmp_path / "workspace" / "artifacts" / "objects" / "historical.bin"
    historical.parent.mkdir(parents=True)
    historical.write_bytes(b"immutable owner data")

    registry.remove_plugin(plugin_id)

    assert not runtime.exists()
    assert not environment.exists()
    assert historical.read_bytes() == b"immutable owner data"
    assert registry.list() == ()


def test_builtin_plugin_cannot_be_removed(tmp_path: Path) -> None:
    registry = PluginRegistry(storage_root=tmp_path, manifest_roots=[PLUGIN_ROOT])
    from dataforge_workbench.plugins.models import PluginError

    with pytest.raises(PluginError) as error:
        registry.remove_plugin("dataforge-plugin-direct-url")

    assert error.value.code == "DF902"
