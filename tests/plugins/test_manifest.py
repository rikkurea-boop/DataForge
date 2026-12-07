from __future__ import annotations

from pathlib import Path

import pytest

from dataforge_workbench.plugins.manifest import load_manifest
from dataforge_workbench.plugins.models import PluginError

PLUGIN_ROOT = Path(__file__).parents[2] / "src" / "dataforge_workbench" / "plugins" / "builtin"


def test_bundled_manifests_are_strict_and_compatible() -> None:
    direct = load_manifest(PLUGIN_ROOT / "direct_url" / "dataforge-plugin.toml")
    web = load_manifest(PLUGIN_ROOT / "web_content" / "dataforge-plugin.toml")

    assert direct.plugin_id == "dataforge-plugin-direct-url"
    assert direct.plugin_api == 1
    assert "network" in direct.permissions
    assert web.entrypoint == "builtin.web_content"
    assert "source.url.web" in web.capabilities


def test_python_runtime_manifest_is_explicit_and_exact(tmp_path: Path) -> None:
    manifest = PLUGIN_ROOT / "web_content" / "dataforge-plugin.toml"
    contents = manifest.read_text(encoding="utf-8").replace(
        'entrypoint = "builtin.web_content"',
        'entrypoint = "sample_plugin:handle"',
    ).replace('source = "builtin"', 'source = "local"')
    contents += '\n[plugin.runtime]\ntype = "python"\n'
    candidate = tmp_path / "dataforge-plugin.toml"
    candidate.write_text(contents, encoding="utf-8")

    parsed = load_manifest(candidate)

    assert parsed.runtime_type == "python"
    assert parsed.entrypoint == "sample_plugin:handle"


@pytest.mark.parametrize(
    ("entrypoint", "runtime_block"),
    [
        ("builtin.web_content", '[plugin.runtime]\ntype = "native"'),
        ("../escape:run", '[plugin.runtime]\ntype = "python"'),
        ("sample_plugin:handle", ""),
    ],
    ids=["native-runtime-not-yet-supported", "python-path-traversal", "missing-runtime-declaration"],
)
def test_runtime_manifest_fails_closed_for_unsupported_or_ambiguous_values(
    tmp_path: Path, entrypoint: str, runtime_block: str
) -> None:
    manifest = PLUGIN_ROOT / "web_content" / "dataforge-plugin.toml"
    contents = manifest.read_text(encoding="utf-8").replace(
        'entrypoint = "builtin.web_content"', f'entrypoint = "{entrypoint}"'
    ).replace('source = "builtin"', 'source = "community"')
    if runtime_block:
        contents += f"\n{runtime_block}\n"
    candidate = tmp_path / "dataforge-plugin.toml"
    candidate.write_text(contents, encoding="utf-8")

    with pytest.raises(PluginError):
        load_manifest(candidate)


@pytest.mark.parametrize(
    "contents",
    [
        "[plugin]\nid='bad id'\n",
        "[plugin]\nid='duplicate'\nid='again'\n",
        "[plugin]\nid='extra'\nunknown='field'\n",
        "[plugin]\nid='shell'\npermissions=['arbitrary_shell']\n",
        "[plugin]\nid='wrong-api'\nplugin_api=2\n",
    ],
    ids=["invalid-id", "duplicate-key", "unknown-key", "forbidden-permission", "api-v2"],
)
def test_malformed_or_unsafe_manifest_fails_closed(tmp_path: Path, contents: str) -> None:
    manifest = tmp_path / "dataforge-plugin.toml"
    manifest.write_text(contents, encoding="utf-8")

    with pytest.raises(PluginError):
        load_manifest(manifest)
