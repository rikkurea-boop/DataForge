from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import dataforge_workbench.media.ffmpeg as ffmpeg_module
from dataforge_workbench.desktop.capabilities import CapabilityRegistry
from dataforge_workbench.diagnostics.media import media_doctor
from dataforge_workbench.media.ffmpeg import FFmpegConfig, FFmpegRuntime


def _environment(registry: CapabilityRegistry, capability: str, packages: dict[str, str]) -> Path:
    root = registry.runtime_environment(capability)
    site_packages = root / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    site_packages.mkdir(parents=True)
    for name, version in packages.items():
        normalized = name.replace("-", "_")
        dist_info = site_packages / f"{normalized}-{version}.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    (root / "dataforge-capability.lock").write_text(
        "".join(f"{name}=={version}\n" for name, version in sorted(packages.items())),
        encoding="utf-8",
    )
    return site_packages


def test_capability_registry_routes_builtin_and_optional_formats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = CapabilityRegistry(tmp_path)
    monkeypatch.setattr("dataforge_workbench.desktop.capabilities._ffmpeg_runtime", lambda: SimpleNamespace(fingerprint="ffmpeg:test"))

    assert registry.profiles(".txt") == [{"id": "text", "available": True, "reason": None}]
    assert registry.profiles(".srt") == [{"id": "subtitle", "available": True, "reason": None}]
    assert registry.profiles(".pdf")[0]["available"] is False
    assert registry.profiles(".mp4")[0]["available"] is False

    _environment(registry, "documents", {"docling": "2.129.0"})
    assets = tmp_path / "docling-assets"
    assets.mkdir()
    (assets / "model.bin").write_bytes(b"local model assets")
    registry.set_path("docling_artifacts", str(assets))
    assert all(
        registry.profiles(suffix)[0]["available"] is True
        for suffix in (".pdf", ".docx", ".pptx")
    )

    _environment(
        registry,
        "asr",
        {"av": "18.1.0", "faster-whisper": "1.2.1", "ctranslate2": "4.8.2"},
    )
    model = tmp_path / "asr-model"
    model.mkdir()
    (model / "model.bin").write_bytes(b"pre-provisioned model")
    registry.set_path("asr_model", str(model))
    assert all(
        registry.profiles(suffix)[0]["available"] is True
        for suffix in (".wav", ".mp3", ".m4a", ".flac", ".mp4", ".mov", ".mkv", ".webm")
    )
    assert {item["id"]: item["state"] for item in registry.snapshot()}["asr"] == "READY"


def test_capability_registry_rejects_bad_assets_and_wrong_package_pins(tmp_path: Path) -> None:
    registry = CapabilityRegistry(tmp_path)
    _environment(registry, "documents", {"docling": "2.130.0"})
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "model.bin").write_bytes(b"model")
    registry.set_path("docling_artifacts", str(assets))
    assert registry.profiles(".docx")[0]["available"] is False

    model = tmp_path / "symlink-model"
    model.mkdir()
    target = tmp_path / "payload.bin"
    target.write_bytes(b"model")
    (model / "weights.bin").symlink_to(target)
    with pytest.raises(ValueError, match="failed validation"):
        registry.set_path("asr_model", str(model))


def test_capability_registry_rejects_faster_whisper_with_incompatible_pyav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = CapabilityRegistry(tmp_path)
    monkeypatch.setattr("dataforge_workbench.desktop.capabilities._ffmpeg_runtime", lambda: None)
    _environment(
        registry,
        "asr",
        {"av": "19.0.1", "faster-whisper": "1.2.1", "ctranslate2": "4.8.2"},
    )
    model = tmp_path / "asr-model"
    model.mkdir()
    (model / "model.bin").write_bytes(b"pre-provisioned model")
    registry.set_path("asr_model", str(model))

    asr = next(item for item in registry.snapshot() if item["id"] == "asr")
    assert asr["state"] == "RUNTIME_REQUIRED"
    assert registry.profiles(".wav")[0]["available"] is False


def test_capability_registry_accepts_bounded_large_package_metadata(tmp_path: Path) -> None:
    registry = CapabilityRegistry(tmp_path)
    site_packages = _environment(registry, "documents", {"docling": "2.129.0"})
    metadata = next(site_packages.glob("docling-*.dist-info/METADATA"))
    metadata.write_text(
        metadata.read_text(encoding="utf-8") + "Description: " + "x" * 65536,
        encoding="utf-8",
    )

    assert 65536 < metadata.stat().st_size < 1024 * 1024
    assert registry.site_packages("documents") == site_packages


def test_capability_settings_persist_only_selected_local_paths(tmp_path: Path) -> None:
    registry = CapabilityRegistry(tmp_path)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "asset.bin").write_bytes(b"assets")
    registry.set_path("docling_artifacts", str(assets))

    restored = CapabilityRegistry(tmp_path)
    assert restored.paths()["docling_artifacts"] == str(assets)
    assert str(assets) not in str(restored.snapshot())


@pytest.mark.skipif(sys.platform == "win32", reason="macOS Homebrew path discovery test")
@pytest.mark.parametrize(
    ("machine", "preferred"),
    [("arm64", "opt"), ("x86_64", "usr")],
)
def test_homebrew_ffmpeg_is_shared_by_registry_diagnostics_and_execution_when_gui_path_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: str, preferred: str
) -> None:
    opt_bin = tmp_path / "opt-homebrew" / "bin"
    usr_bin = tmp_path / "usr-local" / "bin"
    for bin_dir in (opt_bin, usr_bin):
        bin_dir.mkdir(parents=True)
        for executable, tool in (("ffmpeg", "ffmpeg"), ("ffprobe", "ffprobe")):
            path = bin_dir / executable
            path.write_text(
                f"#!/bin/sh\nprintf '{tool} version 9.0.1 fixture\\n'\n",
                encoding="utf-8",
            )
            path.chmod(0o755)

    monkeypatch.setattr(ffmpeg_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(ffmpeg_module, "_HOMEBREW_BIN_DIRS", (opt_bin, usr_bin))
    monkeypatch.setattr(ffmpeg_module.platform, "machine", lambda: machine)

    config = FFmpegConfig()
    bin_dir = opt_bin if preferred == "opt" else usr_bin
    expected_ffmpeg = str(bin_dir / "ffmpeg")
    expected_ffprobe = str(bin_dir / "ffprobe")
    assert config.ffmpeg_executable == expected_ffmpeg
    assert config.ffprobe_executable == expected_ffprobe

    runtime = FFmpegRuntime.discover(config)
    registry = CapabilityRegistry(tmp_path / "plugins")
    media = next(item for item in registry.snapshot() if item["id"] == "media")
    options = registry.runtime_options("media")
    report = media_doctor()

    assert runtime.ffmpeg_version_label == "9.0.1"
    assert media["state"] == "READY"
    assert media["fingerprint"] == runtime.fingerprint
    assert options["ffmpeg"] == expected_ffmpeg
    assert options["ffprobe"] == expected_ffprobe
    assert "DF201" not in {finding.code for finding in report.findings}
    assert report.data["ffmpeg_fingerprint"] == runtime.fingerprint
