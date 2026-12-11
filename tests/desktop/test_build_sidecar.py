from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BUILD_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "apps"
    / "desktop"
    / "scripts"
    / "build_sidecar.py"
)
SPEC = importlib.util.spec_from_file_location("build_sidecar", BUILD_SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BUILD_SIDECAR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD_SIDECAR)

RELEASE_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "apps"
    / "desktop"
    / "scripts"
    / "build_release.py"
)
RELEASE_SPEC = importlib.util.spec_from_file_location("build_release", RELEASE_SCRIPT)
assert RELEASE_SPEC is not None and RELEASE_SPEC.loader is not None
BUILD_RELEASE = importlib.util.module_from_spec(RELEASE_SPEC)
RELEASE_SPEC.loader.exec_module(BUILD_RELEASE)


def test_sidecar_build_environment_accepts_exact_pins() -> None:
    pins = {
        "altgraph": "0.17.5",
        "macholib": "1.16.4",
        "packaging": "26.3",
        "pip": "25.0.1",
        "pyinstaller": "6.22.3",
        "pyinstaller-hooks-contrib": "2026.8",
        "setuptools": "84.0.0",
    }

    assert BUILD_SIDECAR._validate_environment_report(
        {"python": [3, 12, 14], "packages": pins}, pins
    ) == []


def test_sidecar_build_environment_rejects_optional_runtime_contamination() -> None:
    pins = {"pyinstaller": "6.22.3"}

    issues = BUILD_SIDECAR._validate_environment_report(
        {
            "python": [3, 12, 14],
            "packages": {"pyinstaller": "6.22.3", "torch": "2.14.0"},
        },
        pins,
    )

    assert issues == ["Unexpected build packages: torch"]


def test_pyinstaller_analysis_rejects_optional_runtime_roots(tmp_path) -> None:
    analysis = tmp_path / "Analysis-00.toc"
    analysis.write_text(
        repr(
            [
                ("dataforge_workbench.desktop", "build/dataforge.py", "PYSOURCE"),
                ("torch.nn", "site-packages/torch/nn.pyc", "PYMODULE"),
                ("json", "python/json.pyc", "PYMODULE"),
            ]
        ),
        encoding="utf-8",
    )

    included = BUILD_SIDECAR._analysis_modules(analysis)

    assert included == {"dataforge_workbench", "torch", "json"}
    assert included & BUILD_SIDECAR.FORBIDDEN_MODULE_ROOTS == {"torch"}


def test_pyinstaller_analysis_requires_capability_runtime_stdlib_roots() -> None:
    missing = sorted(BUILD_SIDECAR.REQUIRED_MODULE_ROOTS)
    message = "Required sidecar runtime modules are missing: " + ", ".join(missing)
    with pytest.raises(SystemExit, match=message):
        BUILD_SIDECAR._validate_analysis_modules({"dataforge_workbench"})

    BUILD_SIDECAR._validate_analysis_modules(
        {"dataforge_workbench", *BUILD_SIDECAR.REQUIRED_MODULE_ROOTS}
    )


def test_pyinstaller_collects_stdlib_imports_used_by_optional_capabilities() -> None:
    args = BUILD_SIDECAR.CAPABILITY_RUNTIME_IMPORT_ARGS
    pairs = list(zip(args[::2], args[1::2], strict=True))

    assert pairs == [
        ("--collect-submodules", "zoneinfo"),
        ("--collect-submodules", "asyncio"),
        ("--collect-submodules", "xml"),
        ("--collect-submodules", "unittest"),
        ("--collect-submodules", "http"),
        ("--collect-submodules", "html"),
        ("--hidden-import", "fileinput"),
        ("--hidden-import", "timeit"),
        ("--hidden-import", "pickletools"),
        ("--hidden-import", "configparser"),
        ("--hidden-import", "ctypes.util"),
        ("--hidden-import", "ctypes.wintypes"),
        ("--hidden-import", "filecmp"),
        ("--hidden-import", "colorsys"),
        ("--hidden-import", "cProfile"),
        ("--hidden-import", "modulefinder"),
    ]


def test_generated_cleanup_refuses_paths_outside_target(tmp_path) -> None:
    target = tmp_path / "target"
    outside = tmp_path / "outside"
    target.mkdir()
    outside.mkdir()

    try:
        BUILD_SIDECAR._safe_remove_generated(outside, target)
    except SystemExit as exc:
        assert "outside the generated build tree" in str(exc)
    else:
        raise AssertionError("cleanup must fail closed for paths outside target")

    assert outside.is_dir()


def test_tauri_minimum_macos_version_matches_built_mach_o_floor() -> None:
    config_path = Path(__file__).resolve().parents[2] / "apps/desktop/src-tauri/tauri.conf.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["bundle"]["macOS"]["minimumSystemVersion"] == "11.0"


def test_release_uses_valid_tauri_adhoc_signing_instead_of_skipping_signing() -> None:
    config_path = Path(__file__).resolve().parents[2] / "apps/desktop/src-tauri/tauri.conf.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    release_source = RELEASE_SCRIPT.read_text(encoding="utf-8")

    assert config["bundle"]["macOS"]["signingIdentity"] == "-"
    assert '"--no-sign"' not in release_source


def test_release_verifies_tauri_adhoc_signature_without_resigning(monkeypatch, tmp_path) -> None:
    app = tmp_path / "DataForge.app"
    results = iter(
        [
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(
                returncode=0,
                stdout="",
                stderr="Identifier=com.dataforge.desktop\nSignature=adhoc\nTeamIdentifier=not set\n",
            ),
        ]
    )
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return next(results)

    monkeypatch.setattr(BUILD_RELEASE.subprocess, "run", run)

    BUILD_RELEASE._verify_adhoc_signature(app)

    assert calls == [
        ["codesign", "--verify", "--deep", "--strict", str(app)],
        ["codesign", "-dv", "--verbose=4", str(app)],
    ]


@pytest.mark.parametrize(
    "results",
    [
        [SimpleNamespace(returncode=1, stdout="", stderr="invalid signature")],
        [
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(returncode=1, stdout="", stderr="display failed"),
        ],
        [
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(
                returncode=0,
                stdout="",
                stderr="Identifier=com.dataforge.desktop\nSignature=CMS\n",
            ),
        ],
        [
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(
                returncode=0,
                stdout="",
                stderr="Identifier=com.other.app\nSignature=adhoc\n",
            ),
        ],
    ],
    ids=["strict-verification-fails", "signature-metadata-fails", "not-adhoc", "wrong-identifier"],
)
def test_release_rejects_invalid_or_unexpected_signature(results, monkeypatch, tmp_path) -> None:
    result_iter = iter(results)
    monkeypatch.setattr(
        BUILD_RELEASE.subprocess,
        "run",
        lambda command, **kwargs: next(result_iter),
    )

    with pytest.raises(SystemExit, match="Generated DataForge.app"):
        BUILD_RELEASE._verify_adhoc_signature(tmp_path / "DataForge.app")


@pytest.mark.parametrize(
    "relative",
    [
        "Contents/Info.plist",
        "Contents/MacOS/dataforge-desktop",
        "Contents/Resources/dataforge-sidecar/dist/dataforge-sidecar/dataforge-sidecar",
    ],
    ids=["bundle-metadata", "native-executable", "sidecar-executable"],
)
def test_release_rejects_dmg_app_identity_file_mismatch(tmp_path, relative) -> None:
    staged = tmp_path / "staged" / "DataForge.app"
    packaged = tmp_path / "mounted" / "DataForge.app"
    identity_files = (
        "Contents/Info.plist",
        "Contents/MacOS/dataforge-desktop",
        "Contents/Resources/dataforge-sidecar/dist/dataforge-sidecar/dataforge-sidecar",
    )
    for app in (staged, packaged):
        for identity_file in identity_files:
            path = app / identity_file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"same identity bytes")

    BUILD_RELEASE._assert_app_matches(staged, packaged)
    (packaged / relative).write_bytes(b"different identity bytes")

    with pytest.raises(SystemExit, match="does not match the staged app identity files"):
        BUILD_RELEASE._assert_app_matches(staged, packaged)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX path formatting fixture")
def test_release_rustflags_remap_home_then_more_specific_build_roots() -> None:
    encoded = BUILD_RELEASE._encoded_rustflags(
        home=Path("/home/alice"),
        temp=Path("/tmp/job-1"),
        cargo_home=Path("/home/alice/.cargo"),
        repository=Path("/home/alice/project with spaces"),
    )

    flags = encoded.split("\x1f")
    assert flags == [
        "--remap-path-prefix=/home/alice=/__dataforge_build/home",
        "--remap-path-prefix=/tmp/job-1=/__dataforge_build/tmp",
        "--remap-path-prefix=/home/alice/.cargo=/__dataforge_build/cargo",
        "--remap-path-prefix=/home/alice/project with spaces=/__dataforge_build/source",
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX path formatting fixture")
def test_release_path_scan_finds_owner_paths_but_ignores_windows_examples(tmp_path) -> None:
    artifact = tmp_path / "binary"
    artifact.write_bytes(
        b"\x00C:/Users/Barney\x00"
        b"/Users/alice/project/src/main.rs\x00"
        b"/home/alice/.cargo/registry/src/example.rs\x00"
    )
    patterns = BUILD_RELEASE._path_patterns(
        {
            "home": Path("/Users/alice"),
            "repository": Path("/Users/alice/project"),
            "cargo_home": Path("/home/alice/.cargo"),
        }
    )

    assert BUILD_RELEASE._scan_file(artifact, patterns) == {
        "absolute_user_path",
        "repository",
        "cargo_home",
        "home",
    }


def test_sidecar_build_supports_macos_windows_and_linux_targets() -> None:
    desktop_root = Path(__file__).resolve().parents[2] / "apps" / "desktop"
    assert BUILD_SIDECAR._sidecar_binary_name("Darwin") == "dataforge-sidecar"
    assert BUILD_SIDECAR._sidecar_binary_name("Linux") == "dataforge-sidecar"
    assert BUILD_SIDECAR._sidecar_binary_name("Windows") == "dataforge-sidecar.exe"

    assert BUILD_SIDECAR._venv_python(desktop_root, "Linux") == desktop_root / ".venv" / "bin" / "python"
    assert (
        BUILD_SIDECAR._venv_python(desktop_root, "Windows")
        == desktop_root / ".venv" / "Scripts" / "python.exe"
    )

    for system, filename in (
        ("Darwin", "sidecar-build-requirements.txt"),
        ("Linux", "sidecar-build-requirements.linux.txt"),
        ("Windows", "sidecar-build-requirements.windows.txt"),
    ):
        req_path = BUILD_SIDECAR._requirements_path(desktop_root, system)
        assert req_path == desktop_root / filename
        pins = BUILD_SIDECAR._read_pins(req_path)
        assert pins["pyinstaller"] == "6.22.3"

    BUILD_SIDECAR._validate_supported_platform("Darwin", "arm64")
    BUILD_SIDECAR._validate_supported_platform("Windows", "AMD64")
    BUILD_SIDECAR._validate_supported_platform("Linux", "x86_64")
    BUILD_SIDECAR._validate_supported_platform("Linux", "aarch64")
    with pytest.raises(SystemExit, match="Unsupported packaged sidecar host target"):
        BUILD_SIDECAR._validate_supported_platform("FreeBSD", "amd64")


def test_release_script_selects_expected_bundles_and_build_python(tmp_path) -> None:
    assert BUILD_RELEASE._bundles_for_system("Darwin") == "app,dmg"
    assert BUILD_RELEASE._bundles_for_system("Windows") == "nsis,msi"
    assert BUILD_RELEASE._bundles_for_system("Linux") == "deb,appimage"
    with pytest.raises(SystemExit, match="Unsupported desktop release platform"):
        BUILD_RELEASE._bundles_for_system("Plan9")

    assert BUILD_RELEASE._resolve_build_python(tmp_path, "Windows") == tmp_path / "Scripts" / "python.exe"
    assert BUILD_RELEASE._resolve_build_python(tmp_path, "Linux") == tmp_path / "bin" / "python"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX path formatting fixture")
def test_release_path_patterns_ignores_generic_posix_temp_dirs_but_keeps_specific() -> None:
    generic = BUILD_RELEASE._path_patterns(
        {"temp": Path("/tmp"), "home": Path("/home/runner")}
    )
    assert generic == [("home", b"/home/runner")]

    var_tmp = BUILD_RELEASE._path_patterns({"temp": Path("/var/tmp")})
    assert var_tmp == []

    specific = BUILD_RELEASE._path_patterns({"temp": Path("/tmp/job-1")})
    assert specific == [("temp", b"/tmp/job-1")]


def test_sidecar_build_includes_studio_migrations() -> None:
    studio_migration = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "dataforge_workbench"
        / "studio"
        / "migrations"
        / "0001_multimodal_bundles.sql"
    )
    assert studio_migration.is_file()
    assert "dataforge_workbench/studio/migrations" in BUILD_SCRIPT.read_text(encoding="utf-8")


def test_run_tauri_build_retries_macos_dmg_after_staged_app(monkeypatch, tmp_path) -> None:
    import plistlib

    desktop = tmp_path / "desktop"
    desktop.mkdir()
    bundle_root = tmp_path / "bundle"
    app = bundle_root / "macos" / "DataForge.app"
    dmg_root = bundle_root / "dmg"
    app.mkdir(parents=True)
    dmg_root.mkdir(parents=True)
    (app / "Contents").mkdir()
    stale_rw = dmg_root / "rw.999.DataForge_0.7.1_aarch64.dmg"
    stale_rw.write_bytes(b"stale")

    commands = []

    def fake_run(command, cwd=None, env=None, check=False, capture_output=False):
        commands.append(command)
        if command[:2] == ["hdiutil", "info"]:
            payload = plistlib.dumps({
                "images": [
                    {
                        "image-path": str(stale_rw),
                        "system-entities": [{"dev-entry": "/dev/disk9"}],
                    },
                    {
                        "image-path": str(tmp_path / "unrelated.dmg"),
                        "system-entities": [{"dev-entry": "/dev/disk8"}],
                    },
                ]
            })
            return SimpleNamespace(returncode=0, stdout=payload)
        if command[:2] == ["hdiutil", "detach"]:
            return SimpleNamespace(returncode=0, stdout=b"")
        if command[2:4] == ["tauri", "--"] and command[4] == "build":
            return SimpleNamespace(returncode=1)
        if command[2:4] == ["tauri", "--"] and command[4] == "bundle":
            assert not app.exists()
            assert not stale_rw.exists()
            app.mkdir(parents=True)
            (dmg_root / "DataForge_0.7.1_aarch64.dmg").write_bytes(b"dmg")
            return SimpleNamespace(returncode=0)
        raise AssertionError(f"Unexpected command: {command}")

    monkeypatch.setattr(BUILD_RELEASE, "_npm_command", lambda system: "npm")
    monkeypatch.setattr(BUILD_RELEASE.subprocess, "run", fake_run)

    rc = BUILD_RELEASE._run_tauri_build(
        "Darwin",
        desktop=desktop,
        environment={},
        bundles="app,dmg",
        app=app,
        dmg_root=dmg_root,
        bundle_root=bundle_root,
        retry_delay_s=0.0,
    )

    assert rc == 0
    assert commands == [
        ["npm", "run", "tauri", "--", "build", "--ci", "--bundles", "app,dmg"],
        ["hdiutil", "info", "-plist"],
        ["hdiutil", "detach", "-force", "/dev/disk9"],
        ["npm", "run", "tauri", "--", "bundle", "--ci", "--bundles", "app,dmg"],
    ]


@pytest.mark.parametrize("system,create_app", [("Darwin", False), ("Windows", True), ("Linux", True)])
def test_run_tauri_build_does_not_retry_compile_or_non_macos_failures(
    monkeypatch, tmp_path, system, create_app,
) -> None:
    bundle_root = tmp_path / "bundle"
    app = bundle_root / "macos" / "DataForge.app"
    dmg_root = bundle_root / "dmg"
    dmg_root.mkdir(parents=True)
    if create_app:
        app.mkdir(parents=True)

    commands = []

    def fake_run(command, cwd=None, env=None, check=False, capture_output=False):
        commands.append(command)
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(BUILD_RELEASE, "_npm_command", lambda sys_name: "npm")
    monkeypatch.setattr(BUILD_RELEASE.subprocess, "run", fake_run)

    rc = BUILD_RELEASE._run_tauri_build(
        system,
        desktop=tmp_path,
        environment={},
        bundles="app,dmg",
        app=app,
        dmg_root=dmg_root,
        bundle_root=bundle_root,
        retry_delay_s=0.0,
    )

    assert rc == 2
    assert len(commands) == 1

