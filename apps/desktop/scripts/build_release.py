from __future__ import annotations

import hashlib
import os
import platform
import plistlib
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

_POSIX_USER_PATH = re.compile(rb"(?<![A-Za-z0-9:])/(?:Users|home)/[A-Za-z0-9._-]+/")
_GENERIC_TEMP_DIRS = frozenset({"/tmp", "/var/tmp"})
_CHUNK_SIZE = 1024 * 1024
_OVERLAP_SIZE = 512


def _absolute(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _encoded_rustflags(
    *, home: Path, temp: Path, cargo_home: Path, repository: Path
) -> str:
    mappings = (
        (home, "/__dataforge_build/home"),
        (temp, "/__dataforge_build/tmp"),
        (cargo_home, "/__dataforge_build/cargo"),
        (repository, "/__dataforge_build/source"),
    )
    return "\x1f".join(
        f"--remap-path-prefix={source}={destination}"
        for source, destination in mappings
    )


def _path_patterns(paths: dict[str, Path]) -> list[tuple[str, bytes]]:
    priority = ("repository", "cargo_home", "build_venv", "temp", "home")
    patterns: list[tuple[str, bytes]] = []
    for name in priority:
        if name not in paths:
            continue
        raw = str(paths[name]).rstrip("/\\")
        if not raw or (name == "temp" and raw in _GENERIC_TEMP_DIRS):
            continue
        patterns.append((name, raw.encode()))
    return patterns


def _scan_file(path: Path, patterns: list[tuple[str, bytes]]) -> set[str]:
    leaks: set[str] = set()
    tail = b""
    overlap_size = max(_OVERLAP_SIZE, *(len(pattern) for _, pattern in patterns))
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            data = tail + chunk
            if _POSIX_USER_PATH.search(data):
                leaks.add("absolute_user_path")
            for name, pattern in patterns:
                if pattern and pattern in data:
                    leaks.add(name)
            tail = data[-overlap_size:]
    return leaks


def _scan_tree(root: Path, paths: dict[str, Path]) -> list[tuple[str, str]]:
    if not root.exists() or root.is_symlink():
        raise SystemExit(f"Release artifact is missing or unsafe: {root.name}")
    patterns = _path_patterns(paths)
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    findings: list[tuple[str, str]] = []
    for path in files:
        if path.is_symlink():
            target = path.readlink().as_posix().encode()
            if _POSIX_USER_PATH.search(target):
                findings.append((str(path.relative_to(root)), "symlink_target"))
            continue
        if not path.is_file():
            continue
        for kind in sorted(_scan_file(path, patterns)):
            findings.append((str(path.relative_to(root)), kind))
    return findings


def _remove_generated(path: Path, bundle_root: Path) -> None:
    resolved_root = bundle_root.resolve()
    if path.is_symlink():
        raise SystemExit(f"Refusing to replace a symlink: {path.name}")
    resolved = path.resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise SystemExit(f"Refusing to remove output outside release bundle: {path}")
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_app_matches(staged: Path, packaged: Path) -> None:
    identity_files = (
        Path("Contents/Info.plist"),
        Path("Contents/MacOS/dataforge-desktop"),
        Path("Contents/Resources/dataforge-sidecar/dist/dataforge-sidecar/dataforge-sidecar"),
    )
    if any(
        not (staged / relative).is_file()
        or not (packaged / relative).is_file()
        or _sha256_file(staged / relative) != _sha256_file(packaged / relative)
        for relative in identity_files
    ):
        raise SystemExit("Mounted DMG DataForge.app does not match the staged app identity files")


def _scan_dmg(
    dmg: Path, paths: dict[str, Path], staged_app: Path
) -> list[tuple[str, str]]:
    with tempfile.TemporaryDirectory(prefix="dataforge-release-scan-") as temp_dir:
        mountpoint = Path(temp_dir) / "mount"
        mountpoint.mkdir()
        attached = subprocess.run(
            [
                "hdiutil",
                "attach",
                "-readonly",
                "-nobrowse",
                "-noautoopen",
                "-mountpoint",
                str(mountpoint),
                str(dmg),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if attached.returncode:
            raise SystemExit("Could not mount the generated DMG for path scanning")
        try:
            packaged_app = mountpoint / "DataForge.app"
            if not packaged_app.is_dir():
                raise SystemExit("Generated DMG is missing DataForge.app")
            _verify_adhoc_signature(packaged_app)
            _assert_app_matches(staged_app, packaged_app)
            return _scan_tree(mountpoint, paths)
        finally:
            detached = subprocess.run(
                ["hdiutil", "detach", str(mountpoint)],
                check=False,
                capture_output=True,
                text=True,
            )
            if detached.returncode:
                raise SystemExit("Could not detach the generated DMG scan mount")


def _verify_adhoc_signature(app: Path) -> None:
    verification = subprocess.run(
        ["codesign", "--verify", "--deep", "--strict", str(app)],
        check=False,
        capture_output=True,
        text=True,
    )
    if verification.returncode:
        raise SystemExit("Generated DataForge.app failed ad-hoc code-signature verification")

    details = subprocess.run(
        ["codesign", "-dv", "--verbose=4", str(app)],
        check=False,
        capture_output=True,
        text=True,
    )
    metadata = set((details.stdout + details.stderr).splitlines())
    if (
        details.returncode
        or "Identifier=com.dataforge.desktop" not in metadata
        or "Signature=adhoc" not in metadata
        or "TeamIdentifier=not set" not in metadata
    ):
        raise SystemExit("Generated DataForge.app does not have the expected ad-hoc signature")


def _clean_bundle_glob(directory: Path, pattern: str, bundle_root: Path) -> None:
    for item in directory.glob(pattern):
        _remove_generated(item, bundle_root)


def _detach_staged_dmgs(dmg_root: Path) -> None:
    resolved_root = dmg_root.resolve()
    info = subprocess.run(
        ["hdiutil", "info", "-plist"],
        check=False,
        capture_output=True,
    )
    if info.returncode or not info.stdout:
        return
    try:
        payload = plistlib.loads(info.stdout)
    except (plistlib.InvalidFileException, TypeError, ValueError):
        return
    for image in payload.get("images") or ():
        image_path = image.get("image-path")
        if not isinstance(image_path, str) or not image_path:
            continue
        try:
            resolved_image = Path(image_path).resolve()
        except OSError:
            continue
        if resolved_root not in resolved_image.parents:
            continue
        for entity in image.get("system-entities") or ():
            dev_entry = entity.get("dev-entry")
            if isinstance(dev_entry, str) and dev_entry:
                subprocess.run(
                    ["hdiutil", "detach", "-force", dev_entry],
                    check=False,
                    capture_output=True,
                )
                break


def _run_tauri_build(
    system: str,
    *,
    desktop: Path,
    environment: dict[str, str],
    bundles: str,
    app: Path,
    dmg_root: Path,
    bundle_root: Path,
    max_dmg_retries: int = 2,
    retry_delay_s: float = 5.0,
) -> int:
    npm = _npm_command(system)
    command = [npm, "run", "tauri", "--", "build", "--ci", "--bundles", bundles]
    completed = subprocess.run(command, cwd=desktop, env=environment, check=False)
    if (
        completed.returncode == 0
        or system != "Darwin"
        or not app.is_dir()
        or list(dmg_root.glob("DataForge*.dmg"))
    ):
        return completed.returncode

    bundle_command = [npm, "run", "tauri", "--", "bundle", "--ci", "--bundles", bundles]
    returncode = completed.returncode
    for attempt in range(1, max_dmg_retries + 1):
        print(
            f"Retrying macOS DMG bundling ({attempt}/{max_dmg_retries}) after transient bundle_dmg.sh failure"
        )
        _detach_staged_dmgs(dmg_root)
        if app.exists() or app.is_symlink():
            _remove_generated(app, bundle_root)
        _clean_bundle_glob(dmg_root, "*.dmg", bundle_root)
        if retry_delay_s > 0:
            time.sleep(retry_delay_s)
        retry = subprocess.run(bundle_command, cwd=desktop, env=environment, check=False)
        if retry.returncode == 0:
            return 0
        returncode = retry.returncode
        if not app.is_dir():
            break
    return returncode


def _scan_paths(targets: list[Path], paths: dict[str, Path], extra_findings: list[tuple[str, str]] = ()) -> None:
    findings: list[tuple[str, str]] = []
    for root in targets:
        findings.extend(_scan_tree(root, paths))
    findings.extend(extra_findings)
    if findings:
        summary = ", ".join(f"{name}:{kind}" for name, kind in findings[:20])
        raise SystemExit("Owner/build path found in release contents: " + summary)
    print("NO OWNER-SPECIFIC ABSOLUTE PATHS FOUND IN THE BOUNDED RELEASE ARTIFACT SCAN")


def _bundles_for_system(system: str) -> str:
    if system == "Darwin":
        return "app,dmg"
    if system == "Windows":
        return "nsis,msi"
    if system == "Linux":
        return "deb,appimage"
    raise SystemExit(f"Unsupported desktop release platform: {system}")


def _resolve_build_python(build_venv: Path, system: str) -> Path:
    if system == "Windows":
        return build_venv / "Scripts" / "python.exe"
    return build_venv / "bin" / "python"


def _npm_command(system: str) -> str:
    if system == "Windows":
        return shutil.which("npm.cmd") or shutil.which("npm") or "npm.cmd"
    return shutil.which("npm") or "npm"


def main() -> int:
    system = platform.system()
    bundles = _bundles_for_system(system)
    desktop = Path(__file__).resolve().parents[1]
    repository = _absolute(desktop.parents[1])
    home = _absolute(Path.home())
    cargo_home = _absolute(os.environ.get("CARGO_HOME", home / ".cargo"))
    temp = _absolute(
        os.environ.get("TMPDIR") or os.environ.get("TEMP") or tempfile.gettempdir()
    )
    build_venv = desktop / ".venv"
    build_python = _resolve_build_python(build_venv, system)
    tauri_root = desktop / "src-tauri"
    bundle_root = tauri_root / "target" / "release" / "bundle"
    app = bundle_root / "macos" / "DataForge.app"
    dmg_root = bundle_root / "dmg"

    if not build_python.is_file():
        raise SystemExit("Run the pinned D7 sidecar bootstrap before release packaging")
    conflicting = (
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_BUILD_RUSTFLAGS",
        "RUSTFLAGS",
    )
    if any(os.environ.get(name) for name in conflicting):
        raise SystemExit("Clear custom Rust flag environment variables before the canonical build")

    bundle_root.mkdir(parents=True, exist_ok=True)
    if system == "Darwin":
        if app.exists() or app.is_symlink():
            _remove_generated(app, bundle_root)
        _clean_bundle_glob(dmg_root, "DataForge*.dmg", bundle_root)
    elif system == "Windows":
        _clean_bundle_glob(bundle_root / "nsis", "*.exe", bundle_root)
        _clean_bundle_glob(bundle_root / "msi", "*.msi", bundle_root)
    elif system == "Linux":
        _clean_bundle_glob(bundle_root / "deb", "*.deb", bundle_root)
        _clean_bundle_glob(bundle_root / "appimage", "*.AppImage", bundle_root)

    environment = os.environ.copy()
    environment["HOME"] = str(home)
    environment["CARGO_HOME"] = str(cargo_home)
    environment["TMPDIR"] = str(temp)
    if os.environ.get("DATAFORGE_DESKTOP_ALLOW_ONLINE") != "1":
        environment["CARGO_NET_OFFLINE"] = "true"
        environment["npm_config_offline"] = "true"
    if system == "Linux":
        environment.setdefault("APPIMAGE_EXTRACT_AND_RUN", "1")
    environment["DATAFORGE_DESKTOP_BUILD_PYTHON"] = str(build_python)
    environment["CARGO_ENCODED_RUSTFLAGS"] = _encoded_rustflags(
        home=home, temp=temp, cargo_home=cargo_home, repository=repository
    )
    returncode = _run_tauri_build(
        system,
        desktop=desktop,
        environment=environment,
        bundles=bundles,
        app=app,
        dmg_root=dmg_root,
        bundle_root=bundle_root,
    )
    if returncode:
        return returncode

    paths = {
        "home": home,
        "repository": repository,
        "cargo_home": cargo_home,
        "build_venv": _absolute(build_venv),
        "temp": temp,
    }

    if system == "Darwin":
        dmgs = sorted(dmg_root.glob("DataForge*.dmg"))
        if not app.is_dir() or len(dmgs) != 1:
            raise SystemExit("Canonical build did not produce exactly one app and one DataForge DMG")
        _verify_adhoc_signature(app)
        print("Generated DataForge.app: strict ad-hoc signature PASS")
        dmg_findings = [
            (f"DMG/{name}", kind) for name, kind in _scan_dmg(dmgs[0], paths, app)
        ]
        _scan_paths([app], paths, dmg_findings)
        print(f"App: {app}")
        print(f"DMG: {dmgs[0]}")
        return 0

    sidecar_dir = tauri_root / "sidecar" / "dist" / "dataforge-sidecar"
    if system == "Windows":
        exes = sorted((bundle_root / "nsis").glob("*.exe"))
        msis = sorted((bundle_root / "msi").glob("*.msi"))
        if not exes or not msis:
            raise SystemExit("Windows build did not produce NSIS .exe and MSI .msi installers")
        desktop_bin = tauri_root / "target" / "release" / "dataforge-desktop.exe"
        _scan_paths([desktop_bin, sidecar_dir], paths)
        for artifact in (*exes, *msis):
            print(f"Windows installer: {artifact}")
        return 0

    debs = sorted((bundle_root / "deb").glob("*.deb"))
    appimages = sorted((bundle_root / "appimage").glob("*.AppImage"))
    if not debs or not appimages:
        raise SystemExit("Linux build did not produce DEB and AppImage installers")
    desktop_bin = tauri_root / "target" / "release" / "dataforge-desktop"
    _scan_paths([desktop_bin, sidecar_dir], paths)
    for artifact in (*debs, *appimages):
        print(f"Linux package: {artifact}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
