from __future__ import annotations

import ast
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

PINNED_PYTHON = (3, 12, 14)
MAX_SIDECAR_BYTES = 250 * 1024 * 1024
FORBIDDEN_MODULE_ROOTS = frozenset(
    {
        "argilla",
        "av",
        "ctranslate2",
        "cv2",
        "docling",
        "faster_whisper",
        "numpy",
        "onnxruntime",
        "pandas",
        "scipy",
        "sentencepiece",
        "spacy",
        "thinc",
        "torch",
        "torchvision",
        "transformers",
        "unstructured",
    }
)
_TOC_ENTRY_TYPES = frozenset({"PYMODULE", "EXTENSION", "BINARY", "DATA", "PYSOURCE"})
# Capability packages are outside PyInstaller analysis and load these stdlib modules dynamically.
CAPABILITY_RUNTIME_IMPORT_ARGS = (
    "--collect-submodules",
    "zoneinfo",
    "--collect-submodules",
    "asyncio",
    "--collect-submodules",
    "xml",
    "--collect-submodules",
    "unittest",
    "--collect-submodules",
    "http",
    "--collect-submodules",
    "html",
    "--hidden-import",
    "fileinput",
    "--hidden-import",
    "timeit",
    "--hidden-import",
    "pickletools",
    "--hidden-import",
    "configparser",
    "--hidden-import",
    "ctypes.util",
    "--hidden-import",
    "ctypes.wintypes",
    "--hidden-import",
    "filecmp",
    "--hidden-import",
    "colorsys",
    "--hidden-import",
    "cProfile",
    "--hidden-import",
    "modulefinder",
)
REQUIRED_MODULE_ROOTS = frozenset(
    {
        "zoneinfo",
        "asyncio",
        "xml",
        "unittest",
        "http",
        "html",
        "fileinput",
        "timeit",
        "pickletools",
        "configparser",
        "ctypes",
        "filecmp",
        "colorsys",
        "cprofile",
        "modulefinder",
    }
)


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _read_pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, version = line.partition("==")
        if not separator or not name or not version or any(char in version for char in "<>!=~"):
            raise SystemExit("Sidecar build requirements must use exact name==version pins")
        key = _normalize_name(name)
        if key in pins:
            raise SystemExit("Sidecar build requirements contain a duplicate package")
        pins[key] = version
    if not pins:
        raise SystemExit("Sidecar build requirements are empty")
    return pins


def _environment_probe(python: str) -> dict[str, object]:
    probe = (
        "import importlib.metadata as m,json,sys; "
        "print(json.dumps({'python': list(sys.version_info[:3]), "
        "'packages': {d.metadata['Name']: d.version for d in m.distributions() "
        "if d.metadata.get('Name')}}))"
    )
    result = subprocess.run(
        [python, "-c", probe], check=False, capture_output=True, text=True
    )
    if result.returncode:
        raise SystemExit("Pinned sidecar build Python is not runnable")
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise SystemExit("Pinned sidecar build Python returned invalid metadata") from None
    if not isinstance(report, dict):
        raise SystemExit("Pinned sidecar build Python returned invalid metadata")
    return report


def _validate_environment_report(
    report: dict[str, object], pins: dict[str, str]
) -> list[str]:
    issues: list[str] = []
    if report.get("python") != list(PINNED_PYTHON):
        issues.append("Python must be exactly 3.12.14")
    raw_packages = report.get("packages")
    if not isinstance(raw_packages, dict):
        return [*issues, "Build environment package inventory is invalid"]
    packages = {
        _normalize_name(str(name)): str(version)
        for name, version in raw_packages.items()
    }
    if packages != pins:
        missing = sorted(set(pins) - set(packages))
        unexpected = sorted(set(packages) - set(pins))
        wrong = sorted(
            name for name in set(packages) & set(pins) if packages[name] != pins[name]
        )
        if missing:
            issues.append("Missing pinned build packages: " + ", ".join(missing))
        if unexpected:
            issues.append("Unexpected build packages: " + ", ".join(unexpected))
        if wrong:
            issues.append("Build package versions differ from pins: " + ", ".join(wrong))
    return issues


def _analysis_modules(toc_path: Path) -> set[str]:
    try:
        toc = ast.literal_eval(toc_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        raise SystemExit("PyInstaller analysis metadata could not be verified") from None

    modules: set[str] = set()

    def visit(value: object) -> None:
        if isinstance(value, (tuple, list)):
            if (
                len(value) == 3
                and isinstance(value[0], str)
                and value[2] in _TOC_ENTRY_TYPES
            ):
                modules.add(value[0].split(".", maxsplit=1)[0].lower())
            for item in value:
                visit(item)

    visit(toc)
    return modules


def _validate_analysis_modules(modules: set[str]) -> None:
    missing = sorted(REQUIRED_MODULE_ROOTS - modules)
    if missing:
        raise SystemExit(
            "Required sidecar runtime modules are missing: " + ", ".join(missing)
        )
    forbidden = sorted(modules & FORBIDDEN_MODULE_ROOTS)
    if forbidden:
        raise SystemExit(
            "Optional/heavy runtime modules entered the sidecar: "
            + ", ".join(forbidden)
        )


def _safe_remove_generated(path: Path, target_root: Path) -> None:
    resolved_root = target_root.resolve()
    if path.is_symlink():
        raise SystemExit("Refusing to replace a symlink in the generated build tree")
    resolved = path.resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise SystemExit("Refusing to remove a path outside the generated build tree")
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _sidecar_binary_name(system: str | None = None) -> str:
    resolved = system or platform.system()
    return "dataforge-sidecar.exe" if resolved == "Windows" else "dataforge-sidecar"


def _requirements_path(desktop_root: Path, system: str | None = None) -> Path:
    resolved = system or platform.system()
    if resolved == "Windows":
        return desktop_root / "sidecar-build-requirements.windows.txt"
    if resolved == "Linux":
        return desktop_root / "sidecar-build-requirements.linux.txt"
    return desktop_root / "sidecar-build-requirements.txt"


def _venv_python(desktop_root: Path, system: str | None = None) -> Path:
    resolved = system or platform.system()
    if resolved == "Windows":
        return desktop_root / ".venv" / "Scripts" / "python.exe"
    return desktop_root / ".venv" / "bin" / "python"


def _validate_supported_platform(
    system: str | None = None, machine: str | None = None
) -> None:
    resolved_sys = system or platform.system()
    resolved_arch = (machine or platform.machine()).lower()
    supported: dict[str, set[str]] = {
        "Darwin": {"arm64", "aarch64", "x86_64", "amd64"},
        "Windows": {"amd64", "x86_64", "arm64", "aarch64"},
        "Linux": {"x86_64", "amd64", "aarch64", "arm64"},
    }
    allowed_arches = supported.get(resolved_sys)
    if allowed_arches is None or resolved_arch not in allowed_arches:
        raise SystemExit(
            f"Unsupported packaged sidecar host target: {resolved_sys} {resolved_arch}"
        )


def main() -> int:
    desktop_root = Path(__file__).resolve().parents[1]
    repository_root = desktop_root.parents[1]
    tauri_root = desktop_root / "src-tauri"
    target_root = tauri_root / "target"
    migrations = repository_root / "src" / "dataforge_workbench" / "state" / "migrations"
    studio_migrations = repository_root / "src" / "dataforge_workbench" / "studio" / "migrations"
    builtin_plugins = repository_root / "src" / "dataforge_workbench" / "plugins" / "builtin"
    entrypoint = repository_root / "src" / "dataforge_workbench" / "desktop" / "__main__.py"
    current_system = platform.system()
    requirements = _requirements_path(desktop_root, current_system)
    _validate_supported_platform(current_system, platform.machine())
    if (
        not migrations.is_dir()
        or not studio_migrations.is_dir()
        or not builtin_plugins.is_dir()
        or not entrypoint.is_file()
    ):
        raise SystemExit("DataForge package resources are missing")

    pins = _read_pins(requirements)
    python = os.environ.get("DATAFORGE_DESKTOP_BUILD_PYTHON") or str(
        _venv_python(desktop_root, current_system)
    )
    if not Path(python).is_absolute() or not Path(python).is_file():
        raise SystemExit("Create the pinned sidecar build venv before packaging")
    report = _environment_probe(python)
    issues = _validate_environment_report(report, pins)
    if issues:
        raise SystemExit("; ".join(issues))
    if sys.argv[1:] == ["--check-environment"]:
        print("Sidecar build environment PASS: Python 3.12.14 and exact pinned packages")
        return 0
    if sys.argv[1:]:
        raise SystemExit("Unknown build_sidecar.py option")

    separator = os.pathsep
    staging_root = target_root / "sidecar-dist-staging"
    work_root = target_root / "sidecar-work"
    spec_root = target_root / "sidecar-spec"
    pyinstaller_config = target_root / "pyinstaller-config"
    generated_paths = (staging_root, work_root, spec_root, pyinstaller_config)
    target_root.mkdir(parents=True, exist_ok=True)
    for path in generated_paths:
        _safe_remove_generated(path, target_root)

    command = [
        python,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--console",
        "--collect-all",
        "pip",
        *CAPABILITY_RUNTIME_IMPORT_ARGS,
        "--name",
        "dataforge-sidecar",
        "--distpath",
        str(staging_root),
        "--workpath",
        str(work_root),
        "--specpath",
        str(spec_root),
        "--paths",
        str(repository_root / "src"),
        "--add-data",
        f"{migrations}{separator}dataforge_workbench/state/migrations",
        "--add-data",
        f"{studio_migrations}{separator}dataforge_workbench/studio/migrations",
        "--add-data",
        f"{builtin_plugins}{separator}dataforge_workbench/plugins/builtin",
        str(entrypoint),
    ]
    environment = os.environ.copy()
    environment["PYINSTALLER_CONFIG_DIR"] = str(pyinstaller_config)
    completed = subprocess.run(command, cwd=desktop_root, env=environment, check=False)
    if completed.returncode:
        return completed.returncode

    staged_bundle = staging_root / "dataforge-sidecar"
    binary = staged_bundle / _sidecar_binary_name(current_system)
    if not binary.is_file() or (current_system != "Windows" and not os.access(binary, os.X_OK)):
        raise SystemExit("PyInstaller did not create the fixed executable")
    size = sum(path.stat().st_size for path in staged_bundle.rglob("*") if path.is_file())
    if size > MAX_SIDECAR_BYTES:
        raise SystemExit("Packaged sidecar exceeds the 250 MiB release safety limit")
    included_modules = _analysis_modules(work_root / "dataforge-sidecar" / "Analysis-00.toc")
    _validate_analysis_modules(included_modules)

    final_bundle = tauri_root / "sidecar" / "dist" / "dataforge-sidecar"
    final_bundle.parent.mkdir(parents=True, exist_ok=True)
    _safe_remove_generated(final_bundle, tauri_root / "sidecar" / "dist")
    shutil.move(str(staged_bundle), str(final_bundle))
    print(f"Fresh sidecar verified: {size} bytes; optional runtimes absent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
