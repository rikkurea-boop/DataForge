from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path
from types import ModuleType

import pytest

import dataforge_workbench.plugins.installer as installer_module
from dataforge_workbench.desktop.capabilities import _packages_match
from dataforge_workbench.plugins.package_worker import _read_request, run


def _request(
    environment: Path,
    operation: str,
    requirements: object,
    capability: object = None,
) -> BytesIO:
    target = (
        environment / ".wheelhouse"
        if operation == "download"
        else environment
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    target.mkdir(parents=True, exist_ok=True)
    if operation == "install":
        (environment / ".wheelhouse").mkdir(exist_ok=True)
        ((environment / ".wheelhouse") / "fixture.whl").write_bytes(b"wheel fixture")
    return BytesIO(
        json.dumps(
            {
                "operation": operation,
                "environment": str(environment),
                "target": str(target),
                "requirements": requirements,
                "capability": capability,
            }
        ).encode()
        + b"\n"
    )


@pytest.mark.parametrize(
    "requirements",
    [
        ["docling"],
        ["docling>=2"],
        ["--index-url=https://example.invalid"],
        ["https://example.invalid/pkg.whl"],
        ["docling==2.129.0", "docling==2.129.0"],
        ["docling==2.129.0", {"name": "unexpected"}],
    ],
)
def test_package_worker_rejects_unpinned_or_expansive_requests(
    tmp_path: Path, requirements: object
) -> None:
    with pytest.raises((TypeError, ValueError)):
        _read_request(_request(tmp_path, "download", requirements))


def test_package_worker_rejects_symlinked_and_nonempty_targets(tmp_path: Path) -> None:
    real_target = tmp_path / ".wheelhouse"
    real_target.mkdir()
    environment = tmp_path / "symlinked-environment"
    environment.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        _read_request(_request(environment, "download", ["docling==2.129.0"]))

    (real_target / "unmanaged.py").write_text("unexpected = True\n", encoding="utf-8")
    with pytest.raises(ValueError):
        _read_request(_request(tmp_path, "download", ["docling==2.129.0"]))


@pytest.mark.parametrize(
    "capability,requirements,expected_imports",
    [
        ("documents", ["docling==2.129.0"], ["docling"]),
        (
            "asr",
            ["faster-whisper==1.2.1", "ctranslate2==4.8.2", "av==18.1.0"],
            ["faster_whisper", "ctranslate2", "av"],
        ),
    ],
)
def test_package_worker_uses_fixed_wheel_only_pip_and_verifies_known_capability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capability: str,
    requirements: list[str],
    expected_imports: list[str],
) -> None:
    environment = tmp_path / "runtime"
    environment.mkdir()
    calls: list[list[str]] = []
    imports: list[str] = []

    def fake_pip(arguments: list[str]) -> int:
        calls.append(arguments)
        return 0

    pip_packages = {
        "pip": ModuleType("pip"),
        "pip._internal": ModuleType("pip._internal"),
        "pip._internal.cli": ModuleType("pip._internal.cli"),
        "pip._internal.cli.main": ModuleType("pip._internal.cli.main"),
    }
    pip_packages["pip._internal.cli.main"].main = fake_pip
    for name, module in pip_packages.items():
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        "dataforge_workbench.plugins.package_worker.importlib.import_module",
        lambda name: imports.append(name),
    )

    request = _request(environment, "install", requirements, capability)
    target = environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    result = run(request)

    assert result == 0
    assert calls == [
        [
            "install", "--disable-pip-version-check", "--no-input", "--no-cache-dir",
            "--only-binary=:all:", "--no-index", "--find-links", str(environment / ".wheelhouse"),
            "--target", str(target), *requirements,
        ],
        ["check"],
    ]
    assert imports == expected_imports


def test_package_worker_fails_closed_when_pip_check_finds_inconsistent_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    environment = tmp_path / "runtime"
    environment.mkdir()
    calls: list[list[str]] = []

    def fake_pip(arguments: list[str]) -> int:
        calls.append(arguments)
        return 1 if arguments == ["check"] else 0

    pip_packages = {
        "pip": ModuleType("pip"),
        "pip._internal": ModuleType("pip._internal"),
        "pip._internal.cli": ModuleType("pip._internal.cli"),
        "pip._internal.cli.main": ModuleType("pip._internal.cli.main"),
    }
    pip_packages["pip._internal.cli.main"].main = fake_pip
    for name, module in pip_packages.items():
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)

    imported: list[str] = []
    monkeypatch.setattr(
        "dataforge_workbench.plugins.package_worker.importlib.import_module",
        lambda name: imported.append(name),
    )

    assert run(
        _request(
            environment,
            "install",
            ["faster-whisper==1.2.1", "ctranslate2==4.8.2", "av==18.1.0"],
            "asr",
        )
    ) == 1
    assert calls[-1] == ["check"]
    assert imported == []
    assert "verification_category=pip_check; exit_code=1" in capsys.readouterr().err


def test_installed_package_lock_is_deterministic_and_matches_site_packages(tmp_path: Path) -> None:
    target = tmp_path / "site-packages"
    target.mkdir()
    for distribution, name, version in (
        ("zeta", "Zeta", "1.2"),
        ("alpha_pkg", "Alpha-Pkg", "3.4.5"),
    ):
        metadata = target / f"{distribution}.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            encoding="utf-8",
        )

    lock = installer_module._installed_package_lock(target)
    lock_path = tmp_path / "dataforge-capability.lock"
    lock_path.write_bytes(lock)

    assert lock == b"Alpha-Pkg==3.4.5\nZeta==1.2\n"
    assert _packages_match(
        target, {"Alpha-Pkg": "3.4.5", "Zeta": "1.2"}, lock_path
    )


def test_installer_routes_pinned_packages_to_isolated_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = tmp_path / "runtime"
    environment.mkdir()
    target = installer_module._plugin_site_packages(environment)
    captured: list[dict[str, object]] = []
    wait_timeouts: list[float | None] = []

    class CapturedInput(BytesIO):
        saved = b""

        def close(self) -> None:
            self.saved = self.getvalue()
            super().close()

    class FakeProcess:
        returncode = 0

        def __init__(self, command: list[str], **kwargs) -> None:
            self.stdin = CapturedInput()
            self.stdout = BytesIO()
            self.stderr = BytesIO()
            captured.append({"command": command, "kwargs": kwargs, "process": self})

        def wait(self, timeout=None) -> int:
            wait_timeouts.append(timeout)
            return self.returncode

    monkeypatch.setattr(installer_module.subprocess, "Popen", FakeProcess)
    phases: list[str] = []
    installer_module._run_pip(
        target,
        ["docling==2.129.0"],
        capability="documents",
        progress=phases.append,
    )

    requests = [json.loads(item["process"].stdin.saved.decode().strip()) for item in captured]
    assert [request["operation"] for request in requests] == ["download", "install"]
    assert requests[0] == {
        "operation": "download",
        "environment": str(environment),
        "target": str(environment / ".wheelhouse"),
        "requirements": ["docling==2.129.0"],
        "capability": None,
    }
    assert requests[1] == {
        "operation": "install",
        "environment": str(environment),
        "target": str(target),
        "requirements": ["docling==2.129.0"],
        "capability": "documents",
    }
    assert all("--package-worker" in item["command"] for item in captured)
    assert all(item["kwargs"]["env"]["PIP_CONFIG_FILE"] == installer_module.os.devnull for item in captured)
    assert all(timeout is not None and 0 < timeout <= installer_module._PIP_TIMEOUT for timeout in wait_timeouts)
    assert all(item["kwargs"]["shell"] is False for item in captured)
    assert phases == ["DOWNLOADING", "INSTALLING"]
