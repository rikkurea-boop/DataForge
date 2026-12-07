from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from dataforge_workbench.plugins.host import PluginHost
from dataforge_workbench.plugins.manifest import load_manifest
from dataforge_workbench.plugins.models import (
    ASYNC_JOB_STATES,
    CAPABILITIES,
    NETWORK_POSTURES,
    PLUGIN_API_VERSION,
    PLUGIN_PROTOCOL,
    PluginError,
)
from dataforge_workbench.plugins.protocol import (
    encode_frame,
    normalize_health_result,
    normalize_job_result,
    read_frame,
    validate_secret_handles,
)
from dataforge_workbench.plugins.registry import PluginRegistry, _tree_sha256
from dataforge_workbench.plugins.sdk import serve

PLUGIN_ROOT = Path(__file__).parents[2] / "src" / "dataforge_workbench" / "plugins" / "builtin"


def _frame(message: dict[str, object]) -> bytes:
    return encode_frame(message)


def _install_python_plugin(
    tmp_path: Path,
    *,
    plugin_id: str = "v2-provider-plugin",
    capabilities: tuple[str, ...] = ("train", "evaluate", "synthesize", "gpu_compute"),
    permissions: tuple[str, ...] = ("plugin_storage",),
    network_posture: str | None = "optional",
    script_body: str,
) -> tuple[PluginRegistry, str]:
    storage = tmp_path / "storage"
    installed = storage / "installed" / plugin_id
    installed.mkdir(parents=True, exist_ok=True)
    revision = hashlib.sha1(plugin_id.encode("utf-8")).hexdigest()
    caps_toml = ", ".join(f'"{cap}"' for cap in capabilities)
    perms_toml = ", ".join(f'"{perm}"' for perm in permissions)
    posture_line = f'network_posture = "{network_posture}"\n' if network_posture is not None else ""
    manifest_text = (
        f"[plugin]\n"
        f'id = "{plugin_id}"\n'
        f'name = "V2 Provider"\n'
        f'version = "1.0.0"\n'
        f"plugin_api = 1\n"
        f'description = "V2 test provider"\n'
        f'author = "DataForge"\n'
        f'license = "MIT"\n'
        f'entrypoint = "provider_mod:run"\n'
        f"capabilities = [{caps_toml}]\n"
        f"permissions = [{perms_toml}]\n"
        f'platforms = ["darwin", "linux", "win32"]\n'
        f'dataforge_compatibility = ">=0.1.0"\n'
        f'source = "community"\n'
        f'revision = "{revision}"\n'
        f"dependencies = []\n"
        f'health_check = "health"\n'
        f"{posture_line}"
        f"\n[plugin.runtime]\n"
        f'type = "python"\n'
    )
    manifest_path = installed / "dataforge-plugin.toml"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    (installed / "provider_mod.py").write_text(script_body, encoding="utf-8")

    registry = PluginRegistry(storage_root=storage, manifest_roots=[storage / "installed"])
    registry.set_developer_mode(True)
    environment = storage / "environments" / plugin_id / revision
    environment.mkdir(parents=True, exist_ok=True)
    lock_path = environment / "dataforge-plugin.lock"
    lock_path.write_text("# lock\n", encoding="utf-8")
    repo_url = f"https://example.invalid/{plugin_id}.git"
    registry.register_installed_plugin(
        plugin_id,
        repository_url=repo_url,
        revision=revision,
        runtime_dir=str(installed),
        environment_dir=str(environment),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        tree_sha256=_tree_sha256(installed) or "",
        dependency_lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        installed_at="2026-11-16T00:00:00Z",
    )
    registry.trust_revision(plugin_id, repo_url, revision)
    registry.set_enabled(plugin_id, True)
    return registry, plugin_id


def _spawn_test_sdk_subprocess(plugin_script: Path, state_file: Path) -> subprocess.Popen[bytes]:
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('provider_mod', {str(plugin_script)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        f"sys.exit(mod.serve_stdio({str(state_file)!r}))"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        close_fds=True,
    )


def test_manifest_v2_capabilities_and_network_posture(tmp_path: Path) -> None:
    assert {"train", "evaluate", "synthesize", "gpu_compute"} <= CAPABILITIES
    assert NETWORK_POSTURES == frozenset({"none", "optional", "required"})

    v1_manifest = load_manifest(PLUGIN_ROOT / "web_content" / "dataforge-plugin.toml")
    assert v1_manifest.network_posture == "none"

    base = (PLUGIN_ROOT / "web_content" / "dataforge-plugin.toml").read_text(encoding="utf-8")
    v2_text = (
        re.sub(
            r"capabilities\s*=\s*\[[^\]]*\]",
            'capabilities = ["train", "evaluate", "synthesize", "gpu_compute"]',
            base,
        )
        + '\nnetwork_posture = "optional"\n'
    )
    v2_path = tmp_path / "dataforge-plugin.toml"
    v2_path.write_text(v2_text, encoding="utf-8")
    v2_manifest = load_manifest(v2_path)
    assert set(v2_manifest.capabilities) == {"train", "evaluate", "synthesize", "gpu_compute"}
    assert v2_manifest.network_posture == "optional"

    bad_path = tmp_path / "bad.toml"
    bad_path.write_text(base + '\nnetwork_posture = "always"\n', encoding="utf-8")
    with pytest.raises(PluginError) as exc_info:
        load_manifest(bad_path)
    assert exc_info.value.kind == "manifest_invalid"


def test_sdk_async_jobs_secret_handles_and_multilevel_health() -> None:
    req1 = "11111111-1111-4111-8111-111111111111"
    req2 = "22222222-2222-4222-8222-222222222222"
    req3 = "33333333-3333-4333-8333-333333333333"
    req4 = "44444444-4444-4444-8444-444444444444"
    req5 = "55555555-5555-4555-8555-555555555555"
    stop_id = "66666666-6666-4666-8666-666666666666"

    incoming = io.BytesIO(
        _frame({"protocol": PLUGIN_PROTOCOL, "type": "hello", "api_version": PLUGIN_API_VERSION})
        + _frame({"protocol": PLUGIN_PROTOCOL, "type": "request", "id": req1, "operation": "health", "payload": {}})
        + _frame({
            "protocol": PLUGIN_PROTOCOL, "type": "request", "id": req2,
            "operation": "prepare_job",
            "payload": {"capability": "train", "secret_handles": [{"handle_id": "hf-tok"}]},
        })
        + _frame({
            "protocol": PLUGIN_PROTOCOL, "type": "request", "id": req3,
            "operation": "start",
            "payload": {"job_id": "job-1", "secret_handles": ["hf-tok"]},
        })
        + _frame({
            "protocol": PLUGIN_PROTOCOL, "type": "request", "id": req4,
            "operation": "status",
            "payload": {"job_id": "job-1"},
        })
        + _frame({
            "protocol": PLUGIN_PROTOCOL, "type": "request", "id": req5,
            "operation": "cancel",
            "payload": {"job_id": "job-1"},
        })
        + _frame({"protocol": PLUGIN_PROTOCOL, "type": "shutdown", "id": stop_id})
    )
    output = io.BytesIO()
    observed_secrets: list[str] = []

    def health_handler(_payload: dict[str, object]) -> dict[str, object]:
        return {
            "state": "degraded",
            "capabilities": {
                "train": {"state": "healthy"},
                "gpu_compute": {"state": "unhealthy", "reason": "no CUDA device"},
            },
        }

    def handler(operation: str, payload: dict[str, object]) -> dict[str, object]:
        if operation == "prepare_job":
            resolved = payload.get("resolved_secrets", {})
            assert isinstance(resolved, dict)
            observed_secrets.append(str(resolved.get("hf-tok")))
            return {"job_id": "job-1", "state": "pending", "staging_outputs": ["staging/job-1"]}
        if operation == "start":
            return {"job_id": str(payload["job_id"]), "state": "running", "progress": {"percent": 10}}
        if operation == "status":
            return {
                "job_id": str(payload["job_id"]),
                "state": "succeeded",
                "progress": {"percent": 100},
                "metrics": {"loss": 0.12},
                "staging_outputs": ["staging/job-1/model.safetensors"],
            }
        if operation == "cancel":
            return {"job_id": str(payload["job_id"]), "state": "cancelled"}
        raise PluginError("protocol_invalid")

    rc = serve(
        handler,
        capabilities={"train", "gpu_compute"},
        input_stream=incoming,
        output_stream=output,
        health_handler=health_handler,
        secret_resolver=lambda handle_id: {"hf-tok": "hf_super_secret_value"}[handle_id],
    )
    assert rc == 0
    assert observed_secrets == ["hf_super_secret_value"]

    output.seek(0)
    frames = []
    while (frame := read_frame(output)) is not None:
        frames.append(frame)

    assert frames[1]["result"] == {
        "state": "degraded",
        "capabilities": {
            "train": {"state": "healthy"},
            "gpu_compute": {"state": "unhealthy", "reason": "no CUDA device"},
        },
    }
    assert frames[2]["result"] == {
        "job_id": "job-1",
        "state": "pending",
        "staging_outputs": ["staging/job-1"],
    }
    assert frames[3]["result"] == {"job_id": "job-1", "state": "running", "progress": {"percent": 10}}
    assert frames[4]["result"]["state"] == "succeeded"
    assert frames[4]["result"]["metrics"] == {"loss": 0.12}
    assert frames[5]["result"] == {"job_id": "job-1", "state": "cancelled"}
    assert b"hf_super_secret_value" not in output.getvalue()


def test_host_async_jobs_multilevel_health_and_secret_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "provider_state.json"
    script_body = '''
from __future__ import annotations
import json
from pathlib import Path
from dataforge_workbench.plugins.sdk import serve

def serve_stdio(state_path: str) -> int:
    state_file = Path(state_path)
    def health_handler(_payload):
        return {
            "state": "degraded",
            "capabilities": {
                "train": {"state": "healthy"},
                "gpu_compute": {"state": "unhealthy", "reason": "VRAM unavailable"},
            },
        }
    def handle(operation, payload):
        data = json.loads(state_file.read_text()) if state_file.exists() else {}
        if operation == "prepare_job":
            resolved = payload.get("resolved_secrets", {})
            data["saw_secret"] = resolved.get("hf-key") == "hf_resolved_999"
            data["state"] = "pending"
            state_file.write_text(json.dumps(data))
            return {"job_id": "job-42", "state": "pending", "staging_outputs": ["staging/42"]}
        if operation == "start":
            data["state"] = "running"
            state_file.write_text(json.dumps(data))
            return {"job_id": payload["job_id"], "state": "running", "progress": {"percent": 25}}
        if operation == "status":
            return {
                "job_id": payload["job_id"],
                "state": "succeeded",
                "progress": {"percent": 100},
                "metrics": {"eval_loss": 0.08},
                "staging_outputs": ["staging/42/out.parquet"],
            }
        if operation == "cancel":
            return {"job_id": payload["job_id"], "state": "cancelled"}
        return {}
    return serve(
        handle,
        capabilities={"train", "evaluate", "gpu_compute"},
        health_handler=health_handler,
        secret_resolver=lambda hid: {"hf-key": "hf_resolved_999"}[hid],
    )
'''
    registry, plugin_id = _install_python_plugin(tmp_path, script_body=script_body)
    plugin_script = registry.storage_root / "installed" / plugin_id / "provider_mod.py"

    host = PluginHost(registry, timeout=10.0)
    monkeypatch.setattr(
        host,
        "_spawn_python",
        lambda _m, _i, _r, _e: _spawn_test_sdk_subprocess(plugin_script, state_file),
    )

    health = host.health(plugin_id)
    assert health["state"] == "degraded"
    assert registry.info(plugin_id).health == "DEGRADED"
    assert registry.is_capability_ready(plugin_id, "train") is True
    assert registry.is_capability_ready(plugin_id, "gpu_compute") is False
    assert registry.resolve_optional("train") is not None
    assert registry.resolve_optional("gpu_compute") is None

    # Persisted capability_health survives registry reload
    reloaded = PluginRegistry(
        storage_root=registry.storage_root,
        manifest_roots=[registry.storage_root / "installed"],
    )
    assert reloaded.is_capability_ready(plugin_id, "gpu_compute") is False
    assert reloaded.is_capability_ready(plugin_id, "train") is True

    # Unhealthy capability is blocked at host boundary
    with pytest.raises(PluginError) as unavail_exc:
        host.prepare_job(plugin_id, {"capability": "gpu_compute"})
    assert unavail_exc.value.kind == "unavailable"

    # Raw secrets in secret_handles are rejected before spawn
    with pytest.raises(PluginError) as raw_exc:
        host.prepare_job(
            plugin_id,
            {"capability": "train"},
            secret_handles=[{"handle_id": "hf-key", "secret": "hf_resolved_999"}],
        )
    assert raw_exc.value.kind == "protocol_invalid"

    # Full async job lifecycle with opaque secret_handles
    prep = host.prepare_job(
        plugin_id,
        {"capability": "train"},
        secret_handles=[{"handle_id": "hf-key"}],
    )
    assert prep == {"job_id": "job-42", "state": "pending", "staging_outputs": ["staging/42"]}
    assert json.loads(state_file.read_text())["saw_secret"] is True
    assert "hf_resolved_999" not in json.dumps(host.invocation_diagnostic)

    started = host.start_job(plugin_id, "job-42")
    assert started == {"job_id": "job-42", "state": "running", "progress": {"percent": 25}}

    status = host.job_status(plugin_id, "job-42")
    assert status["state"] == "succeeded"
    assert status["metrics"] == {"eval_loss": 0.08}
    assert status["staging_outputs"] == ["staging/42/out.parquet"]

    cancelled = host.cancel_job(plugin_id, "job-42")
    assert cancelled == {"job_id": "job-42", "state": "cancelled"}


def test_protocol_validators_reject_malformed_inputs() -> None:
    assert ASYNC_JOB_STATES == frozenset({"pending", "running", "succeeded", "failed", "cancelled"})
    assert validate_secret_handles(["h1", {"handle_id": "h2", "scope": "hub"}]) == [
        {"handle_id": "h1"},
        {"handle_id": "h2", "scope": "hub"},
    ]
    with pytest.raises(PluginError):
        validate_secret_handles([{"handle_id": "h1", "token": "raw"}])
    with pytest.raises(PluginError):
        normalize_job_result("status", {"job_id": "j1"})
    with pytest.raises(PluginError):
        normalize_job_result("status", {"job_id": "j1", "state": "unknown"})
    with pytest.raises(PluginError):
        normalize_health_result({"state": "unknown"})
    with pytest.raises(PluginError):
        normalize_health_result({"state": "healthy", "extra": "forbidden"})


def test_host_unhealthy_state_network_posture_and_cancel_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_body = '''
from __future__ import annotations
import time
from dataforge_workbench.plugins.sdk import serve

def serve_stdio(_state_path: str) -> int:
    def health_handler(_payload):
        return {"state": "unhealthy", "capabilities": {"train": {"state": "unhealthy", "reason": "down"}}}
    def handle(operation, _payload):
        if operation == "cancel":
            time.sleep(5.0)
        return {"job_id": "job-x", "state": "running"}
    return serve(handle, capabilities={"train"}, health_handler=health_handler)
'''
    registry, plugin_id = _install_python_plugin(
        tmp_path,
        capabilities=("train",),
        permissions=("plugin_storage",),
        network_posture="none",
        script_body=script_body,
    )
    plugin_script = registry.storage_root / "installed" / plugin_id / "provider_mod.py"
    state_file = tmp_path / "unused.json"

    host = PluginHost(registry, timeout=2.0)
    monkeypatch.setattr(
        host,
        "_spawn_python",
        lambda _m, _i, _r, _e: _spawn_test_sdk_subprocess(plugin_script, state_file),
    )

    with pytest.raises(PluginError) as exc_info:
        host.health(plugin_id)
    assert exc_info.value.kind == "health_failed"
    assert registry.info(plugin_id).health == "FAILED"

    # network_required=True is denied when manifest network_posture is "none"
    registry.set_health(plugin_id, "READY")
    with pytest.raises(PluginError) as net_exc:
        host.prepare_job(plugin_id, {"capability": "train", "network_required": True})
    assert net_exc.value.kind == "permission_denied"

    # PluginHost.cancel(plugin_id) remains available as subprocess termination fallback
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        with host._lock:
            host._active[plugin_id] = proc
        assert host.cancel(plugin_id) is True
        assert proc.wait(timeout=5) is not None
    finally:
        with host._lock:
            host._active.pop(plugin_id, None)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
