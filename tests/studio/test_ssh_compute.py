"""Isolated tests for pure-stdlib SSH Remote GPU backend and Keychain RPC helpers."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import stat
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dataforge_workbench.security import secrets as security_secrets
from dataforge_workbench.security import windows_acl

from dataforge_workbench.security.secrets import (
    SECRET_COLAB_TOKEN,
    SECRET_HF_TOKEN,
    WINDOWS_CREDENTIAL_MAX_BYTES,
    InMemorySecretBackend,
    WorkspaceSecretVault,
    check_windows_keychain_compatibility,
    encoded_payload_byte_size,
    is_allowed_secret_slot,
    ssh_key_slot,
    validate_secret_slot,
)
from dataforge_workbench.studio.compute import (
    ComputeBackend,
    ComputeBackendRegistry,
    ComputeLaunchRequest,
    ComputeRunHandle,
)
from dataforge_workbench.studio.local import StudioRunCancelled
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.ssh import (
    SshComputeBackend,
    SshHostConfig,
    build_scp_base_args,
    build_ssh_base_args,
    exec_ssh_cell,
    materialize_ephemeral_ssh_key,
    probe_ssh_remote,
    run_ssh_script,
    secrets_delete_payload,
    secrets_set_payload,
    secrets_status_payload,
)
from dataforge_workbench.studio.telemetry import format_dataforge_event

_SAMPLE_ED25519_KEY = (
    "-----BEGIN OPENSSH PRIVATE KEY-----\n"
    "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n"
    "QyNTUxOQAAACBfakeTestEd25519KeyMaterial00000000000000000000000000000001\n"
    "-----END OPENSSH PRIVATE KEY-----"
)


def _make_vault(tmp_path: Path) -> WorkspaceSecretVault:
    return WorkspaceSecretVault(tmp_path, backend=InMemorySecretBackend())


class _FakePipePopen:
    """Minimal Popen double streaming stdout lines with optional cancel delay."""

    def __init__(
        self,
        *,
        stdout_lines: list[str],
        stderr_lines: list[str] | None = None,
        returncode: int = 0,
        delay_per_line_s: float = 0.0,
        pid: int = 424242,
    ) -> None:
        self.pid = pid
        self._returncode = returncode
        self._killed = threading.Event()
        self._closed = threading.Event()
        self.stdout = _DelayedLineStream(stdout_lines, delay_per_line_s, self._killed, self._closed)
        self.stderr = io.StringIO("".join(stderr_lines or []))

    def poll(self) -> int | None:
        return -9 if self._killed.is_set() else None

    def kill(self) -> None:
        self._killed.set()

    def wait(self) -> int:
        return -9 if self._killed.is_set() else self._returncode


class _DelayedLineStream:
    def __init__(
        self,
        lines: list[str],
        delay_s: float,
        killed: threading.Event,
        closed: threading.Event,
    ) -> None:
        self._lines = list(lines)
        self._idx = 0
        self._delay_s = delay_s
        self._killed = killed
        self._closed = closed

    def readline(self) -> str:
        if self._killed.is_set() or self._closed.is_set() or self._idx >= len(self._lines):
            return ""
        if self._delay_s > 0:
            self._killed.wait(self._delay_s)
            if self._killed.is_set() or self._closed.is_set():
                return ""
        line = self._lines[self._idx]
        self._idx += 1
        return line

    def close(self) -> None:
        self._closed.set()


def test_secret_slot_allowlist_and_windows_blob_compatibility(tmp_path: Path) -> None:
    assert is_allowed_secret_slot(SECRET_HF_TOKEN) is True
    assert is_allowed_secret_slot("ssh_key:runpod_a100") is True
    assert is_allowed_secret_slot("arbitrary_slot") is False
    assert is_allowed_secret_slot("ssh_key:bad/slot") is False
    assert validate_secret_slot(f"  {SECRET_COLAB_TOKEN} ") == SECRET_COLAB_TOKEN

    with pytest.raises(ValueError, match="Unsupported secret slot"):
        validate_secret_slot("bad_slot")

    ed_size, ed_ok, ed_warn = check_windows_keychain_compatibility("ssh_key:default", _SAMPLE_ED25519_KEY)
    assert ed_size == encoded_payload_byte_size(_SAMPLE_ED25519_KEY)
    assert ed_size <= WINDOWS_CREDENTIAL_MAX_BYTES
    assert ed_ok is True
    assert ed_warn is None

    oversized_rsa = "R" * 2400
    rsa_size, rsa_ok, rsa_warn = check_windows_keychain_compatibility("ssh_key:rsa_host", oversized_rsa)
    assert rsa_size > WINDOWS_CREDENTIAL_MAX_BYTES
    assert rsa_ok is False
    assert rsa_warn is not None and "Ed25519" in rsa_warn

    vault = _make_vault(tmp_path)
    st0 = secrets_status_payload(vault, configured_ssh_host_id="runpod_1")
    assert st0["backend"] == "memory"
    assert st0["windows_max_blob_bytes"] == 2560
    assert any(item["slot"] == "ssh_key:runpod_1" and item["present"] is False for item in st0["slots"])

    set_res = secrets_set_payload(vault, slot="ssh_key:runpod_1", value=_SAMPLE_ED25519_KEY)
    assert set_res["present"] is True
    assert set_res["windows_compatible"] is True
    assert "BEGIN OPENSSH PRIVATE KEY" not in json.dumps(set_res)

    st1 = secrets_status_payload(vault, slot="ssh_key:runpod_1")
    assert st1["slots"] == [{"slot": "ssh_key:runpod_1", "present": True, "backend": "memory"}]

    del_res = secrets_delete_payload(vault, slot="ssh_key:runpod_1")
    assert del_res == {
        "slot": "ssh_key:runpod_1",
        "deleted": True,
        "present": False,
        "backend": "memory",
    }


def test_ssh_host_config_validation_blocks_injection_and_insecure_policies(tmp_path: Path) -> None:
    kh = tmp_path / "known_hosts"
    cfg = SshHostConfig.from_dict(
        {
            "host_id": "runpod_a100",
            "hostname": "198.51.100.42",
            "port": "2222",
            "username": "ubuntu",
            "remote_work_dir": "~/dataforge_runs",
            "remote_python": "/opt/venv/bin/python3",
            "host_key_policy": "accept_new",
            "known_hosts_path": str(kh),
        }
    )
    assert cfg.is_configured() is True
    assert cfg.display_target() == "ubuntu@198.51.100.42:2222"
    assert SshHostConfig.from_dict(None).host_id == "default"

    with pytest.raises(StudioError, match="hostname"):
        SshHostConfig(hostname="-oProxyCommand=evil")
    with pytest.raises(StudioError, match="username"):
        SshHostConfig(hostname="example.com", username="-root")
    with pytest.raises(StudioError, match="port"):
        SshHostConfig(hostname="example.com", port=0)
    with pytest.raises(StudioError, match="port"):
        SshHostConfig(hostname="example.com", port=70000)
    with pytest.raises(StudioError, match="host_key_policy"):
        SshHostConfig(hostname="example.com", host_key_policy="no")  # type: ignore[arg-type]
    with pytest.raises(StudioError, match="remote_work_dir"):
        SshHostConfig(hostname="example.com", remote_work_dir="~/ok; rm -rf /")
    with pytest.raises(StudioError, match="remote_python"):
        SshHostConfig(hostname="example.com", remote_python="python3; id")
    with pytest.raises(StudioError, match="known_hosts_path"):
        SshHostConfig(hostname="example.com", known_hosts_path="relative/known_hosts")


def test_ssh_and_scp_command_builders_enforce_hardened_flags(tmp_path: Path) -> None:
    kh = tmp_path / "known_hosts"
    host = SshHostConfig(
        host_id="vast",
        hostname="gpu.example.net",
        port=22022,
        username="trainer",
        host_key_policy="strict",
        known_hosts_path=str(kh),
    )
    key_path = tmp_path / "id_ed25519"
    ssh_args = build_ssh_base_args(host, key_path=key_path, ssh_bin="/usr/bin/ssh")
    assert ssh_args[:4] == ["/usr/bin/ssh", "-i", str(key_path), "-p"]
    assert "22022" in ssh_args
    assert "BatchMode=yes" in ssh_args
    assert "StrictHostKeyChecking=yes" in ssh_args
    assert "IdentitiesOnly=yes" in ssh_args
    assert "ForwardAgent=no" in ssh_args
    assert "ClearAllForwardings=yes" in ssh_args
    assert f"UserKnownHostsFile={kh}" in ssh_args
    assert ssh_args[-2:] == ["--", "trainer@gpu.example.net"]

    accept_host = SshHostConfig(hostname="gpu.example.net", host_key_policy="accept_new")
    scp_args = build_scp_base_args(accept_host, key_path=key_path, scp_bin="/usr/bin/scp", recursive=True)
    assert scp_args[:5] == ["/usr/bin/scp", "-i", str(key_path), "-P", "22"]
    assert "StrictHostKeyChecking=accept-new" in scp_args
    assert "-r" in scp_args
    assert scp_args[-1] == "--"


def test_materialize_ephemeral_ssh_key_permissions_and_cleanup_on_error(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path)
    vault.set_json(ssh_key_slot("runpod"), {"private_key": _SAMPLE_ED25519_KEY})

    observed_path: Path | None = None
    with (
        pytest.raises(RuntimeError, match="boom"),
        materialize_ephemeral_ssh_key(vault, "runpod") as key_path,
    ):
        observed_path = key_path
        assert key_path.is_file()
        assert key_path.read_text(encoding="utf-8").endswith("\n")
        if os.name != "nt":
            assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
            assert stat.S_IMODE(key_path.parent.stat().st_mode) == 0o700
        raise RuntimeError("boom")

    assert observed_path is not None
    assert not observed_path.exists()
    assert not observed_path.parent.exists()


def test_probe_ssh_remote_sanitizes_env_and_parses_gpu_readiness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault = _make_vault(tmp_path)
    host = SshHostConfig(host_id="gpu1", hostname="gpu.example.net", port=2222, username="root")

    missing = probe_ssh_remote(host, vault=vault, ssh_bin="ssh")
    assert missing["reachable"] is False
    assert missing["key_present"] is False
    assert "No SSH private key" in str(missing["probe_error"])

    vault.set_text(ssh_key_slot("gpu1"), _SAMPLE_ED25519_KEY)
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/evil.sock")
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token_abc123")

    captured_env: dict[str, str] = {}
    captured_cmd: list[str] = []
    captured_input: list[str | None] = []

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_env.update(kwargs.get("env") or {})
        captured_cmd[:] = list(cmd)
        captured_input.append(kwargs.get("input"))
        payload = {
            "remote_os": "Linux",
            "python_version": "3.11.9",
            "cuda_available": True,
            "gpu_name": "NVIDIA A100-SXM4-80GB",
            "gpu_vram_gb": 80.0,
            "disk_free_gb": 120.5,
            "packages": {
                "torch": "2.5.1",
                "transformers": "4.47.0",
                "peft": "0.14.0",
                "trl": "0.13.0",
                "safetensors": "0.4.5",
            },
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload) + "\n", stderr="")

    report = probe_ssh_remote(host, vault=vault, ssh_bin="/usr/bin/ssh", runner=_fake_runner)
    assert report["reachable"] is True
    assert report["key_present"] is True
    assert report["cuda_available"] is True
    assert report["gpu_name"] == "NVIDIA A100-SXM4-80GB"
    assert report["finetune_ready"] is True
    assert report["steering_ready"] is True
    assert "SSH_AUTH_SOCK" not in captured_env
    assert "HF_TOKEN" not in captured_env
    assert captured_cmd[-1].endswith(" -")
    assert " -c " not in captured_cmd[-1]
    assert captured_input and "cuda_available" in str(captured_input[0])

    def _fail_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            255,
            stdout="",
            stderr="Permission denied hf_LeakedSecretToken123456",
        )

    failed = probe_ssh_remote(host, vault=vault, ssh_bin="/usr/bin/ssh", runner=_fail_runner)
    assert failed["reachable"] is False
    assert "hf_LeakedSecretToken123456" not in str(failed["probe_error"])
    assert "[REDACTED_TOKEN]" in str(failed["probe_error"])


def test_run_ssh_script_and_backend_streams_events_and_verifies_sha256(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path)
    vault.set_text(ssh_key_slot("pod1"), _SAMPLE_ED25519_KEY)
    host = SshHostConfig(
        host_id="pod1",
        hostname="gpu.example.net",
        port=2222,
        username="ubuntu",
        remote_work_dir="/workspace/df_runs",
    )
    artifact_bytes = b"GGUF_MOCK_WEIGHTS_PAYLOAD"
    expected_sha = hashlib.sha256(artifact_bytes).hexdigest()

    recorded_cmds: list[list[str]] = []
    stages: list[str] = []
    live_events: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        exe = os.path.basename(cmd[0])
        if exe == "ssh" and "pwd" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, stdout="/workspace/df_runs/ft_run\n", stderr="")
        if exe == "scp" and cmd[-2].startswith("ubuntu@gpu.example.net:"):
            dst = Path(cmd[-1])
            dst.write_bytes(artifact_bytes)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakePipePopen:
        recorded_cmds.append(list(cmd))
        lines = [
            "starting training...\n",
            format_dataforge_event("train_step", step=1, loss=1.12) + "\n",
            format_dataforge_event(
                "model_exported",
                artifact_path="/workspace/df_runs/ft_run/model.gguf",
                size_bytes=len(artifact_bytes),
                sha256=expected_sha,
            )
            + "\n",
        ]
        return _FakePipePopen(stdout_lines=lines)

    backend = SshComputeBackend(
        get_host_config=lambda: host,
        secret_vault=vault,
        runner_getter=lambda: lambda **kw: run_ssh_script(
            **kw,
            ssh_bin="/usr/bin/ssh",
            scp_bin="/usr/bin/scp",
            run_cmd=_fake_run,
            popen_factory=_fake_popen,
        ),
        probe_getter=lambda: lambda h, vault: probe_ssh_remote(h, vault=vault, ssh_bin="/usr/bin/ssh"),
    )
    assert isinstance(backend, ComputeBackend)
    registry = ComputeBackendRegistry()
    registry.register(backend)
    assert registry.get("ssh_remote") is backend

    dl_dir = tmp_path / "downloads"
    res = registry.get("ssh_remote").launch(
        ComputeLaunchRequest(
            script="print('hello remote gpu')\n",
            uploads=(("data/train.jsonl", b'{"text":"ok"}\n'),),
            job_tag="ft_run",
            download_dir=dl_dir,
            on_stage=stages.append,
            on_event=live_events.append,
        )
    )
    assert stages == ["connecting_ssh", "uploading_dataset", "running_training", "downloading_artifacts"]
    assert len(live_events) == 2
    out_file = dl_dir / "model.gguf"
    assert out_file.is_file()
    assert out_file.read_bytes() == artifact_bytes
    assert res["downloaded_artifacts"]["exported_model_path"] == str(out_file)
    assert res["download_metadata"]["exported_model_path"]["verified_sha256"] is True
    assert res["download_metadata"]["exported_model_path"]["sha256"] == expected_sha
    assert res["resolved_runtime_spec"] == "ssh:pod1"

    # Cell scratchpad helper
    cell_res = exec_ssh_cell(
        host=host,
        vault=vault,
        code="print('cell ok')",
        runner=lambda **kw: run_ssh_script(
            **kw,
            ssh_bin="/usr/bin/ssh",
            scp_bin="/usr/bin/scp",
            run_cmd=_fake_run,
            popen_factory=lambda cmd, **_kw: _FakePipePopen(stdout_lines=["cell ok\n"]),
        ),
    )
    assert cell_res["ok"] is True
    assert "cell ok" in cell_res["stdout"]


def test_run_ssh_script_rejects_sha256_mismatch_and_path_traversal(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path)
    vault.set_text(ssh_key_slot("pod1"), _SAMPLE_ED25519_KEY)
    host = SshHostConfig(
        host_id="pod1",
        hostname="gpu.example.net",
        remote_work_dir="/workspace/df_runs",
    )

    with pytest.raises(StudioError, match="Unsafe upload filename"):
        run_ssh_script(
            host=host,
            vault=vault,
            script="print('x')",
            uploads=(("../escape.jsonl", b"x"),),
            ssh_bin="/usr/bin/ssh",
            scp_bin="/usr/bin/scp",
            run_cmd=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout="/workspace/df_runs/ssh_job\n", stderr=""),
        )

    def _run_bad_dl(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        exe = os.path.basename(cmd[0])
        if exe == "ssh" and "pwd" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, stdout="/workspace/df_runs/job_bad\n", stderr="")
        if exe == "scp" and cmd[-2].startswith("root@gpu.example.net:"):
            Path(cmd[-1]).write_bytes(b"corrupted-bytes")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    dl_dir = tmp_path / "dl_sha_fail"
    with pytest.raises(StudioError, match="SHA-256 mismatch"):
        run_ssh_script(
            host=host,
            vault=vault,
            script="print('x')",
            uploads=(),
            job_tag="job_bad",
            download_dir=dl_dir,
            ssh_bin="/usr/bin/ssh",
            scp_bin="/usr/bin/scp",
            run_cmd=_run_bad_dl,
            popen_factory=lambda cmd, **_kw: _FakePipePopen(
                stdout_lines=[
                    format_dataforge_event(
                        "model_exported",
                        artifact_path="/workspace/df_runs/job_bad/bad.gguf",
                        sha256="a" * 64,
                    )
                    + "\n"
                ]
            ),
        )
    assert list(dl_dir.glob(".*tmp")) == []

    with pytest.raises(StudioError, match="outside remote job dir"):
        run_ssh_script(
            host=host,
            vault=vault,
            script="print('x')",
            uploads=(),
            job_tag="job_escape",
            download_dir=tmp_path / "dl_escape",
            ssh_bin="/usr/bin/ssh",
            scp_bin="/usr/bin/scp",
            run_cmd=lambda cmd, **_kw: subprocess.CompletedProcess(
                cmd, 0, stdout="/workspace/df_runs/job_escape\n", stderr=""
            ),
            popen_factory=lambda cmd, **_kw: _FakePipePopen(
                stdout_lines=[
                    format_dataforge_event(
                        "model_exported",
                        artifact_path="/etc/passwd",
                    )
                    + "\n"
                ]
            ),
        )


def test_run_ssh_script_cancellation_kills_local_and_remote_pid(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path)
    vault.set_text(ssh_key_slot("pod1"), _SAMPLE_ED25519_KEY)
    host = SshHostConfig(
        host_id="pod1",
        hostname="gpu.example.net",
        remote_work_dir="/workspace/df_runs",
    )
    cancel_event = threading.Event()
    kill_cmds: list[str] = []

    def _run_cmd(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if os.path.basename(cmd[0]) == "ssh":
            kill_cmds.append(cmd[-1])
            if "pwd" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="/workspace/df_runs/job_cancel\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _trigger_cancel() -> None:
        time.sleep(0.05)
        cancel_event.set()

    backend = SshComputeBackend(get_host_config=lambda: host, secret_vault=vault)
    handle = ComputeRunHandle(run_id="r-ssh-1", backend_name="ssh_remote", cancel_event=cancel_event)

    t = threading.Thread(target=_trigger_cancel, daemon=True)
    t.start()
    try:
        with pytest.raises(StudioRunCancelled):
            run_ssh_script(
                host=host,
                vault=vault,
                script="print('slow')",
                uploads=(),
                job_tag="job_cancel",
                cancel_event=cancel_event,
                on_process_start=lambda p: setattr(handle, "proc", p),
                ssh_bin="/usr/bin/ssh",
                scp_bin="/usr/bin/scp",
                run_cmd=_run_cmd,
                popen_factory=lambda cmd, **_kw: _FakePipePopen(
                    stdout_lines=["line1\n", "line2\n", "line3\n"],
                    delay_per_line_s=0.3,
                ),
            )
    finally:
        t.join(timeout=1.0)

    assert backend.cancel(handle) is True
    assert any(".df_pid" in cmd and "kill -TERM" in cmd for cmd in kill_cmds)


def test_run_ssh_script_directory_artifact_fallback_and_std_only(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path)
    vault.set_text(ssh_key_slot("pod1"), _SAMPLE_ED25519_KEY)
    host = SshHostConfig(
        host_id="pod1",
        hostname="gpu.example.net",
        remote_work_dir="~/df_work",
    )
    dl_dir = tmp_path / "dl_dir"

    def _run_dir_dl(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        exe = os.path.basename(cmd[0])
        if exe == "ssh" and "pwd" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, stdout="/home/root/df_work/job_dir\n", stderr="")
        if exe == "scp" and cmd[-2].startswith("root@gpu.example.net:"):
            if "-r" not in cmd:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not a regular file")
            dst_dir = Path(cmd[-1])
            dst_dir.mkdir(parents=True, exist_ok=True)
            (dst_dir / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
            (dst_dir / "model.safetensors").write_bytes(b"SAFETENSORS")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res = run_ssh_script(
        host=host,
        vault=vault,
        script="print('export')",
        uploads=(),
        job_tag="job_dir",
        download_dir=dl_dir,
        ssh_bin="/usr/bin/ssh",
        scp_bin="/usr/bin/scp",
        run_cmd=_run_dir_dl,
        popen_factory=lambda cmd, **_kw: _FakePipePopen(
            stdout_lines=[
                format_dataforge_event(
                    "model_exported",
                    artifact_path="/home/root/df_work/job_dir/hf_merged_out",
                )
                + "\n"
            ]
        ),
    )
    out_dir = dl_dir / "hf_merged_out"
    assert out_dir.is_dir()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model.safetensors").is_file()
    assert res["downloaded_artifacts"]["exported_model_path"] == str(out_dir)


def test_studio_service_ssh_remote_workflow_preserves_config_and_never_echoes_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataforge_workbench.cli.single_node import init_workspace
    from dataforge_workbench.studio import StudioService

    monkeypatch.setenv("DATAFORGE_SECRET_BACKEND", "file")
    ws = tmp_path / "ws-ssh-svc"
    ws.mkdir()
    init_workspace(ws)
    (tmp_path / "known_hosts").write_text("gpu.example.net ssh-ed25519 AAAA\n", encoding="utf-8")

    probe_calls: list[str] = []
    run_calls: list[dict[str, Any]] = []

    def _fake_prober(host: SshHostConfig, **_kwargs: Any) -> dict[str, Any]:
        probe_calls.append(host.display_target())
        return {
            "backend": "ssh_remote",
            "configured": True,
            "reachable": True,
            "host": host.to_dict(),
            "target": host.display_target(),
            "key_slot": ssh_key_slot(host.host_id),
            "key_present": True,
            "key_backend": "file_fallback",
            "remote_os": "Linux",
            "python_version": "3.11.9",
            "cuda_available": True,
            "gpu_name": "NVIDIA A100-SXM4-80GB",
            "gpu_vram_gb": 80.0,
            "disk_free_gb": 240.0,
            "packages": {"torch": "2.5.1", "unsloth": "2025.2"},
            "finetune_ready": True,
            "steering_ready": True,
            "probe_error": None,
        }

    def _fake_runner(**kwargs: Any) -> dict[str, Any]:
        run_calls.append(dict(kwargs))
        dl_dir = kwargs.get("download_dir")
        downloaded: dict[str, str] = {}
        if dl_dir is not None and kwargs.get("job_tag") != "scratchpad_cell":
            dl_dir.mkdir(parents=True, exist_ok=True)
            adapter_zip = dl_dir / "adapter.zip"
            adapter_zip.write_bytes(b"PK-FAKE-ZIP")
            downloaded["adapter_zip_path"] = str(adapter_zip)
        return {
            "ok": True,
            "stdout": "ssh-ok\n",
            "stderr": "",
            "events": [{"stage": "training_completed", "train_loss": 0.19, "train_rows": 2}],
            "downloaded_artifacts": downloaded,
            "download_metadata": {},
            "resolved_runtime_spec": f"ssh:{kwargs['host'].host_id}",
            "ssh_remote": True,
            "local_compute": False,
            "gpu_auto_shutdown": False,
        }

    svc = StudioService(ws, ssh_runner=_fake_runner, ssh_prober=_fake_prober)

    configured = svc.ssh_configure(
        host_id="runpod1",
        hostname="gpu.example.net",
        port=2222,
        username="ubuntu",
        remote_work_dir="~/df_ssh",
        remote_python="python3",
        host_key_policy="strict",
        known_hosts_path=str(tmp_path / "known_hosts"),
        connect_timeout_s=20,
        set_as_default_mode=True,
    )
    assert configured["execution_mode"] == "ssh_remote"
    assert configured["ssh"]["configured"] is True
    assert configured["ssh"]["target"] == "ubuntu@gpu.example.net:2222"
    assert configured["ssh"]["has_key"] is False

    # Re-configuring Colab/local settings MUST preserve ssh_host
    reconf = svc.colab_configure(default_spec="gpu_a100", execution_mode="ssh_remote")
    assert reconf["ssh_host"]["hostname"] == "gpu.example.net"
    assert reconf["ssh_host"]["port"] == 2222

    # Secret store + status + delete without plaintext echo
    set_res = svc.secrets_set(slot="ssh_key:runpod1", value=_SAMPLE_ED25519_KEY)
    assert set_res["present"] is True
    assert set_res["windows_compatible"] is True
    assert _SAMPLE_ED25519_KEY not in json.dumps(set_res)

    st_res = svc.secrets_status(slot="ssh_key:runpod1")
    assert st_res["slots"][0]["present"] is True

    # Config JSON on disk must contain zero secret key material
    raw_cfg_json = (ws / "studio" / "config.json").read_text(encoding="utf-8")
    assert "BEGIN OPENSSH PRIVATE KEY" not in raw_cfg_json

    probed = svc.ssh_probe()
    assert probed["reachable"] is True
    assert probed["gpu_name"] == "NVIDIA A100-SXM4-80GB"
    assert probe_calls == ["ubuntu@gpu.example.net:2222"]

    cell = svc.colab_exec_cell(code="print('hello ssh')", execution_mode="ssh_remote")
    assert cell["ok"] is True
    assert cell["execution_mode"] == "ssh_remote"

    ft = svc.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        records=[{"instruction": "Hi", "input": "", "output": "Hello"}],
        execution_mode="ssh_remote",
        async_mode=False,
    )
    assert ft["run"]["status"] == "completed"
    assert ft["run"]["execution_mode"] == "ssh_remote"
    assert ft["run"]["config_summary"]["ssh_remote"] is True
    assert ft["run"]["config_summary"]["gpu_auto_shutdown"] is False
    # Self-hosted safety: auto_install=False inside generated script
    script_text = Path(ft["run"]["artifacts"]["script_path"]).read_text(encoding="utf-8")
    assert "AUTO_INSTALL = False" in script_text

    deleted = svc.secrets_delete(slot="ssh_key:runpod1")
    assert deleted["deleted"] is True
    assert svc.colab_status()["ssh"]["has_key"] is False


def test_ssh_known_hosts_path_validation_and_space_quoting(tmp_path: Path) -> None:
    from dataforge_workbench.studio.models import SshHostConfig, StudioError
    from dataforge_workbench.studio.ssh import build_scp_base_args, build_ssh_base_args

    with pytest.raises(StudioError) as exc_info:
        SshHostConfig(hostname="gpu.example.net", known_hosts_path='/tmp/bad"known_hosts')
    assert exc_info.value.code == "DF618"

    key_path = tmp_path / "id_ed25519"
    spaced_path = str(tmp_path / "Application Support" / "known_hosts")
    spaced = SshHostConfig(
        hostname="gpu.example.net",
        known_hosts_path=spaced_path,
    )
    ssh_args = build_ssh_base_args(spaced, key_path=key_path)
    scp_args = build_scp_base_args(spaced, key_path=key_path)
    expected_quoted = f'UserKnownHostsFile="{spaced_path}"'
    assert expected_quoted in ssh_args
    assert expected_quoted in scp_args

    plain_path = str(tmp_path / "known_hosts")
    plain = SshHostConfig(
        hostname="gpu.example.net",
        known_hosts_path=plain_path,
    )
    assert f"UserKnownHostsFile={plain_path}" in build_ssh_base_args(plain, key_path=key_path)
    assert f"UserKnownHostsFile={plain_path}" in build_scp_base_args(plain, key_path=key_path)


def test_distinct_valid_host_ids_keep_distinct_secret_slots(tmp_path):
    host_ids = ["gpu", ".gpu", "gpu.", "_gpu", "gpu_", "gpu-"]
    vault = _make_vault(tmp_path)
    for host_id in host_ids:
        assert ssh_key_slot(host_id) == f"ssh_key:{host_id}"
        vault.set_text(ssh_key_slot(host_id), f"key for {host_id}")
    for host_id in host_ids:
        with vault.get_secret(ssh_key_slot(host_id)) as secret:
            assert secret.reveal_str() == f"key for {host_id}"


@pytest.mark.parametrize("host_id", ["", "a/b", "a b", " gpu", "gpu ", "-gpu", "a" * 65])
def test_secret_slot_rejects_invalid_host_ids_without_sanitizing(host_id):
    with pytest.raises(ValueError):
        ssh_key_slot(host_id)


def test_remote_hardware_probe_script_compiles():
    from dataforge_workbench.studio.ssh import _REMOTE_PROBE_SCRIPT

    compile(_REMOTE_PROBE_SCRIPT, "<SSH hardware probe>", "exec")


@pytest.mark.parametrize("callback", ["on_process_start", "on_event"])
def test_callback_failure_cleans_up_ssh_worker_before_propagating(tmp_path, monkeypatch, callback):
    from dataforge_workbench.studio import ssh as ssh_mod

    vault = _make_vault(tmp_path)
    vault.set_text(ssh_key_slot("pod1"), _SAMPLE_ED25519_KEY)
    host = SshHostConfig(host_id="pod1", hostname="gpu.example.net", remote_work_dir="/workspace/df_runs")
    proc = _FakePipePopen(stdout_lines=[format_dataforge_event("train_step", step=1) + "\n"])
    waited = []
    original_wait = proc.wait
    proc.wait = lambda: (waited.append(True), original_wait())[1]
    monkeypatch.setattr(ssh_mod, "terminate_local_process_tree", lambda worker: worker.kill())
    remote_kills = []

    def run_cmd(cmd, **kwargs):
        if ".df_pid" in cmd[-1]:
            remote_kills.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout="/workspace/df_runs/callback\n", stderr="")

    def fail(value):
        raise RuntimeError("callback sentinel")

    with pytest.raises(RuntimeError, match="callback sentinel"):
        run_ssh_script(
            host=host, vault=vault, script="pass", uploads=(), job_tag="callback",
            ssh_bin="/usr/bin/ssh", scp_bin="/usr/bin/scp", run_cmd=run_cmd,
            popen_factory=lambda *args, **kwargs: proc, **{callback: fail},
        )
    assert proc._killed.is_set()
    assert proc._closed.is_set()
    assert proc.stderr.closed
    assert waited
    assert remote_kills


def test_ssh_progress_history_is_bounded_and_keeps_result_events(tmp_path):
    from dataforge_workbench.studio.telemetry import MAX_LIVE_TELEMETRY_EVENTS

    vault = _make_vault(tmp_path)
    vault.set_text(ssh_key_slot("pod1"), _SAMPLE_ED25519_KEY)
    host = SshHostConfig(host_id="pod1", hostname="gpu.example.net", remote_work_dir="/workspace/df_runs")
    lines = [format_dataforge_event("model_exported", artifact_path="model.gguf") + "\n"]
    lines += [format_dataforge_event("train_step", step=i) + "\n" for i in range(1000)]
    seen = []
    result = run_ssh_script(
        host=host, vault=vault, script="pass", uploads=(), job_tag="history",
        ssh_bin="/usr/bin/ssh", scp_bin="/usr/bin/scp",
        run_cmd=lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="/workspace/df_runs/history\n", stderr=""),
        popen_factory=lambda *args, **kwargs: _FakePipePopen(stdout_lines=lines),
        on_event=seen.append,
    )
    assert len(result["events"]) == MAX_LIVE_TELEMETRY_EVENTS + 1
    assert result["events"][0]["stage"] == "model_exported"
    assert result["events"][-1]["step"] == 999
    assert len(seen) == 1001


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("error_type", [subprocess.TimeoutExpired, OSError])
def test_ssh_download_exceptions_cleanup_partial_files_and_preserve_previous_export(tmp_path, directory, error_type):
    vault = _make_vault(tmp_path)
    vault.set_text(ssh_key_slot("pod1"), _SAMPLE_ED25519_KEY)
    host = SshHostConfig(host_id="pod1", hostname="gpu.example.net", remote_work_dir="/workspace/df_runs")
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    previous = download_dir / "model"
    if directory:
        previous.mkdir()
        (previous / "weights").write_bytes(b"old weights")
    else:
        previous.write_bytes(b"old weights")

    def run_cmd(cmd, **kwargs):
        if Path(cmd[0]).name == "scp" and cmd[-2].startswith("root@gpu.example.net:"):
            path = Path(cmd[-1])
            if directory and "-r" not in cmd:
                path.write_bytes(b"partial first attempt")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not a regular file")
            if directory:
                path.mkdir()
                (path / "partial").write_bytes(b"partial weights")
            else:
                path.write_bytes(b"partial weights")
            if error_type is subprocess.TimeoutExpired:
                raise subprocess.TimeoutExpired(cmd, 1800)
            raise OSError("SCP interrupted")
        return subprocess.CompletedProcess(cmd, 0, stdout="/workspace/df_runs/job_cleanup\n", stderr="")

    with pytest.raises(error_type):
        run_ssh_script(
            host=host, vault=vault, script="pass", uploads=(), job_tag="job_cleanup",
            download_dir=download_dir, ssh_bin="/usr/bin/ssh", scp_bin="/usr/bin/scp",
            run_cmd=run_cmd,
            popen_factory=lambda *args, **kwargs: _FakePipePopen(stdout_lines=[
                format_dataforge_event("model_exported", artifact_path="/workspace/df_runs/job_cleanup/model") + "\n",
            ]),
        )
    assert list(download_dir.iterdir()) == [previous]
    assert ((previous / "weights") if directory else previous).read_bytes() == b"old weights"


@pytest.mark.parametrize("returncode", [1, 255])
def test_ssh_nonzero_exit_attempts_remote_cleanup(tmp_path, returncode):
    vault = _make_vault(tmp_path)
    vault.set_text(ssh_key_slot("pod1"), _SAMPLE_ED25519_KEY)
    host = SshHostConfig(host_id="pod1", hostname="gpu.example.net", remote_work_dir="/workspace/df_runs")
    remote_kills = []
    def run_cmd(cmd, **kwargs):
        if "kill" in cmd[-1]:
            remote_kills.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout="/workspace/df_runs/lost\n", stderr="")
    with pytest.raises(StudioError, match=f"code {returncode}"):
        run_ssh_script(host=host, vault=vault, script="pass", uploads=(), job_tag="lost",
            ssh_bin="/usr/bin/ssh", scp_bin="/usr/bin/scp", run_cmd=run_cmd,
            popen_factory=lambda *a, **kw: _FakePipePopen(stdout_lines=[], returncode=returncode))
    assert remote_kills


def test_materialize_ephemeral_ssh_key_restricts_windows_acl_before_write_and_logs_wipe_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from dataforge_workbench.studio import ssh as studio_ssh

    vault = _make_vault(tmp_path)
    vault.set_json(ssh_key_slot("winpod"), {"private_key": _SAMPLE_ED25519_KEY})

    acl_calls: list[tuple[Path, bool, bytes]] = []
    proxy_os = SimpleNamespace(**{name: getattr(os, name) for name in dir(os)})
    proxy_os.name = "nt"
    monkeypatch.setattr(studio_ssh, "os", proxy_os)
    monkeypatch.setattr(studio_ssh.time, "sleep", lambda _s: None)

    def fake_acl(path: Path, *, directory: bool = False) -> None:
        content = b"" if directory else Path(path).read_bytes()
        acl_calls.append((Path(path), directory, content))

    monkeypatch.setattr(security_secrets, "_restrict_windows_secret_acl", fake_acl)
    monkeypatch.setattr(studio_ssh, "secure_wipe_file", lambda _p: (_ for _ in ()).throw(PermissionError("locked")))

    with caplog.at_level(logging.WARNING, logger="dataforge_workbench.studio.ssh"):
        with materialize_ephemeral_ssh_key(vault, "winpod") as key_path:
            assert key_path.read_text(encoding="utf-8").endswith("\n")

    assert len(acl_calls) == 2
    assert acl_calls[0][1] is True
    assert acl_calls[1] == (key_path, False, b"")
    assert any("Failed to zero-wipe ephemeral SSH key file" in rec.message for rec in caplog.records)
    assert "PRIVATE KEY" not in caplog.text
    assert not key_path.parent.exists()


def test_windows_acl_rejects_owner_sid_mismatch_before_set_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    key_file = tmp_path / "id_key"
    key_file.write_text("dummy", encoding="utf-8")

    set_called = []
    freed = []
    closed = []

    def open_process_token(_proc, _access, out_tok):
        ctypes.cast(out_tok, ctypes.POINTER(ctypes.c_void_p))[0] = 0x111
        return 1

    def get_token_info(_tok, _cls, buf, size, out_req):
        ctypes.cast(out_req, ctypes.POINTER(ctypes.c_uint32))[0] = ctypes.sizeof(windows_acl._SidAndAttributes)
        if buf is None or size == 0:
            return 0
        struct_obj = windows_acl._SidAndAttributes(Sid=0x222, Attributes=0)
        ctypes.memmove(buf, ctypes.byref(struct_obj), ctypes.sizeof(struct_obj))
        return 1

    def get_named_security(_path, _obj_type, _info, out_owner, *_rest):
        out_sec_desc = _rest[-1]
        ctypes.cast(out_owner, ctypes.POINTER(ctypes.c_void_p))[0] = 0x333
        ctypes.cast(out_sec_desc, ctypes.POINTER(ctypes.c_void_p))[0] = 0x444
        return 0

    fake_advapi = SimpleNamespace(
        OpenProcessToken=open_process_token,
        GetTokenInformation=get_token_info,
        GetNamedSecurityInfoW=get_named_security,
        EqualSid=lambda a, b: 0,
        ConvertStringSecurityDescriptorToSecurityDescriptorW=lambda *_a: 1,
        SetFileSecurityW=lambda *a: set_called.append(a) or 1,
    )
    fake_kernel = SimpleNamespace(
        GetCurrentProcess=lambda: 1,
        CloseHandle=lambda h: closed.append(h) or 1,
        LocalFree=lambda p: freed.append(p) or None,
    )
    monkeypatch.setattr(windows_acl, "_win32_security_apis", lambda: (fake_advapi, fake_kernel))
    monkeypatch.setattr(windows_acl.ctypes, "get_last_error", lambda: 122, raising=False)

    with pytest.raises(PermissionError, match="not owned by current user"):
        windows_acl.restrict_windows_secret_acl(key_file)

    assert set_called == []
    assert any(getattr(p, "value", p) == 0x444 for p in freed)
    assert any(getattr(h, "value", h) == 0x111 for h in closed)
