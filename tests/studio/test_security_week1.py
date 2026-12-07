"""Week 1 security regression tests for Track 1.1 (Keychain/RAM), 1.2 (Supply Chain), and 1.3 (Sandbox)."""

from __future__ import annotations

import ast
import ctypes
import ctypes.util
import json
import os
import pickle
import stat
import struct
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.security import sandbox as sandbox_mod
from dataforge_workbench.security import secrets as secrets_mod
from dataforge_workbench.security.sandbox import (
    SandboxPolicy,
    apply_linux_landlock,
    build_macos_seatbelt_profile,
    prepare_sandboxed_command,
    sanitized_subprocess_env,
)
from dataforge_workbench.security.secrets import (
    SECRET_GOOGLE_OAUTH_CLIENT,
    SECRET_HF_TOKEN,
    FileFallbackSecretBackend,
    InMemorySecretBackend,
    LinuxSecretServiceBackend,
    MacOSKeychainBackend,
    SecretValue,
    WindowsCredentialBackend,
    WorkspaceSecretVault,
    redact_secret_text,
    ssh_key_slot,
)
from dataforge_workbench.security.supply_chain import (
    ModelSecurityPolicy,
    assert_model_artifact_safe,
    scan_chat_template_ssti,
    scan_model_artifact,
    scan_pickle_bytes,
    validate_hf_revision,
)
from dataforge_workbench.studio.colab import ColabTokenStore
from dataforge_workbench.studio.finetune import (
    FinetuneJobConfig,
    render_adapter_compare_script,
    render_model_export_script,
    render_unsloth_training_script,
)
from dataforge_workbench.studio.local import run_local_script
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.steering import (
    render_steering_compare_script,
    render_steering_extract_script,
)
from dataforge_workbench.studio.weights import inspect_weights_artifact


def _write_minimal_safetensors(path: Path, *, tensor_name: str = "lora_A.weight") -> None:
    payload = struct.pack("<ffff", 0.1, -0.2, 0.3, -0.4)
    header = {
        tensor_name: {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, len(payload)],
        }
    }
    header_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header_bytes).to_bytes(8, "little") + header_bytes + payload)


# ---------------------------------------------------------------------------
# Track 1.1 — OS Keychain, RAM Zeroizing & Legacy Migration
# ---------------------------------------------------------------------------


def test_secret_value_redacts_formatting_and_zeroizes_ram() -> None:
    sec = SecretValue("hf_top_secret_value_12345")
    assert str(sec) == "[REDACTED]"
    assert repr(sec) == "[REDACTED]"
    assert f"{sec}" == "[REDACTED]"
    assert sec.reveal_str() == "hf_top_secret_value_12345"

    buf_ref = sec._buf
    sec.zeroize()
    assert len(buf_ref) == 0
    assert not bool(sec)
    with pytest.raises(ValueError, match="zeroized"):
        sec.reveal_str()


def test_macos_and_linux_backends_pass_secrets_only_via_stdin() -> None:
    calls: list[tuple[list[str], str | None]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((list(cmd), kwargs.get("input")))
        if "find-generic-password" in cmd or "lookup" in cmd:
            # Echo back the exact encoded payload passed on stdin during set().
            last_input = next((inp for c, inp in reversed(calls[:-1]) if inp), "")
            if "security" in cmd[0] and "-X " in last_input:
                hex_part = last_input.strip().rsplit("-X ", 1)[1]
                return subprocess.CompletedProcess(cmd, 0, stdout=hex_part + "\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=last_input + "\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    mac = MacOSKeychainBackend(runner=fake_run)
    mac.set("com.dataforge.desktop", "ws1:hf_token", "hf_secret_abc_999")
    argv, stdin_data = calls[-1]
    assert "hf_secret_abc_999" not in " ".join(argv)
    assert stdin_data is not None and "-X " in stdin_data
    assert mac.get("com.dataforge.desktop", "ws1:hf_token") == "hf_secret_abc_999"

    calls.clear()
    lin = LinuxSecretServiceBackend(secret_tool_bin="secret-tool", runner=fake_run)
    lin.set("com.dataforge.desktop", "ws1:ssh_key:gpu1", "-----BEGIN KEY-----")
    argv_l, stdin_l = calls[-1]
    assert "BEGIN KEY" not in " ".join(argv_l)
    assert stdin_l is not None and stdin_l.startswith("dfsec1:")
    assert lin.get("com.dataforge.desktop", "ws1:ssh_key:gpu1") == "-----BEGIN KEY-----"


def test_workspace_vault_migrates_legacy_secrets_and_wipes_plaintext(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    legacy_token = ws / ".secrets" / "colab_token.json"
    legacy_oauth = ws / ".secrets" / "google_oauth_client.json"
    legacy_token.parent.mkdir(parents=True)
    legacy_token.write_text(
        json.dumps(
            {
                "schema": "dataforge.colab-oauth-token.v1",
                "access_token": "ya29.legacy-access-token",
                "refresh_token": "1//legacy-refresh-token",
                "expires_at": "2099-01-01T00:00:00Z",
                "scopes": ["https://www.googleapis.com/auth/colaboratory"],
            }
        ),
        encoding="utf-8",
    )
    legacy_oauth.write_text(
        json.dumps({"installed": {"client_id": "cid-legacy", "client_secret": "csec-legacy"}}),
        encoding="utf-8",
    )

    backend = InMemorySecretBackend()
    vault = WorkspaceSecretVault(ws, backend=backend)
    store = ColabTokenStore(ws, vault=vault)

    status = store.redacted_status()
    assert status["connected"] is True
    assert status["has_refresh_token"] is True
    assert status["storage_backend"] == "memory"
    assert not legacy_token.exists()
    assert store.load_access_token() == "ya29.legacy-access-token"

    assert vault.migrate_legacy_file(SECRET_GOOGLE_OAUTH_CLIENT, legacy_oauth) is True
    assert not legacy_oauth.exists()
    oauth_loaded = vault.get_json(SECRET_GOOGLE_OAUTH_CLIENT)
    assert oauth_loaded is not None
    assert oauth_loaded["installed"]["client_secret"] == "csec-legacy"

    vault.set_text(SECRET_HF_TOKEN, "hf_workspace_token_42")
    vault.set_text(ssh_key_slot("runpod-a100"), "ssh-ed25519 AAAA...")
    assert vault.get_secret(SECRET_HF_TOKEN).reveal_str() == "hf_workspace_token_42"  # type: ignore[union-attr]
    assert vault.get_secret(ssh_key_slot("runpod-a100")).reveal_str() == "ssh-ed25519 AAAA..."  # type: ignore[union-attr]


def test_redact_secret_text_strips_hf_github_google_and_bearer_tokens() -> None:
    msg = (
        "Failed auth: Bearer ya29.abc123def hf_abcdefghijklmno "
        "ghp_1234567890abcdef client_secret=topsecret99"
    )
    clean = redact_secret_text(msg)
    assert "ya29.abc123def" not in clean
    assert "hf_abcdefghijklmno" not in clean
    assert "ghp_1234567890abcdef" not in clean
    assert "topsecret99" not in clean


# ---------------------------------------------------------------------------
# Track 1.2 — AI Model Supply-Chain Guardrails
# ---------------------------------------------------------------------------


def test_validate_hf_revision_requires_40_hex_commit_sha() -> None:
    valid_sha = "0123456789abcdef0123456789abcdef01234567"
    assert validate_hf_revision(valid_sha, required=True) == valid_sha
    assert validate_hf_revision("", required=False) is None

    for bad in ("main", "v1.0", "0123456789ABCDEF0123456789ABCDEF01234567", "abc123", "../head"):
        with pytest.raises(StudioError, match="Commit-SHA"):
            validate_hf_revision(bad)
    with pytest.raises(StudioError, match="required"):
        validate_hf_revision("", required=True)


def test_supply_chain_blocks_pickle_disguised_safetensors_ssti_and_gguf(tmp_path: Path) -> None:
    # 1. Legacy .bin / .pt blocked
    bad_bin = tmp_path / "pytorch_model.bin"
    bad_bin.write_bytes(b"\x80\x04\x95\x00")
    with pytest.raises(StudioError, match="UNSAFE_PICKLE_FORMAT"):
        assert_model_artifact_safe(bad_bin)

    # 2. Dangerous pickle opcodes detected statically via pickletools
    class _Exploit:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    evil_pkl = pickle.dumps(_Exploit())
    findings = scan_pickle_bytes(evil_pkl, source="evil.pkl")
    assert any(f.code == "DANGEROUS_PICKLE_OPCODE" for f in findings)

    # 3. Pickle stream disguised with .safetensors extension blocked
    disguised = tmp_path / "model.safetensors"
    disguised.write_bytes(evil_pkl)
    with pytest.raises(StudioError, match="DISGUISED_PICKLE_IN_SAFETENSORS"):
        inspect_weights_artifact(disguised)

    # 4. ZIP archive disguised with .safetensors extension blocked
    disguised_zip = tmp_path / "zip_model.safetensors"
    with zipfile.ZipFile(disguised_zip, "w") as zf:
        zf.writestr("archive/data.pkl", evil_pkl)
    with pytest.raises(StudioError, match="DISGUISED_ZIP_IN_SAFETENSORS"):
        assert_model_artifact_safe(disguised_zip)

    # 5. Checkpoint directory with CVE-2024-34359 chat_template SSTI & remote .py code
    ckpt_dir = tmp_path / "bad_ckpt"
    _write_minimal_safetensors(ckpt_dir / "model.safetensors")
    (ckpt_dir / "modeling_custom.py").write_text("print('remote')\n", encoding="utf-8")
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{{ ''.__class__.__mro__[1].__subclasses__()[40]('/etc/passwd').read() }}"
            }
        ),
        encoding="utf-8",
    )
    report = scan_model_artifact(ckpt_dir)
    codes = {f["code"] for f in report["findings"]}
    assert "CHAT_TEMPLATE_SSTI" in codes
    assert "REMOTE_CODE_FILE_PRESENT" in codes
    assert report["blocked"] is True

    # 6. Malicious GGUF chat_template metadata blocked
    gguf_path = tmp_path / "bad.gguf"
    key = b"tokenizer.chat_template"
    val = b"{{ cycler.__init__.__globals__.os.popen('id').read() }}"
    gguf_bytes = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key))
        + key
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(val))
        + val
    )
    gguf_path.write_bytes(gguf_bytes)
    gguf_report = scan_model_artifact(gguf_path)
    assert gguf_report["blocked"] is True
    assert any(f["code"] == "CHAT_TEMPLATE_SSTI" for f in gguf_report["findings"])

    # 7. Clean safetensors passes and attaches security_scan on inspect
    clean_st = tmp_path / "clean_adapter.safetensors"
    _write_minimal_safetensors(clean_st, tensor_name="base_model.model.layers.0.self_attn.q_proj.lora_A.weight")
    inspected = inspect_weights_artifact(clean_st)
    assert inspected["security_scan"]["passed"] is True
    assert scan_chat_template_ssti("{% for m in messages %}{{ m.content }}{% endfor %}") == []


def test_generated_scripts_enforce_sandbox_jinja_safetensors_and_pinned_revision(tmp_path: Path) -> None:
    pin = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    ft_cfg = FinetuneJobConfig(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        sft_jsonl_path="train.jsonl",
        output_name="safe-run",
        model_revision=pin,
    )
    scripts = [
        render_unsloth_training_script(ft_cfg, execution_mode="local"),
        render_adapter_compare_script(
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            adapter_zip_path="adapter.zip",
            prompt="hello",
            model_revision=pin,
        ),
        render_model_export_script(
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            adapter_zip_name="adapter.zip",
            export_format="hf_merged",
            model_revision=pin,
        ),
        render_steering_extract_script(
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            pairs_jsonl_path="pairs.jsonl",
            trait="concise",
            model_revision=pin,
        ),
        render_steering_compare_script(
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            vector_path="vec.json",
            prompt="hello",
            model_revision=pin,
        ),
    ]
    for code in scripts:
        ast.parse(code)
        assert '"trust_remote_code": false' in code
        assert '"use_safetensors": true' in code
        assert pin in code
        assert "ImmutableSandboxedEnvironment" in code

    ws = tmp_path / "svc_ws"
    init_workspace(ws)
    svc = StudioService(ws)
    with pytest.raises(StudioError, match="Commit-SHA"):
        svc.finetune_launch(
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            records=[{"instruction": "hi", "output": "ok"}],
            model_revision="main",
        )


# ---------------------------------------------------------------------------
# Track 1.3 — OS Kernel Subprocess Sandboxing
# ---------------------------------------------------------------------------


def test_sanitized_subprocess_env_strips_credentials_and_preserves_ml_cache() -> None:
    raw = {
        "PATH": "/usr/bin",
        "HOME": "/Users/demo",
        "HF_HOME": "/Users/demo/.cache/huggingface",
        "HF_TOKEN": "hf_leak_123",
        "AWS_SECRET_ACCESS_KEY": "aws_leak",
        "GITHUB_TOKEN": "ghp_leak",
        "OPENAI_API_KEY": "sk-leak",
        "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
    }
    clean = sanitized_subprocess_env(raw, extra_env={"DATAFORGE_LOCAL_MODE": "1", "BAD_TOKEN": "x"})
    assert clean["PATH"] == "/usr/bin"
    assert clean["HF_HOME"] == "/Users/demo/.cache/huggingface"
    assert clean["DATAFORGE_LOCAL_MODE"] == "1"
    for leaked in ("HF_TOKEN", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "OPENAI_API_KEY", "SSH_AUTH_SOCK", "BAD_TOKEN"):
        assert leaked not in clean


@pytest.mark.skipif(sys.platform == "win32", reason="macOS Seatbelt SBPL uses POSIX paths")
def test_seatbelt_profile_places_deny_rules_after_allow_rules(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    work = ws / "studio" / "run1"
    prof = build_macos_seatbelt_profile(
        SandboxPolicy(workspace_dir=ws, writable_dirs=(work,), allow_network=False)
    )
    allow_idx = prof.index("(allow file-read*")
    deny_idx = prof.index("(deny file-read* file-write*")
    assert deny_idx > allow_idx
    assert ".secrets" in prof
    assert "(deny network*)" in prof


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt integration test")
def test_live_macos_seatbelt_enforces_workspace_write_secrets_and_network_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    work = ws / "studio" / "job1"
    secrets_dir = ws / ".secrets"
    secrets_dir.mkdir(parents=True)
    secret_file = secrets_dir / "token.txt"
    secret_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")
    outside_file = tmp_path / "outside_write.txt"

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_must_not_leak_to_child")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws_must_not_leak")
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)

    script = f"""
import json, os, socket
from pathlib import Path

Path("inside.txt").write_text("allowed_ok", encoding="utf-8")
res = {{
    "inside": Path("inside.txt").read_text(encoding="utf-8"),
    "has_gh_token": "GITHUB_TOKEN" in os.environ,
    "has_aws_secret": "AWS_SECRET_ACCESS_KEY" in os.environ,
}}
try:
    Path({str(outside_file)!r}).write_text("blocked", encoding="utf-8")
    res["outside_write"] = "ALLOWED_UNEXPECTED"
except PermissionError:
    res["outside_write"] = "DENIED"

try:
    Path({str(secret_file)!r}).read_text(encoding="utf-8")
    res["secrets_read"] = "ALLOWED_UNEXPECTED"
except PermissionError:
    res["secrets_read"] = "DENIED"

try:
    s = socket.socket()
    s.settimeout(1.0)
    s.connect(("1.1.1.1", 80))
    res["network"] = "ALLOWED_UNEXPECTED"
except OSError:
    res["network"] = "DENIED"

print("DATAFORGE_EVENT:" + json.dumps({{"stage": "sandbox_probe", **res}}))
"""
    out = run_local_script(
        script=script,
        work_dir=work,
        uploads=[],
        python_executable=sys.executable,
        device_preference="cpu",
        workspace_dir=ws,
        allow_network=False,
        timeout_s=20.0,
    )
    assert out["sandbox"]["engine"] == "macos_seatbelt"
    assert out["sandbox"]["enforced"] is True
    ev = next(item for item in out["events"] if item.get("stage") == "sandbox_probe")
    assert ev["inside"] == "allowed_ok"
    assert ev["has_gh_token"] is False
    assert ev["has_aws_secret"] is False
    assert ev["outside_write"] == "DENIED"
    assert ev["secrets_read"] == "DENIED"
    assert ev["network"] == "DENIED"
    assert not outside_file.exists()


def _gguf_str(text: bytes) -> bytes:
    return struct.pack("<Q", len(text)) + text


def test_supply_chain_gguf_large_vocab_oversized_template_symlinks_and_proto0_pickle(
    tmp_path: Path,
) -> None:
    # 1. GGUF with >16,384 vocab tokens BEFORE malicious chat_template must still scan template
    tokens_blob = b"".join(_gguf_str(b"tok") for _ in range(20_000))
    evil_tmpl = b"{{ ''.__class__.__mro__[1].__subclasses__() }}"
    large_vocab_gguf = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 2)
        + _gguf_str(b"tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, 20_000)
        + tokens_blob
        + _gguf_str(b"tokenizer.chat_template")
        + struct.pack("<I", 8)
        + _gguf_str(evil_tmpl)
    )
    gguf_vocab_path = tmp_path / "large_vocab_ssti.gguf"
    gguf_vocab_path.write_bytes(large_vocab_gguf)
    vocab_report = scan_model_artifact(gguf_vocab_path)
    assert vocab_report["blocked"] is True
    assert any(f["code"] == "CHAT_TEMPLATE_SSTI" for f in vocab_report["findings"])

    # 2. Oversized GGUF chat_template (> 256 KiB) must fail closed instead of skipping
    oversized_tmpl = b" " * 300_000
    oversized_gguf = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + _gguf_str(b"tokenizer.chat_template")
        + struct.pack("<I", 8)
        + _gguf_str(oversized_tmpl)
    )
    oversized_path = tmp_path / "oversized_template.gguf"
    oversized_path.write_bytes(oversized_gguf)
    oversized_report = scan_model_artifact(oversized_path)
    assert oversized_report["blocked"] is True
    assert any(f["code"] == "OVERSIZED_CHAT_TEMPLATE" for f in oversized_report["findings"])

    # 3. Symlink inside model directory must be blocked
    ckpt_dir = tmp_path / "symlink_ckpt"
    ckpt_dir.mkdir()
    outside_target = tmp_path / "outside.safetensors"
    _write_minimal_safetensors(outside_target)
    _write_minimal_safetensors(ckpt_dir / "model.safetensors")
    (ckpt_dir / "evil_link.safetensors").symlink_to(outside_target)
    sym_report = scan_model_artifact(ckpt_dir)
    assert sym_report["blocked"] is True
    assert any(f["code"] == "UNSAFE_SYMLINK_IN_ARTIFACT" for f in sym_report["findings"])

    # 4. Protocol-0 ASCII pickle and ZIP-wrapped .pt must yield DANGEROUS_PICKLE_OPCODE
    permissive = ModelSecurityPolicy(safetensors_only=False)
    proto0_bin = tmp_path / "proto0.bin"
    proto0_bin.write_bytes(b"cos\nsystem\n(S'id'\ntR.")
    proto0_report = scan_model_artifact(proto0_bin, policy=permissive)
    assert proto0_report["blocked"] is True
    assert any(f["code"] == "DANGEROUS_PICKLE_OPCODE" for f in proto0_report["findings"])

    pt_zip = tmp_path / "weights.pt"
    with zipfile.ZipFile(pt_zip, "w") as zf:
        zf.writestr("archive/data.pkl", b"cos\nsystem\n(S'id'\ntR.")
    pt_report = scan_model_artifact(pt_zip, policy=permissive)
    assert pt_report["blocked"] is True
    assert any(f["code"] == "DANGEROUS_PICKLE_OPCODE" for f in pt_report["findings"])

    # 5. ZIP archive containing malicious .jinja template must be blocked
    jinja_zip = tmp_path / "adapter_with_jinja.zip"
    _write_minimal_safetensors(tmp_path / "tmp_st.safetensors")
    with zipfile.ZipFile(jinja_zip, "w") as zf:
        zf.write(tmp_path / "tmp_st.safetensors", arcname="adapter_model.safetensors")
        zf.writestr("custom.jinja", "{{ ''['__' ~ 'class__'] }}")
    jinja_report = scan_model_artifact(jinja_zip)
    assert jinja_report["blocked"] is True
    assert any(f["code"] == "CHAT_TEMPLATE_SSTI" for f in jinja_report["findings"])


def test_linux_landlock_struct_packing_syscalls_file_mask_and_enforce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ctypes.sizeof(sandbox_mod._LandlockPathBeneathAttr) == 12

    ws = tmp_path / "ws"
    work = ws / "studio" / "run1"
    work.mkdir(parents=True)
    sample_file = ws / "sample.txt"
    sample_file.write_text("ok", encoding="utf-8")

    def _raw(arg: Any) -> Any:
        return arg.value if hasattr(arg, "value") else arg

    prctl_calls: list[tuple[int, int]] = []
    handled_fs_seen: list[int] = []
    rules_seen: list[tuple[bool, int]] = []
    restrict_calls: list[tuple[int, int]] = []

    class FakeLibc:
        def prctl(self, opt: Any, arg2: Any, *_rest: Any) -> int:
            prctl_calls.append((int(_raw(opt)), int(_raw(arg2))))
            return 0

        def syscall(self, nr: Any, *args: Any) -> int:
            num = int(_raw(nr))
            if num == sandbox_mod._SYS_LANDLOCK_CREATE_RULESET:
                flags = int(_raw(args[2]))
                if flags == sandbox_mod._LANDLOCK_CREATE_RULESET_VERSION:
                    return 3
                attr = args[0]._obj if hasattr(args[0], "_obj") else ctypes.cast(
                    args[0], ctypes.POINTER(sandbox_mod._LandlockRulesetAttr)
                ).contents
                handled_fs_seen.append(int(attr.handled_access_fs))
                return 99
            if num == sandbox_mod._SYS_LANDLOCK_ADD_RULE:
                path_attr = args[2]._obj if hasattr(args[2], "_obj") else ctypes.cast(
                    args[2], ctypes.POINTER(sandbox_mod._LandlockPathBeneathAttr)
                ).contents
                is_dir = stat.S_ISDIR(os.fstat(int(path_attr.parent_fd)).st_mode)
                rules_seen.append((is_dir, int(path_attr.allowed_access)))
                return 0
            if num == sandbox_mod._SYS_LANDLOCK_RESTRICT_SELF:
                restrict_calls.append((int(_raw(args[0])), int(_raw(args[1]))))
                return 0
            raise AssertionError(f"Unexpected syscall {num}")

    ok = apply_linux_landlock(
        SandboxPolicy(
            workspace_dir=ws,
            writable_dirs=(work,),
            readable_dirs=(sample_file,),
        ),
        executable_paths=(Path(sys.executable),),
        libc=FakeLibc(),
        _force_linux=True,
    )
    assert ok is True
    assert prctl_calls == [(sandbox_mod._PR_SET_NO_NEW_PRIVS, 1)]
    assert len(handled_fs_seen) == 1
    assert (handled_fs_seen[0] & sandbox_mod._LANDLOCK_ACCESS_FS_TRUNCATE) != 0
    assert restrict_calls == [(99, 0)]

    dir_only_bits = (
        sandbox_mod._LANDLOCK_ACCESS_FS_READ_DIR
        | sandbox_mod._LANDLOCK_ACCESS_FS_REMOVE_DIR
        | sandbox_mod._LANDLOCK_ACCESS_FS_REMOVE_FILE
        | sandbox_mod._LANDLOCK_ACCESS_FS_MAKE_DIR
        | sandbox_mod._LANDLOCK_ACCESS_FS_MAKE_REG
        | sandbox_mod._LANDLOCK_ACCESS_FS_MAKE_SYM
    )
    non_dir_rules = [mask for is_dir, mask in rules_seen if not is_dir]
    assert non_dir_rules
    for mask in non_dir_rules:
        assert (mask & dir_only_bits) == 0

    monkeypatch.setattr(sandbox_mod.sys, "platform", "linux")
    monkeypatch.setattr(sandbox_mod, "apply_linux_landlock", lambda *a, **kw: False)
    monkeypatch.setattr(sandbox_mod, "_isolate_linux_network", lambda: True)
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    launch = prepare_sandboxed_command(
        [sys.executable, "-c", "pass"],
        SandboxPolicy(workspace_dir=ws, mode="enforce"),
    )
    assert launch.preexec_fn is not None
    with pytest.raises(RuntimeError, match="enforce"):
        launch.preexec_fn()


def test_windows_credential_backend_ctypes_roundtrip_zeroize_and_size_cap() -> None:
    class FakeAdvapi32:
        def __init__(self) -> None:
            self.entries: dict[str, tuple[bytes, str]] = {}
            self.active_allocs: list[tuple[Any, Any]] = []
            self.write_calls = 0
            self.free_calls = 0

        def CredWriteW(self, cred_ptr: Any, _flags: int) -> int:
            self.write_calls += 1
            cred = cred_ptr._obj if hasattr(cred_ptr, "_obj") else cred_ptr.contents
            size = int(cred.CredentialBlobSize)
            raw = ctypes.string_at(cred.CredentialBlob, size) if size > 0 else b""
            self.entries[str(cred.TargetName)] = (raw, str(cred.UserName or ""))
            return 1

        def CredReadW(self, target: str, _cred_type: int, _flags: int, pp_cred: Any) -> int:
            if target not in self.entries:
                return 0
            raw, user_name = self.entries[target]
            buf = (ctypes.c_ubyte * len(raw))(*raw)
            blob_ptr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)) if raw else None
            cred = secrets_mod._WinCredentialW(
                Flags=0,
                Type=1,
                TargetName=target,
                Comment=None,
                LastWritten=secrets_mod._WinFileTime(0, 0),
                CredentialBlobSize=len(raw),
                CredentialBlob=blob_ptr,
                Persist=2,
                AttributeCount=0,
                Attributes=None,
                TargetAlias=None,
                UserName=user_name,
            )
            self.active_allocs.append((buf, cred))
            out_ptr = ctypes.cast(pp_cred, ctypes.POINTER(ctypes.POINTER(secrets_mod._WinCredentialW)))
            out_ptr[0] = ctypes.pointer(cred)
            return 1

        def CredDeleteW(self, target: str, _cred_type: int, _flags: int) -> int:
            return 1 if self.entries.pop(target, None) is not None else 0

        def CredFree(self, _ptr: Any) -> None:
            self.free_calls += 1

    fake = FakeAdvapi32()
    win = WindowsCredentialBackend(advapi32=fake, force_available=True)
    win.set("com.dataforge.desktop", "ws1:hf_token", "hf_win_test_secret_123")
    assert fake.write_calls == 1
    assert win.get("com.dataforge.desktop", "ws1:hf_token") == "hf_win_test_secret_123"
    assert fake.free_calls == 1
    assert win.delete("com.dataforge.desktop", "ws1:hf_token") is True
    assert win.get("com.dataforge.desktop", "ws1:hf_token") is None

    service, account = "com.dataforge.desktop", "ws1:hf_token"
    canonical, legacy = f"{service}/{account}", f"{account}.{service}"
    value = "legacy 日本語\nprivate key\n"
    for stored in (value, secrets_mod._encode_payload(value)):
        fake.entries[legacy] = (stored.encode("utf-16-le"), account)
        assert win.get(service, account) == value
        assert legacy not in fake.entries
        assert fake.entries[canonical][0] == secrets_mod._encode_payload(value).encode("utf-8")
        fake.entries[legacy] = ("stale".encode("utf-16-le"), account)
        assert win.get(service, account) == value  # Canonical wins over a stale legacy copy.
        assert win.delete(service, account)
        assert not fake.entries

    fake.entries[legacy] = (secrets_mod._encode_payload(value).encode("utf-16-le"), account)
    real_write = fake.CredWriteW
    fake.CredWriteW = lambda *args: 0
    with pytest.raises(OSError, match="CredWriteW"):
        win.get(service, account)
    assert legacy in fake.entries
    fake.CredWriteW = real_write
    win.delete(service, account)

    calls_before = fake.write_calls
    with pytest.raises(ValueError, match="2560"):
        win.set("com.dataforge.desktop", "ws1:ssh_key:big", "A" * 2600)
    assert fake.write_calls == calls_before

    with pytest.raises(ValueError, match="Invalid"):
        win.set("com.dataforge.desktop", "bad slot", "val")


def test_file_fallback_creates_0600_atomically_and_rejects_symlink_dir(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fb = FileFallbackSecretBackend(ws)
    fb.set("com.dataforge.desktop", "ws1:hf_token", "hf_fallback_secret_123")
    target = fb.slot_path("ws1:hf_token")
    assert target.read_text(encoding="utf-8") == "hf_fallback_secret_123"
    if os.name == "posix":
        assert (target.parent.stat().st_mode & 0o777) == 0o700
        assert (target.stat().st_mode & 0o777) == 0o600

    sym_ws = tmp_path / "sym_ws"
    sym_ws.mkdir()
    outside = tmp_path / "outside_secrets"
    outside.mkdir()
    (sym_ws / ".secrets").symlink_to(outside)
    fb_sym = FileFallbackSecretBackend(sym_ws)
    with pytest.raises(OSError, match="symlink"):
        fb_sym.set("com.dataforge.desktop", "ws1:hf_token", "nope")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only live Landlock test")
def test_live_linux_landlock_enforces_workspace_write_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    libc_name = ctypes.util.find_library("c") or "libc.so.6"
    libc = ctypes.CDLL(libc_name, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = int(
        libc.syscall(
            ctypes.c_long(sandbox_mod._SYS_LANDLOCK_CREATE_RULESET),
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_uint32(sandbox_mod._LANDLOCK_CREATE_RULESET_VERSION),
        )
    )
    if abi < 1:
        pytest.skip("Kernel does not expose Landlock ABI")

    ws = tmp_path / "ws"
    work = ws / "studio" / "run1"
    work.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    secret_file = outside / "secret.txt"
    secret_file.write_text("top-secret", encoding="utf-8")
    blocked_out = outside / "blocked.txt"
    workspace_secret = ws / ".secrets" / "oauth.txt"
    workspace_secret.parent.mkdir()
    workspace_secret.write_text("fixture-secret", encoding="utf-8")
    denied_file = ws / "private.txt"
    denied_file.write_text("fixture-private", encoding="utf-8")
    (work / "secret-alias").symlink_to(workspace_secret)

    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    policy = SandboxPolicy(
        workspace_dir=ws,
        writable_dirs=(work,),
        readable_dirs=(ws,),
        denied_paths=(denied_file,),
        allow_network=True,
        mode="enforce",
    )
    script = f"""
import json
import os
from pathlib import Path
from dataforge_workbench.security.paths import open_artifact_file

ok_path = Path({str(work / 'ok.txt')!r})
ok_path.write_text("allowed_ok", encoding="utf-8")
with open_artifact_file(ok_path) as stream:
    res = {{"work_write": stream.read().decode()}}

try:
    os.close(os.open("/", os.O_RDONLY | os.O_DIRECTORY))
    res["root_listing"] = "ALLOWED_UNEXPECTED"
except PermissionError:
    res["root_listing"] = "DENIED"

try:
    Path({str(blocked_out)!r}).write_text("blocked", encoding="utf-8")
    res["outside_write"] = "ALLOWED_UNEXPECTED"
except PermissionError:
    res["outside_write"] = "DENIED"

try:
    Path({str(secret_file)!r}).read_text(encoding="utf-8")
    res["outside_read"] = "ALLOWED_UNEXPECTED"
except PermissionError:
    res["outside_read"] = "DENIED"

for name, path in {dict(workspace_secret=str(workspace_secret), denied_file=str(denied_file), alias=str(work / 'secret-alias'))!r}.items():
    try:
        Path(path).read_text()
        res[name] = "ALLOWED_UNEXPECTED"
    except PermissionError:
        res[name] = "DENIED"
print(json.dumps(res))
"""
    launch = prepare_sandboxed_command([sys.executable, "-c", script], policy)
    assert launch.status["engine"] == "linux_landlock"
    assert launch.status["enforced"] is False  # Pending until the child preexec hook succeeds.
    assert launch.preexec_fn is not None

    env = sanitized_subprocess_env(os.environ)
    try:
        proc = subprocess.run(
            launch.argv,
            cwd=str(work),
            env=env,
            preexec_fn=launch.preexec_fn,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    finally:
        if launch.cleanup is not None:
            launch.cleanup()

    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["work_write"] == "allowed_ok"
    assert payload["root_listing"] == "DENIED"
    assert payload["outside_write"] == "DENIED"
    assert payload["outside_read"] == "DENIED"
    assert payload["workspace_secret"] == "DENIED"
    assert payload["denied_file"] == "DENIED"
    assert payload["alias"] == "DENIED"
    assert not blocked_out.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only live Credential Manager test")
def test_live_windows_credential_manager_roundtrip() -> None:
    win = WindowsCredentialBackend()
    account = f"ci-win-test-{uuid.uuid4().hex[:12]}"
    try:
        win.set("com.dataforge.desktop", account, "df_win_ci_secret_ok")
        assert win.get("com.dataforge.desktop", account) == "df_win_ci_secret_ok"
    finally:
        win.delete("com.dataforge.desktop", account)
        assert win.get("com.dataforge.desktop", account) is None


@pytest.mark.parametrize("mode", ["file", "file_fallback", " FILE ", " File_Fallback\n"])
def test_secret_backend_file_aliases_match_rust(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("DATAFORGE_SECRET_BACKEND", mode)
    assert isinstance(secrets_mod._select_backend(tmp_path, None), FileFallbackSecretBackend)


def test_linux_keyring_canonical_attributes_legacy_migration_and_delete():
    canonical = ("service", "svc", "username", "user", "target", "default")
    legacy = ("service", "svc", "account", "user")
    entries = {legacy: secrets_mod._encode_payload("日本語\nkey\n")}
    calls = []

    def runner(cmd, **kwargs):
        action = cmd[1]
        attrs = tuple(cmd[4:]) if action == "store" else tuple(cmd[2:])
        calls.append((action, attrs))
        if action == "store":
            assert attrs == (*canonical, "application", "rust-keyring")
            entries[canonical] = kwargs["input"]
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if action == "lookup":
            return subprocess.CompletedProcess(cmd, 0 if attrs in entries else 1, entries.get(attrs, ""), "")
        return subprocess.CompletedProcess(cmd, 0 if entries.pop(attrs, None) is not None else 1, "", "")

    backend = LinuxSecretServiceBackend(secret_tool_bin="secret-tool", runner=runner)
    assert backend.get("svc", "user") == "日本語\nkey\n"
    assert legacy not in entries
    entries[legacy] = "stale"
    assert backend.get("svc", "user") == "日本語\nkey\n"
    assert backend.delete("svc", "user")
    assert not entries
    assert calls[-2:] == [("clear", canonical), ("clear", legacy)]
    assert backend.get("svc", "user") is None


def test_linux_migration_keeps_legacy_when_readback_fails():
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "lookup" and "account" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "legacy", "")
        return subprocess.CompletedProcess(cmd, 0 if cmd[1] == "store" else 1, "", "")

    backend = LinuxSecretServiceBackend(secret_tool_bin="secret-tool", runner=runner)
    with pytest.raises(OSError, match="readback"):
        backend.get("svc", "user")
    assert not any(cmd[1] == "clear" for cmd in calls)


def test_linux_delete_attempts_legacy_even_when_canonical_delete_errors():
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        if "username" in cmd:
            raise OSError("canonical delete failed")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    backend = LinuxSecretServiceBackend(secret_tool_bin="secret-tool", runner=runner)
    with pytest.raises(OSError, match="canonical delete failed"):
        backend.delete("svc", "user")
    assert len(calls) == 2
    assert calls[-1] == ["secret-tool", "clear", "service", "svc", "account", "user"]


def test_windows_delete_attempts_both_targets_on_access_denied(monkeypatch):
    class FakeAdvapi32:
        def __init__(self):
            self.targets = []

        def CredDeleteW(self, target, *args):
            self.targets.append(target)
            return 0

    fake = FakeAdvapi32()
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    backend = WindowsCredentialBackend(advapi32=fake, force_available=True)
    with pytest.raises(OSError, match="CredDeleteW"):
        backend.delete("svc", "user")
    assert fake.targets == ["svc/user", "user.svc"]
