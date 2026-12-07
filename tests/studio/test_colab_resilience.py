from __future__ import annotations

import ast
import json
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.studio.colab import (
    ColabApiClient,
    _redact_colab_output,
    build_colab_fallback_candidates,
    redact_colab_sensitive_text,
)
from dataforge_workbench.studio.compute import ColabComputeBackend, ComputeLaunchRequest
from dataforge_workbench.studio.finetune import FinetuneJobConfig, render_unsloth_training_script
from dataforge_workbench.studio.finetune_mlx import mlx_objective_support, prepare_mlx_preference_dataset
from dataforge_workbench.studio.local import StudioRunCancelled
from dataforge_workbench.studio.models import ColabConfig, ColabFallbackState, StudioError
from dataforge_workbench.studio.service import StudioService


_SECRETS = (
    "ya29.fake-access", "1//fake-refresh", "fake-bearer", "hf_fake",
    "fake client secret", "fake-query-refresh", "fake-json-access",
)
_SECRET_TEXT = (
    "ya29.fake-access, 1//fake-refresh, Bearer fake-bearer, hf_fake "
    '{"client_secret":"fake client secret","access_token":"fake-json-access"} '
    "?refresh_token=fake-query-refresh"
)
_ROWS = (
    {"prompt": "  câu hỏi ", "chosen": " có ", "rejected": "không", "ignored": True},
    {"prompt": "another", "positive_response": "yes", "negative_response": "no"},
    {"prompt": "same", "chosen": "same", "rejected": " same "},
    {"prompt": "empty", "chosen": "  ", "rejected": "no"},
    {"prompt": None, "chosen": "yes", "rejected": "no"},
)


def _assert_redacted(value: object) -> None:
    text = json.dumps(value)
    assert "[REDACTED" in text
    assert all(secret not in text for secret in _SECRETS)


def _backend(client, config: ColabConfig | None = None) -> ColabComputeBackend:
    return ColabComputeBackend(
        get_config=lambda: config or ColabConfig(),
        token_store=SimpleNamespace(),
        client_factory_getter=lambda: lambda token: client,
    )


def _request(**changes) -> ComputeLaunchRequest:
    return replace(
        ComputeLaunchRequest(
            script="pass",
            runtime_spec="gpu_a100",
            allow_gpu_fallback=True,
            extra={"token": "oauth-fixture"},
        ),
        **changes,
    )


def test_fallback_candidates_honor_eligible_shapes_and_dedupe_tiers():
    eligible = [
        {"spec_id": "gpu_l4", "eligible": False},
        {"key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}, "eligible": True},
        {"spec_id": "gpu_a100_highmem", "eligible": True},
    ]
    assert build_colab_fallback_candidates(
        "gpu_h100", fallback_order=("a100", "L4", "T4", "A100"), eligible_specs=eligible,
    ) == ["gpu_h100", "gpu_a100_highmem", "gpu_t4_highmem"]
    assert build_colab_fallback_candidates("NVIDIA_A100", eligible_specs=[]) == ["gpu_a100"]
    assert build_colab_fallback_candidates("cpu_highmem") == ["cpu_highmem"]


def test_allocation_fallback_tries_custom_order_and_records_state():
    attempts = []
    emitted = []

    def transport(method, url, headers, body):
        if method == "GET" and url.endswith("/runtimespecs"):
            return 200, {}, json.dumps({
                "runtimeSpecs": [
                    {"spec_id": f"gpu_{gpu}", "eligible": True} for gpu in ("a100", "l4", "t4")
                ],
            }).encode()
        if method == "POST" and "/runtimes?" in url:
            gpu = json.loads(body)["runtimeSpec"]["accelerator"]
            attempts.append(gpu)
            if gpu == "A100":
                return 200, {}, json.dumps({
                    "done": True,
                    "error": {"message": _SECRET_TEXT, "details": [{"reason": "NO_RUNTIMES"}]},
                }).encode()
            if gpu == "L4":
                return 429, {}, b""
            return 200, {}, json.dumps({
                "done": True,
                "response": {"name": "runtime-t4", "connectionInfo": {"url": "https://runtime.test"}},
            }).encode()
        if method == "PUT" or method == "DELETE":
            return 200, {}, b"{}"
        if url.endswith("/api/sessions"):
            return 200, {}, b'{"kernel":{"id":"kernel-t4"}}'
        if url.endswith("/execute"):
            return 200, {}, b'{"status":"ok"}'
        pytest.fail(f"Unexpected {method} {url}")

    result = _backend(
        ColabApiClient("oauth-fixture", transport=transport),
        ColabConfig(colab_gpu_fallback_order=("T4", "L4")),
    ).launch(_request(
        colab_gpu_fallback_order=("A100", "L4", "T4"),
        resume_from_checkpoint="/content/drive/checkpoint-5",
        on_event=emitted.append,
    ))

    assert attempts == ["A100", "L4", "T4"]
    state = ColabFallbackState.from_dict(result["fallback_state"])
    assert state.fallback_triggered
    assert state.attempted_specs == ("gpu_a100", "gpu_l4", "gpu_t4")
    assert state.active_spec == result["resolved_runtime_spec"] == "gpu_t4"
    assert state.requested_spec == "gpu_a100"
    assert state.resumed_checkpoint == "/content/drive/checkpoint-5"
    assert "HTTP 429" in state.reason
    assert result["gpu_auto_shutdown"] is True
    assert result["events"] == emitted
    _assert_redacted(emitted[0])


class _InterruptedClient:
    def __init__(self, cancel=None, fail_at="execution", *, confirm_resume=False):
        self.cancel = cancel
        self.fail_at = fail_at
        self.attempts = []
        self.released = []
        self.scripts = []
        self.confirm_resume = confirm_resume

    def create_runtime(self, key, *, fallback_specs=None):
        gpu = key["accelerator"]
        self.attempts.append(gpu)
        if gpu == "A100" and self.fail_at == "allocation":
            if self.cancel:
                self.cancel.set()
            raise StudioError("DF099", f"HTTP 503: {_SECRET_TEXT}")
        return {"name": gpu, "connectionInfo": {"url": "https://runtime.test", "gpu": gpu}}

    def execute_code_on_jupyter(self, info, script, *, job_tag, on_event):
        self.scripts.append(script)
        if info["gpu"] == "A100":
            on_event({"stage": "checkpoint", "path": "/content/drive/checkpoint-7"})
            on_event({
                "stage": "checkpoint",
                "checkpoint_path": "/content/drive/checkpoint-12",
                "error": {"client_secret": "fake client secret", "message": _SECRET_TEXT},
            })
            on_event({"stage": "checkpoint", "checkpoint_path": "../invalid"})
            if self.cancel:
                self.cancel.set()
            raise StudioError("DF099", f"Runtime preempted and disconnected. {_SECRET_TEXT}")
        events = [{"stage": "training_completed"}]
        if self.confirm_resume:
            resumed = {"stage": "checkpoint_resumed", "path": "/content/drive/checkpoint-12"}
            on_event(resumed)
            events.insert(0, resumed)
        return {"events": events, "stdout": "done"}

    def delete_runtime(self, name):
        self.released.append(name)


@pytest.mark.parametrize("confirm_resume", [False, True])
def test_execution_preemption_uses_config_order_and_tracks_latest_valid_checkpoint(confirm_resume):
    client = _InterruptedClient(confirm_resume=confirm_resume)
    emitted = []
    config = FinetuneJobConfig("test-model", "training.jsonl", "test-run", training_objective="dpo")
    script = render_unsloth_training_script(config)
    result = _backend(client, ColabConfig(colab_gpu_fallback_order=("T4", "L4"))).launch(
        _request(script=script, on_event=emitted.append),
    )
    assert client.attempts == client.released == ["A100", "T4"]
    state = ColabFallbackState.from_dict(result["fallback_state"])
    assert state.last_checkpoint == "/content/drive/checkpoint-12"
    assert state.resumed_checkpoint == (state.last_checkpoint if confirm_resume else None)
    assert client.scripts[0] == script
    assignment = next(node for node in ast.parse(client.scripts[1]).body if isinstance(node, ast.Assign)
                      and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "CONFIG")
    retry_config = json.loads(ast.literal_eval(assignment.value.args[0]))
    assert retry_config["fallback_resume_checkpoint"] == state.last_checkpoint
    assert retry_config["resume_from_checkpoint"] is None
    assert state.fallback_order == ("T4", "L4")
    assert state.attempted_specs == ("gpu_a100", "gpu_t4")
    assert "preempted" in state.reason
    fallback = result["events"][0]
    assert fallback["stage"] == "gpu_fallback"
    assert fallback["from_spec"] == "gpu_a100"
    assert fallback["to_spec"] == "gpu_t4"
    assert fallback["resumed_checkpoint"] is None
    assert fallback["last_checkpoint"] == state.last_checkpoint
    assert fallback["reason"] == state.reason
    _assert_redacted(state.reason)
    _assert_redacted(emitted[1])
    _assert_redacted(fallback)


@pytest.mark.parametrize("phase", ["allocation", "execution"])
def test_cancellation_prevents_attempting_another_gpu(phase):
    cancel = threading.Event()
    client = _InterruptedClient(cancel=cancel, fail_at=phase)
    emitted = []
    with pytest.raises(StudioRunCancelled):
        _backend(client).launch(_request(cancel_event=cancel, on_event=emitted.append))
    assert client.attempts == ["A100"]
    assert client.released == (["A100"] if phase == "execution" else [])
    assert all(event["stage"] != "gpu_fallback" for event in emitted)


@pytest.mark.parametrize("phase", ["allocation", "execution"])
def test_terminal_colab_errors_are_redacted(phase):
    client = _InterruptedClient(fail_at=phase)
    with pytest.raises(StudioError) as raised:
        _backend(client).launch(_request(allow_gpu_fallback=False))
    _assert_redacted(raised.value.message)
    assert raised.value.code == "DF099"
    assert client.attempts == ["A100"]
    if phase == "allocation":
        assert "Enable Auto GPU fallback" in raised.value.message


def test_redactor_handles_oauth_fields_and_token_prefixes():
    redacted = redact_colab_sensitive_text(_SECRET_TEXT)
    _assert_redacted(redacted)
    assert redact_colab_sensitive_text(redacted) == redacted
    reason = redact_colab_sensitive_text(
        'client_secret=fake-query-secret&reason=NO_RUNTIMES '
        + json.dumps({"message": json.dumps({"access_token": "fake escaped secret"})})
    )
    assert "NO_RUNTIMES" in reason
    assert "fake-query-secret" not in reason
    assert "fake escaped secret" not in reason


def test_redaction_preserves_model_json_and_removes_private_keys_and_basic_auth():
    model_output = '{"token":4,"text":"Basic arithmetic"}'
    secret_fields = {key: "secret-value" for key in (
        "client_secret", "access_token", "refresh_token", "api_key", "password", "authorization",
        "x-colab-runtime-proxy-token", "hf_token",
    )}
    private_key = "-----BEGIN OPENSSH PRIVATE KEY-----\nprivate-key-fixture\n-----END OPENSSH PRIVATE KEY-----"
    basic_auth = "Authorization: Basic dXNlcjpwYXNz"
    value = _redact_colab_output({"result": model_output, "token": 4, "secrets": secret_fields,
                                 "log": f"{private_key}\n{basic_auth}"})
    assert value["result"] == model_output
    assert value["token"] == 4
    assert value["secrets"] == dict.fromkeys(secret_fields, "[REDACTED]")
    assert value["log"] == "[REDACTED]\nAuthorization: [REDACTED]"
    assert redact_colab_sensitive_text('{"hf_token":"opaque-credential"}') == '{"hf_token":"[REDACTED]"}'


@pytest.mark.parametrize("mode,flag", [("local", "local_compute"), ("ssh_remote", "ssh_remote")])
def test_sync_training_failure_records_safe_events_and_checkpoint(tmp_path, monkeypatch, mode, flag):
    service = StudioService(tmp_path)

    def fail(**kwargs):
        event = kwargs["on_event"]
        event({"stage": "checkpoint", "path": "checkpoint/1", "output": '{"token":4}', "log": _SECRET_TEXT})
        event({"stage": "checkpoint", "path": "../not-a-checkpoint"})
        event({"stage": "checkpoint", "path": "[REDACTED]"})
        event({"stage": "checkpoint", "path": "checkpoint/hf_fake"})
        raise RuntimeError(f"Backend failed: {_SECRET_TEXT}")

    monkeypatch.setattr(service, "_launch_compute", fail)
    with pytest.raises(RuntimeError, match="Backend failed"):
        service.finetune_launch(base_model="test-model", records=[{"input": "Q", "output": "A"}],
                                execution_mode=mode, async_mode=False)
    [path] = service.runs_dir.glob("*.json")
    run = json.loads(path.read_bytes())
    assert run["status"] == "failed" and run["config_summary"][flag] is True
    assert run["artifacts"]["latest_checkpoint"] == "checkpoint/1"
    assert run["events"][0]["output"] == '{"token":4}'
    _assert_redacted(run)


def test_prepare_mlx_preference_dataset_filters_and_normalizes(tmp_path: Path):
    result = prepare_mlx_preference_dataset(_ROWS, tmp_path / "mlx" / "data")
    assert result["valid_count"] == 2
    assert result["dropped_count"] == 3
    path = Path(result["path"])
    assert path.parent == tmp_path / "mlx" / "data"
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
        {"prompt": "câu hỏi", "chosen": "có", "rejected": "không"},
        {"prompt": "another", "chosen": "yes", "rejected": "no"},
    ]
    with pytest.raises(StudioError, match="No valid preference rows"):
        prepare_mlx_preference_dataset(_ROWS[2:], tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


def test_prepare_mlx_preference_dataset_rejects_unsafe_paths(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "target.jsonl"
    victim.write_text("original", encoding="utf-8")
    (tmp_path / "preference.jsonl").symlink_to(victim)
    linked_dir = tmp_path / "link"
    linked_dir.symlink_to(outside, target_is_directory=True)
    for target in (tmp_path, linked_dir / "nested", tmp_path / ".." / "escape"):
        with pytest.raises(StudioError) as raised:
            prepare_mlx_preference_dataset(_ROWS, target)
        assert raised.value.code == "DF618"
    assert victim.read_text(encoding="utf-8") == "original"
    assert not (outside / "nested").exists()


@pytest.mark.parametrize("objective", ["dpo", "orpo"])
def test_mlx_reports_and_explicitly_rejects_preference_training(objective):
    assert mlx_objective_support("sft")["supported"] is True
    capability = mlx_objective_support(objective)
    assert capability["supported"] is False
    assert capability["fallback_modes"] == ["local", "colab_api"]
    config = FinetuneJobConfig("Qwen/Qwen3-0.6B", "prefs.jsonl", "test", training_objective=objective)
    with pytest.raises(StudioError) as raised:
        render_unsloth_training_script(config, execution_mode="local_mlx")
    assert raised.value.code == "DF618"
    assert raised.value.message == capability["reason"] == (
        "Apple Silicon local_mlx backend currently supports SFT LoRA only; "
        "switch to local (PyTorch/TRL) or Google Colab for DPO/ORPO training."
    )
