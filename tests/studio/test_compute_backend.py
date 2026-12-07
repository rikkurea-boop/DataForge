"""Unit tests for the unified ComputeBackend interface, telemetry contract, and light splits."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from dataforge_workbench import studio as studio_pkg
from dataforge_workbench.studio import (
    EXPORT_STREAM_DOWNLOAD_CAP_BYTES,
    ColabComputeBackend,
    ComputeBackend,
    ComputeBackendRegistry,
    ComputeLaunchRequest,
    ComputeRunHandle,
    LocalComputeBackend,
    LocalMlxComputeBackend,
    StudioError,
    StudioRunRecord,
    StudioService,
    consume_dataforge_event_lines,
    extract_emitted_artifact_targets,
    format_dataforge_event,
    parse_dataforge_events,
)
from dataforge_workbench.studio import (
    colab as colab_mod,
)
from dataforge_workbench.studio import (
    finetune as finetune_mod,
)
from dataforge_workbench.studio import (
    service as service_mod,
)
from dataforge_workbench.studio import (
    weights as weights_mod,
)
from dataforge_workbench.studio.models import utc_now_iso


class _CustomBackend:
    name = "custom_remote"

    def __init__(self) -> None:
        self.launched: list[ComputeLaunchRequest] = []
        self.cancelled_handles: list[ComputeRunHandle] = []

    def probe(self) -> dict[str, Any]:
        return {"backend": self.name, "ready": True}

    def launch(self, request: ComputeLaunchRequest) -> dict[str, Any]:
        self.launched.append(request)
        return {"events": [{"stage": "training_completed"}], "resolved_runtime_spec": self.name}

    def cancel(self, handle: ComputeRunHandle) -> bool:
        handle.cancel_event.set()
        if handle.cancel_callback is not None:
            handle.cancel_callback()
        self.cancelled_handles.append(handle)
        return True


def test_compute_backend_protocol_and_registry(tmp_path: Path) -> None:
    svc = StudioService(tmp_path)
    assert svc.compute_backends.modes() == ("local", "local_mlx", "colab_api", "ssh_remote")
    assert isinstance(svc.compute_backends.get("local"), ComputeBackend)
    assert isinstance(svc.compute_backends.get("local_mlx"), ComputeBackend)
    assert isinstance(svc.compute_backends.get("colab_api"), ComputeBackend)
    assert isinstance(svc.compute_backends.get("local"), LocalComputeBackend)
    assert isinstance(svc.compute_backends.get("local_mlx"), LocalMlxComputeBackend)
    assert isinstance(svc.compute_backends.get("colab_api"), ColabComputeBackend)
    assert svc.compute_backends.get("local_mlx").probe()["backend"] == "local_mlx"
    mlx_cancel_handle = ComputeRunHandle(run_id="mlx-cancel", backend_name="local_mlx")
    assert svc.compute_backends.get("local_mlx").cancel(mlx_cancel_handle) is True
    assert mlx_cancel_handle.cancel_event.is_set()

    custom = _CustomBackend()
    assert isinstance(custom, ComputeBackend)
    svc.register_compute_backend(custom)
    assert svc.compute_backends.has("custom_remote")
    assert svc.compute_backends.get("custom_remote").probe()["ready"] is True

    registry = ComputeBackendRegistry()
    try:
        registry.get("missing")
    except StudioError as exc:
        assert exc.code == "DF618"
    else:
        raise AssertionError("Expected StudioError for missing backend")


def test_dataforge_event_telemetry_and_target_extraction() -> None:
    line1 = format_dataforge_event("train_begin", total_steps=10)
    line2 = format_dataforge_event("train_step", step=5, loss=0.42)
    assert line1.startswith(studio_pkg.DATAFORGE_EVENT_PREFIX)

    combined = f"{line1}\n{line2}"
    half = len(combined) // 2
    buf, ev1 = consume_dataforge_event_lines("", combined[:half])
    assert len(ev1) == 1
    assert ev1[0]["stage"] == "train_begin"

    rem, ev2 = consume_dataforge_event_lines(buf, combined[half:], flush=True)
    assert rem == ""
    assert len(ev2) == 1
    assert ev2[0]["step"] == 5
    assert parse_dataforge_events(combined) == [ev1[0], ev2[0]]

    events = [
        {
            "stage": "training_completed",
            "adapter_zip_path": "/remote/out_adapter.zip",
            "summary_path": "/remote/training_summary.json",
        },
        {
            "stage": "steering_extracted",
            "vector_json_path": "/remote/vec.json",
        },
        {
            "stage": "model_exported",
            "modelfile_path": "/remote/model.Modelfile",
            "artifact_path": "/remote/big.gguf",
            "size_bytes": 600 * 1024 * 1024,
        },
    ]
    targets_capped, meta_capped = extract_emitted_artifact_targets(
        events,
        max_direct_bytes=512 * 1024 * 1024,
    )
    assert ("exported_model_path", "/remote/big.gguf") not in targets_capped
    assert meta_capped["download_skipped_reason"] == "artifact_exceeds_512mib_direct_download_cap"
    assert meta_capped["remote_artifact_path"] == "/remote/big.gguf"

    targets_uncapped, meta_uncapped = extract_emitted_artifact_targets(events, max_direct_bytes=None)
    assert ("exported_model_path", "/remote/big.gguf") in targets_uncapped
    assert "download_skipped_reason" not in meta_uncapped

    events_with_sha = [
        events[0],
        events[1],
        {
            "stage": "model_exported",
            "modelfile_path": "/remote/model.Modelfile",
            "artifact_path": "/remote/big.gguf",
            "size_bytes": 600 * 1024 * 1024,
            "sha256": "sha256:" + ("AB" * 32),
        },
    ]
    targets_stream, meta_stream = extract_emitted_artifact_targets(
        events_with_sha,
        max_stream_bytes=EXPORT_STREAM_DOWNLOAD_CAP_BYTES,
    )
    assert ("exported_model_path", "/remote/big.gguf") in targets_stream
    assert "download_skipped_reason" not in meta_stream
    assert meta_stream["artifact_metadata"]["exported_model_path"]["sha256"] == "ab" * 32

    events_huge = [
        {
            "stage": "model_exported",
            "artifact_path": "/remote/giant.gguf",
            "size_bytes": 5 * 1024 * 1024 * 1024,
        }
    ]
    targets_huge, meta_huge = extract_emitted_artifact_targets(
        events_huge,
        max_stream_bytes=EXPORT_STREAM_DOWNLOAD_CAP_BYTES,
    )
    assert ("exported_model_path", "/remote/giant.gguf") not in targets_huge
    assert meta_huge["download_skipped_reason"] == "artifact_exceeds_stream_download_cap"
    assert meta_huge["large_artifact_guidance"]["recommended_channels"] == ["google_drive", "huggingface_hub"]


def test_colab_probe_offline_and_local_cancel(tmp_path: Path, monkeypatch: Any) -> None:
    def _no_network(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("probe() must remain strictly offline")

    monkeypatch.setattr("urllib.request.urlopen", _no_network)
    svc = StudioService(tmp_path)
    colab_probe = svc.compute_backends.get("colab_api").probe()
    assert colab_probe["backend"] == "colab_api"
    assert colab_probe["specs_count"] > 0
    assert isinstance(colab_probe["token"], dict)

    cb_called = threading.Event()
    handle = ComputeRunHandle(
        run_id="run-local-cancel",
        backend_name="local",
        cancel_callback=cb_called.set,
    )
    ok = svc.compute_backends.get("local").cancel(handle)
    assert ok is True
    assert handle.cancel_event.is_set()
    assert cb_called.is_set()


def test_cancel_run_dispatches_to_registered_backend(tmp_path: Path) -> None:
    svc = StudioService(tmp_path)
    custom = _CustomBackend()
    svc.register_compute_backend(custom)

    run_id = "ft-custom-cancel-01"
    now = utc_now_iso()
    svc._save_run(
        StudioRunRecord(
            run_id=run_id,
            kind="finetune",
            status="running_training",
            execution_mode="local",
            base_model="Qwen/Qwen3-0.6B",
            runtime_spec="custom_remote",
            created_at=now,
            updated_at=now,
        )
    )
    run_key = (str(tmp_path.resolve()), run_id)
    handle = ComputeRunHandle(run_id=run_id, backend_name="custom_remote")
    with service_mod._ACTIVE_RUN_LOCK:
        service_mod._ACTIVE_RUN_HANDLES[run_key] = handle
    try:
        cancelled = svc.cancel_run(run_id=run_id)
        assert cancelled["already_terminal"] is False
        assert cancelled["run"]["status"] == "cancelled"
        assert handle.cancel_event.is_set()
        assert custom.cancelled_handles == [handle]
    finally:
        with service_mod._ACTIVE_RUN_LOCK:
            service_mod._ACTIVE_RUN_HANDLES.pop(run_key, None)


def test_split_module_reexports_and_numpy_patch_compatibility(tmp_path: Path, monkeypatch: Any) -> None:
    for attr in (
        "_render_colab_runtime_prelude",
        "_render_layer_and_dtype_helpers",
        "_render_train_telemetry_callback",
        "_render_lisa_callback_helper",
        "build_ipynb_notebook",
        "render_adapter_compare_script",
        "render_model_export_script",
        "render_unsloth_training_script",
        "write_adapter_compare_notebook",
        "write_model_export_notebook",
        "write_unsloth_notebook",
    ):
        assert hasattr(finetune_mod, attr), f"Missing re-export on finetune: {attr}"

    for attr in (
        "_bf16_u16_to_float",
        "_float_to_bf16_u16",
        "_parse_safetensors_header",
        "_LOCAL_NUMPY_STREAM_WORKER",
        "_try_import_numpy",
        "inspect_checkpoint_directory",
        "inspect_weights_artifact",
        "parse_tensor_location",
        "stream_bake_checkpoint_weights",
    ):
        assert hasattr(weights_mod, attr), f"Missing re-export on weights: {attr}"

    assert hasattr(colab_mod, "parse_dataforge_events")
    assert hasattr(colab_mod, "consume_dataforge_event_lines")

    called_patch = False

    def _fake_no_numpy() -> None:
        nonlocal called_patch
        called_patch = True

    monkeypatch.setattr(weights_mod, "_try_import_numpy", _fake_no_numpy)
    # Build minimal valid single-shard checkpoint and ensure patched _try_import_numpy is consulted.
    import json
    import struct

    tensor_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    header_json = json.dumps(
        {
            "model.layers.0.mlp.down_proj.weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, len(tensor_bytes)],
            }
        }
    ).encode("utf-8")
    pad = (8 - (len(header_json) % 8)) % 8
    header_json += b" " * pad
    src_file = tmp_path / "src_ckpt" / "model.safetensors"
    src_file.parent.mkdir(parents=True, exist_ok=True)
    src_file.write_bytes(struct.pack("<Q", len(header_json)) + header_json + tensor_bytes)

    out_dir = tmp_path / "baked_out"
    res = weights_mod.stream_bake_checkpoint_weights(
        source_path=src_file.parent,
        output_dir=out_dir,
        mode="layer_scale",
        layer_scale=0.5,
    )
    assert called_patch is True
    assert res["used_numpy_fastpath"] is False


def test_telemetry_history_retains_latest_results_with_bounded_progress():
    from dataforge_workbench.studio.telemetry import MAX_LIVE_TELEMETRY_EVENTS, append_telemetry_event

    events = []
    for index in range(1000):
        append_telemetry_event(events, {"stage": "model_exported", "artifact_path": f"model-{index}"})
        append_telemetry_event(events, {"stage": "train_step", "step": index})
    assert len(events) == MAX_LIVE_TELEMETRY_EVENTS + 1
    assert next(item for item in events if item["stage"] == "model_exported")["artifact_path"] == "model-999"
    assert events[-1]["step"] == 999
