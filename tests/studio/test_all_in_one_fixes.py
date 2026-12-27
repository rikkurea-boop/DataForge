from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest.mock import MagicMock

from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.weights import inspect_weights_artifact


def _write_tiny_safetensors(path: Path, tensor_name: str = "model.layers.0.self_attn.q_proj.lora_A.weight") -> None:
    # 2x2 float32 zeros
    payload = b"\x00" * 16
    header = json.dumps(
        {tensor_name: {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}
    ).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def test_colab_disconnect_cleans_orphan_live_runtimes(tmp_path: Path) -> None:
    svc = StudioService(tmp_path)
    # Simulate no cached local runtime, yet Google Colab API still has 2 live orphan runtimes.
    svc._save_active_runtime(None)
    fake_client = MagicMock()
    svc._colab_client_factory = lambda _tok: fake_client
    svc.token_store.ensure_fresh_access_token = MagicMock(return_value="tok-test")
    svc._colab_backend.release_all_runtimes = MagicMock(
        return_value={
            "runtimes/gpu-orphan": True,
            "runtimes/cpu-orphan": True,
        }
    )

    res = svc.colab_disconnect()

    assert res["disconnected"] is True
    assert res["cleanup_pending"] is False
    assert sorted(res["deleted_orphans"]) == ["cpu-orphan", "gpu-orphan"]
    svc._colab_backend.release_all_runtimes.assert_called_once()


def test_weights_inspect_reads_sibling_seq2seq_adapter_config(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "lora"
    adapter_dir.mkdir()
    weights_path = adapter_dir / "adapter_model.safetensors"
    _write_tiny_safetensors(weights_path)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"task_type": "SEQ_2_SEQ_LM", "peft_type": "LORA", "r": 16}),
        encoding="utf-8",
    )

    report = inspect_weights_artifact(weights_path)

    assert report["architecture_summary"] == "Seq2Seq LoRA Adapter"
    assert isinstance(report["adapter_config"], dict)
    assert report["adapter_config"]["task_type"] == "SEQ_2_SEQ_LM"


def test_colab_download_file_streams_from_active_runtime(tmp_path: Path) -> None:
    svc = StudioService(tmp_path)
    svc._save_active_runtime(
        {
            "runtime_name": "runtimes/r-warm-1",
            "spec_id": "gpu_t4",
            "started_at": "2026-12-26T00:00:00Z",
            "last_used_at": "2026-12-26T00:00:00Z",
            "connection_info": {"url": "https://example.colab.test", "token": "tok"},
        }
    )
    fake_client = MagicMock()
    dest = tmp_path / "downloads" / "adapter.zip"
    fake_client.download_file_to_path.return_value = {
        "path": str(dest),
        "size_bytes": 1234,
        "sha256": "abc123",
    }
    svc._colab_client_factory = lambda _tok: fake_client
    svc.token_store.ensure_fresh_access_token = MagicMock(return_value="tok-test")

    res = svc.colab_download_file(
        remote_path="/content/adapter.zip",
        destination=str(dest),
        timeout_s=180,
    )

    assert res["ok"] is True
    assert res["size_bytes"] == 1234
    assert res["sha256"] == "abc123"
    fake_client.download_file_to_path.assert_called_once()


def test_colab_download_file_rejects_missing_runtime(tmp_path: Path) -> None:
    import pytest
    from dataforge_workbench.studio.models import StudioError

    svc = StudioService(tmp_path)
    svc._save_active_runtime(None)
    with pytest.raises(StudioError) as exc:
        svc.colab_download_file(
            remote_path="/content/adapter.zip",
            destination=str(tmp_path / "adapter.zip"),
        )
    assert exc.value.code == "DF618"


def test_colab_exec_cell_allow_create_false_refuses_blank_vm(tmp_path: Path) -> None:
    import pytest
    from dataforge_workbench.studio.models import StudioError

    svc = StudioService(tmp_path)
    svc._save_active_runtime(None)
    fake_client = MagicMock()
    svc._colab_client_factory = lambda _tok: fake_client
    svc.token_store.ensure_fresh_access_token = MagicMock(return_value="tok-test")

    with pytest.raises(StudioError) as exc:
        svc.colab_exec_cell(
            code="print(1)",
            execution_mode="colab_api",
            runtime_spec="gpu_t4",
            allow_create=False,
        )
    assert exc.value.code == "DF618"
    fake_client.create_runtime.assert_not_called()
