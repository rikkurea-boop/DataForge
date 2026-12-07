import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.studio import StudioError, StudioService
from dataforge_workbench.studio.colab import ColabExecutionNotStartedError
from dataforge_workbench.studio.models import utc_now_iso


def _service_with_pairs(tmp_path):
    service = StudioService(tmp_path)
    service.pairs_add(trait="concise", prompt="Q", positive_response="A", negative_response="Long A")
    return service


def test_same_second_studio_invocations_have_distinct_run_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("dataforge_workbench.studio.service.utc_now_iso", lambda: "2026-12-03T00:00:00Z")
    service = _service_with_pairs(tmp_path)
    first = service.finetune_launch(base_model="Qwen/Qwen2.5-0.5B-Instruct", records=[{"input": "Q", "output": "A"}])
    second = service.finetune_launch(base_model="Qwen/Qwen2.5-0.5B-Instruct", records=[{"input": "Q", "output": "A"}])
    assert first["run"]["run_id"] != second["run"]["run_id"]
    assert first["run"]["artifacts"]["script_path"] != second["run"]["artifacts"]["script_path"]
    prep1 = service.steering_extract(base_model="Qwen/Qwen2.5-0.5B-Instruct", trait="concise")
    prep2 = service.steering_extract(base_model="Qwen/Qwen2.5-0.5B-Instruct", trait="concise")
    assert prep1["run"]["run_id"] != prep2["run"]["run_id"]
    assert prep1["vector"]["vector_id"] == prep2["vector"]["vector_id"]
    assert prep1["vector"]["vector_path"] != prep2["vector"]["vector_path"]
    compare1 = service.steering_compare(vector_id=prep1["vector"]["vector_id"], prompt="Q")
    compare2 = service.steering_compare(vector_id=prep1["vector"]["vector_id"], prompt="Q")
    assert compare1["run"]["run_id"] != compare2["run"]["run_id"]


def test_same_second_vector_edits_do_not_overwrite_previous_output(tmp_path, monkeypatch):
    monkeypatch.setattr("dataforge_workbench.studio.service_weights.utc_now_iso", lambda: "2026-12-03T00:00:00Z")
    service = _service_with_pairs(tmp_path)
    monkeypatch.setattr(service, "_launch_compute", lambda **kwargs: {
        "events": [{"stage": "steering_extracted", "layer_index": 2, "vector_dim": 2, "vector": [1.0, 2.0]}]
    })
    original = service.steering_extract(base_model="Qwen/Qwen2.5-0.5B-Instruct", trait="concise", execution_mode="local")
    first = service.vector_edit(vector_id=original["vector"]["vector_id"], scale=2.0)
    second = service.vector_edit(vector_id=original["vector"]["vector_id"], scale=3.0)
    assert first["vector"]["vector_id"] != second["vector"]["vector_id"]
    assert first["vector"]["vector_path"] != second["vector"]["vector_path"]


def test_same_second_weight_operations_have_distinct_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr("dataforge_workbench.studio.service_weights.utc_now_iso", lambda: "2026-12-03T00:00:00Z")
    source = tmp_path / "model.safetensors"
    header = json.dumps({"model.layers.0.mlp.down_proj.weight": {
        "dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16],
    }}).encode()
    source.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<4f", 1, 2, 3, 4))
    service = StudioService(tmp_path / "workspace")
    first = service.weights_edit(artifact_path=str(source), output_name="same", global_scale=2.0)
    second = service.weights_edit(artifact_path=str(source), output_name="same", global_scale=3.0)
    assert first["run"]["run_id"] != second["run"]["run_id"]
    assert first["run"]["artifacts"]["edited_weights_path"] != second["run"]["artifacts"]["edited_weights_path"]
    baked1 = service.weights_stream_bake(source_path=str(source), mode="layer_scale", output_name="same", layer_scale=2.0)
    baked2 = service.weights_stream_bake(source_path=str(source), mode="layer_scale", output_name="same", layer_scale=3.0)
    assert baked1["run"]["run_id"] != baked2["run"]["run_id"]
    assert baked1["output_dir"] != baked2["output_dir"]


@pytest.mark.parametrize("replacement", [None, [], [float("nan"), 1.0]])
def test_pending_or_invalid_extraction_preserves_completed_vector(tmp_path, monkeypatch, replacement):
    service = _service_with_pairs(tmp_path)
    values = [0.5, -0.5]

    def execute(**kwargs):
        return {"events": [{"stage": "steering_extracted", "layer_index": 2, "vector_dim": 2, "vector": values}]}

    monkeypatch.setattr(service, "_launch_compute", execute)
    completed = service.steering_extract(
        base_model="Qwen/Qwen2.5-0.5B-Instruct", trait="concise", execution_mode="local",
    )
    weights = Path(completed["vector"]["vector_path"])
    metadata = service.vectors_dir / f'{completed["vector"]["vector_id"]}.json'
    before = (weights.read_bytes(), metadata.read_bytes())
    if replacement is None:
        pending = service.steering_extract(
            base_model="Qwen/Qwen2.5-0.5B-Instruct", trait="concise", execution_mode="notebook_fallback",
        )
        assert Path(pending["vector"]["vector_path"]).parent == service.vectors_dir / "pending"
        assert pending["run"]["status"] == "ready_for_colab_notebook"
    else:
        values = replacement
        with pytest.raises(StudioError, match="dense weights"):
            service.steering_extract(
                base_model="Qwen/Qwen2.5-0.5B-Instruct", trait="concise", execution_mode="local",
            )
    assert (weights.read_bytes(), metadata.read_bytes()) == before


@pytest.mark.parametrize("failure", ["uncertain", "kernel_error", "not_started"])
def test_scratchpad_retries_only_when_execution_did_not_start(tmp_path, failure):
    calls = []

    def execute(*args, **kwargs):
        calls.append("execute")
        if calls.count("execute") == 1:
            if failure == "uncertain":
                raise StudioError("DF099", "Response lost after side effect")
            if failure == "not_started":
                raise ColabExecutionNotStartedError("DF099", "Session setup failed")
            return {"status": "error", "error": "ValueError: fixture", "stdout": "side effect happened"}
        return {"status": "ok", "stdout": "ok"}

    def create(*args, **kwargs):
        calls.append("create")
        return {"name": "projects/p/locations/l/runtimes/new", "connectionInfo": {"url": "https://new.example"}}

    client = SimpleNamespace(execute_code_on_jupyter=execute, create_runtime=create, delete_runtime=lambda *a: calls.append("delete"))
    service = StudioService(tmp_path, colab_client_factory=lambda token: client)
    service.token_store.save_token(access_token="fixture-token")
    service.colab_configure(execution_mode="colab_api")
    now = utc_now_iso()
    service._save_active_runtime({
        "runtime_name": "projects/p/locations/l/runtimes/existing", "spec_id": "gpu_t4",
        "connection_info": {"url": "https://runtime.example"}, "started_at": now, "last_used_at": now,
    })
    if failure == "uncertain":
        with pytest.raises(StudioError, match="Response lost"):
            service._exec_scratchpad_colab(cfg=service.get_config(), code="side_effect()", spec_id="gpu_t4")
        assert calls == ["execute"]
    else:
        result = service._exec_scratchpad_colab(cfg=service.get_config(), code="side_effect()", spec_id="gpu_t4")
        assert result["ok"] is (failure == "not_started")
        assert calls.count("execute") == (2 if failure == "not_started" else 1)
        assert calls.count("create") == (1 if failure == "not_started" else 0)
