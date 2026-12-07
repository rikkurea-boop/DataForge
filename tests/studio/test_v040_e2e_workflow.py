"""Offline preference training, Colab recovery telemetry, and rubric evaluation over Desktop IPC."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.protocol import parse_request
from dataforge_workbench.studio import colab
from dataforge_workbench.studio.models import ColabFallbackState, StudioError, StudioRunRecord
from dataforge_workbench.studio.service import StudioService, wait_for_active_runs


def test_preference_to_eval_offline(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path.resolve()
    init_workspace(workspace)
    adapter = DesktopAdapter(start_workers=False)
    secret = "ya29.fake-secret"
    original_checkpoint = "/content/drive/MyDrive/checkpoint-1"
    emitted_checkpoint = "/content/drive/MyDrive/checkpoint-12"
    attempts = []
    releases = []
    dataset_uploads = []

    def send(method: str, **payload: str) -> dict:
        request = parse_request(json.dumps({
            "protocol": "dataforge.desktop.v1", "type": "request", "id": str(uuid4()),
            "method": method, "payload": {"workspace": str(workspace), **payload},
        }).encode("utf-8"))
        return adapter.dispatch(request)

    def transport(method, url, headers, body):
        if method == "GET" and url.endswith("/runtimespecs"):
            return 200, {}, json.dumps({
                "runtimeSpecs": [
                    {"spec_id": f"gpu_{gpu}", "eligible": True} for gpu in ("a100", "l4", "t4")
                ],
            }).encode("utf-8")
        if method == "POST" and "/runtimes?" in url:
            gpu = json.loads(body)["runtimeSpec"]["accelerator"]
            attempts.append(gpu)
            if gpu == "A100":
                return 429, {}, f"Quota exhausted for A100 ({secret})".encode()
            return 200, {}, json.dumps({
                "done": True,
                "response": {"name": f"runtime-{gpu}", "connectionInfo": {"url": f"https://{gpu.lower()}.test"}},
            }).encode("utf-8")
        if method == "PUT" and "/api/contents/" in url:
            if url.endswith(".jsonl"):
                dataset_uploads.append((url.rsplit("/", 1)[-1], base64.b64decode(json.loads(body)["content"])))
            return 200, {}, b"{}"
        if method == "POST" and url.endswith("/api/sessions"):
            return 200, {}, b'{"kernel":{"id":"test-kernel"}}'
        if method == "DELETE" and "/runtime-" in url:
            releases.append(url.rsplit("/runtime-", 1)[-1])
            return 200, {}, b"{}"
        raise AssertionError(f"Unexpected mocked Colab request: {method} {url}")

    def execute(base_url, kernel_id, session_id, headers, code, *, timeout_s, on_event):
        assert '"training_objective": "dpo"' in code
        assert '"beta": 0.2' in code
        if urlparse(base_url).hostname == "l4.test":
            assert f'"resume_from_checkpoint": "{original_checkpoint}"' in code
            on_event({"stage": "checkpoint", "checkpoint_path": emitted_checkpoint, "message": secret})
            raise ConnectionError(f"L4 runtime disconnected: {secret}")
        events = []
        if attempts[-2:] == ["L4", "T4"]:
            assert f'"fallback_resume_checkpoint": "{emitted_checkpoint}"' in code
            resumed = {"stage": "checkpoint_resumed", "path": emitted_checkpoint, "message": secret}
            on_event(resumed)
            events.append(resumed)
            loss = 0.25
        else:
            loss = 0.75
        event = {"stage": "training_completed", "train_loss": loss, "train_rows": 1, "message": secret}
        on_event(event)
        events.append(event)
        return {"status": "ok", "events": events}

    monkeypatch.setattr(colab, "_urllib_transport", transport)
    monkeypatch.setattr(colab, "_execute_via_jupyter_ws", execute)
    monkeypatch.setattr(colab.ColabTokenStore, "ensure_fresh_access_token", lambda self, **_: "offline-oauth")

    def train(spec: str) -> dict:
        launch = send(
            "studio.finetune.launch",
            base_model="Qwen/Qwen2.5-0.5B-Instruct", manifest_artifact_id="", epochs="1",
            lora_r="16", learning_rate="0.0002", runtime_spec=spec, execution_mode="colab_api",
            vaccine_vector_id="", training_objective="dpo", preference_source="pairs", pair_trait_filter="status",
            beta="0.2", resume_from_checkpoint=original_checkpoint, colab_gpu_fallback_order='["A100","L4","T4"]',
        )
        assert launch["run"]["status"] == "allocating_gpu"
        assert wait_for_active_runs(workspace=workspace, timeout_s=10)
        return next(run for run in send("studio.runs.list")["runs"] if run["run_id"] == launch["run"]["run_id"])

    try:
        send("studio.colab.configure", allow_gpu_fallback="true", colab_gpu_fallback_order='["T4","L4"]')
        prompt = "Return an approval status in JSON."
        approved = '{"status":"approved"}'
        rejected = "denied"
        pair = send(
            "studio.pairs.add", trait="status", prompt=prompt, positive_response=approved, negative_response=rejected,
        )["pair"]
        report = send("studio.pairs.export_preference", trait="status")
        preference_bytes = Path(report["path"]).read_bytes()
        assert report["valid_count"] == 1
        assert json.loads(preference_bytes) == {
            "prompt": prompt, "chosen": approved, "rejected": rejected, "trait": "status", "pair_id": pair["pair_id"],
        }

        candidate = train("gpu_a100")
        assert candidate["status"] == "completed", candidate["error"]
        assert attempts == ["A100", "L4", "T4"]
        assert releases == ["L4", "T4"]
        assert dataset_uploads == [(Path(candidate["artifacts"]["preference_jsonl_path"]).name, preference_bytes)] * 2
        assert candidate["artifacts"]["preference_sha256"] == report["sha256"]
        run_file = workspace / "studio" / "runs" / f"{candidate['run_id']}.json"
        saved = StudioRunRecord.from_dict(json.loads(run_file.read_text(encoding="utf-8")))
        state = ColabFallbackState.from_dict(saved.config_summary["colab_fallback"])
        assert state.requested_spec == "gpu_a100"
        assert state.active_spec == saved.runtime_spec == "gpu_t4"
        assert state.fallback_order == ("A100", "L4", "T4")
        assert state.attempted_specs == ("gpu_a100", "gpu_l4", "gpu_t4")
        assert state.fallback_triggered and "disconnected" in state.reason
        assert state.last_checkpoint == emitted_checkpoint
        assert state.resumed_checkpoint == saved.artifacts["latest_checkpoint"] == emitted_checkpoint
        assert saved.config_summary["resume_from_checkpoint"] == original_checkpoint
        allocation, disconnect = [event for event in saved.events if event["stage"] == "gpu_fallback"]
        assert "HTTP 429" in allocation["reason"]
        assert allocation["from_spec"] == "gpu_a100" and allocation["to_spec"] == "gpu_l4"
        assert disconnect["from_spec"] == "gpu_l4" and disconnect["to_spec"] == "gpu_t4"
        assert disconnect["resumed_checkpoint"] is None
        assert disconnect["last_checkpoint"] == emitted_checkpoint
        assert "[REDACTED]" in disconnect["reason"]

        baseline = train("gpu_t4")
        assert baseline["status"] == "completed", baseline["error"]
        diff = send(
            "studio.eval.diff_runs", run_ids=json.dumps([baseline["run_id"], candidate["run_id"]]),
            metrics='["train_loss"]',
        )
        assert diff["baseline_run_id"] == baseline["run_id"]
        assert diff["deltas"] == [{
            "metric": "train_loss", "baseline_value": 0.75, "candidate_value": 0.25,
            "delta": -0.5, "pct_delta": pytest.approx(-200 / 3), "direction": "improved",
        }]
        rubric = json.dumps({"rules": [
            {"rule_id": "schema", "kind": "json_schema", "schema": {
                "type": "object", "required": ["status"], "properties": {"status": {"type": "string"}},
            }},
            {"rule_id": "approved", "kind": "contains", "target": "approved"},
        ]})
        result = send(
            "studio.eval.run_rubric", run_id=candidate["run_id"], suite_name="Approval format", rubric=rubric,
            samples=json.dumps([{"prompt": prompt, "output": approved}]),
        )
        assert result["overall_score"] == 100.0 and result["passed_count"] == 1
        assert [rule["rule_id"] for rule in result["samples"][0]["rule_scores"] if rule["passed"]] == ["schema", "approved"]
        assert send("studio.eval.results.list", run_id=candidate["run_id"]) == {"results": [result]}

        send("studio.colab.configure", allow_gpu_fallback="false")
        failed = train("gpu_l4")
        assert failed["status"] == "failed"
        assert "disconnected" in failed["error"] and "[REDACTED]" in failed["error"]
        assert failed["artifacts"]["latest_checkpoint"] == emitted_checkpoint
        assert "[REDACTED]" in failed["events"][0]["message"]
        assert secret not in json.dumps([candidate, baseline, failed, diff, result])
        for persisted in (workspace / "studio" / "runs").glob("*.json"):
            assert secret not in persisted.read_text(encoding="utf-8")
    finally:
        adapter.close()


@pytest.mark.parametrize("explicit_records", [True, False])
def test_preference_launch_exports_dataset_rows(tmp_path: Path, monkeypatch, explicit_records: bool) -> None:
    from dataforge_workbench.datasets import m11
    from dataforge_workbench.studio.pairs import import_sft_pairs_file

    service = StudioService(tmp_path)
    custom_order = ["L4", "T4"]
    service.colab_configure(colab_gpu_fallback_order=custom_order)
    rows = [
        {"input": "Dataset question", "chosen": "Yes", "rejected": "No"},
        {"input": "Missing rejection", "chosen": "Yes"},
    ]
    manifest_id = "unused-manifest"
    if not explicit_records:
        original_export_row = m11._m11_export_row
        def export_row(row):
            base = original_export_row(row)
            extra = (
                {"prompt": "Dataset question", "chosen": "Yes", "rejected": "No"}
                if "Dataset question" in str(base["input"])
                else {"prompt": "Missing rejection", "chosen": "Yes"}
            )
            return {**base, **extra}

        monkeypatch.setattr(m11, "_m11_export_row", export_row)
        source = tmp_path / "source.jsonl"
        source.write_text(
            '{"input":"Dataset question","output":"Yes"}\n'
            '{"input":"Missing rejection","output":"Yes"}\n',
            encoding="utf-8",
        )
        manifest_id = import_sft_pairs_file(tmp_path, source)["manifest_artifact_id"]

    launch = service.finetune_launch(
        base_model="model", training_objective="orpo", execution_mode="notebook_fallback",
        preference_source="pairs" if explicit_records else "dataset", pair_trait_filter="dataset-trait",
        records=rows if explicit_records else None, manifest_artifact_id=manifest_id,
    )
    assert launch["run"]["config_summary"]["preference_source"] == "dataset"
    assert launch["run"]["config_summary"]["colab_gpu_fallback_order"] == custom_order
    assert launch["run"]["config_summary"]["record_count"] == 1
    assert launch["preference_bundle"]["dropped_count"] == 1
    dataset_path = Path(launch["run"]["artifacts"]["preference_jsonl_path"])
    row = json.loads(dataset_path.read_bytes())
    assert (row["prompt"], row["chosen"], row["rejected"], row["trait"]) == ("Dataset question", "Yes", "No", "dataset-trait")

    with pytest.raises(StudioError, match="No valid preference rows") as error:
        service.finetune_launch(base_model="model", training_objective="orpo", records=[])
    assert error.value.code == "DF618"
