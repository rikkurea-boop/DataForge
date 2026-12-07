"""Focused regression tests for Verified Audit Batch 2 fixes."""

from __future__ import annotations

import json
import struct
import wave
import zipfile
from io import BytesIO
from pathlib import Path

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.artifacts.record_ndjson import RecordNDJSONWriter
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.domain.external_job import ExternalJobState
from dataforge_workbench.domain.record import Record
from dataforge_workbench.external import ExternalJobCoordinator
from dataforge_workbench.media import (
    ASRDecodingConfig,
    ASRResult,
    ASRSegment,
    ASRStage,
    FasterWhisperConfig,
    PublishedMediaArtifact,
)
from dataforge_workbench.media.errors import MediaFailure
from dataforge_workbench.pipeline.stage import StageContext
from dataforge_workbench.security.supply_chain import ModelSecurityPolicy, scan_model_artifact
from dataforge_workbench.state import (
    ExternalJobError,
    SQLiteExternalJobRepository,
    SQLiteStateRepository,
    StateError,
)
from dataforge_workbench.studio.colab import ColabApiClient, ColabTokenStore
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.teachers import (
    LocalTeacherAdapter,
    TeacherRequestConfig,
    TeacherRequestStage,
)


def test_commit_stage_and_mark_run_succeeded_enforce_cross_table_guards(tmp_path: Path) -> None:
    """DF-P1-002: disallow committing a stage on a terminal run or finishing a run with active stages."""
    with SQLiteStateRepository(tmp_path / "state.sqlite") as state:
        run_failed = state.create_run("run-failed", "demo-pipe")
        stage_exec = state.begin_stage_execution(
            run_failed.run_id,
            stage_index=0,
            stage_class="DemoStage",
            stage_version="1",
            signature_schema_version="1",
            stage_signature="sig-0",
            input_dependency_hashes=(),
        )
        state.mark_run_failed(run_failed.run_id)
        with pytest.raises(StateError, match="non-running run"):
            state.commit_stage_success(
                stage_exec.stage_execution_id,
                artifacts=(),
                outputs=(),
                cache_enabled=False,
            )

        run_active = state.create_run("run-active", "demo-pipe")
        s0 = state.begin_stage_execution(
            run_active.run_id,
            stage_index=0,
            stage_class="Stage0",
            stage_version="1",
            signature_schema_version="1",
            stage_signature="sig-0",
            input_dependency_hashes=(),
        )
        state.commit_stage_success(
            s0.stage_execution_id,
            artifacts=(),
            outputs=(),
            cache_enabled=False,
        )
        state.begin_stage_execution(
            run_active.run_id,
            stage_index=1,
            stage_class="Stage1",
            stage_version="1",
            signature_schema_version="1",
            stage_signature="sig-1",
            input_dependency_hashes=(),
        )
        with pytest.raises(StateError, match="active stage executions"):
            state.mark_run_succeeded(run_active.run_id, [0])


def test_external_coordinator_rejects_mismatched_job_for_request(tmp_path: Path) -> None:
    """DF-P1-004: coordinator refuses to return a READY ExternalJob from another request."""
    store = LocalArtifactStore(tmp_path / "artifacts")

    def make_req(name: str, rec_id: str, text: str):
        temp = store.put_temp()
        writer = RecordNDJSONWriter(temp)
        writer.write(Record(rec_id, f"asset-{name}", text, (), {}, {}, {}))
        temp.close()
        ref = store.publish_atomic(temp, artifact_id=f"input-{name}")
        art = Artifact(
            artifact_id=ref.artifact_id,
            content_hash=ref.content_hash,
            size_bytes=store.stat(ref).size_bytes,
            media_type="application/x-ndjson",
            schema_id="dataforge.record.ndjson",
            schema_version="1",
            metadata={"record_count": 1},
        )
        from dataforge_workbench.media.models import RecordArtifact

        rec_art = RecordArtifact(f"asset-{name}", art, ref, 1)
        cfg = TeacherRequestConfig("local", "reference-v1", f"prompt-{name}", "1")
        return next(TeacherRequestStage(store, cfg).process([rec_art], StageContext()))

    req_a = make_req("a", "r-a", "alpha")
    req_b = make_req("b", "r-b", "beta")
    with SQLiteStateRepository(tmp_path / "state.sqlite") as state:
        state.register_artifact(req_a.artifact)
        state.register_artifact(req_b.artifact)
        repo = SQLiteExternalJobRepository(state)
        coordinator = ExternalJobCoordinator(repo, store, LocalTeacherAdapter())
        ready_b = coordinator.run_once(req_b)
        assert ready_b.status == ExternalJobState.READY
        with pytest.raises(ExternalJobError) as exc:
            coordinator.run_once(req_a, job=ready_b)
        assert exc.value.diagnostic_code == "DF324"


def test_asr_rejects_timestamps_exceeding_audio_duration(tmp_path: Path) -> None:
    """DF-P2-014: ASR stage rejects segments whose end_ms exceeds WAV duration + 50ms."""
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 16000)  # exactly 1.0s
    wav_bytes_1s = buf.getvalue()

    store = LocalArtifactStore(tmp_path / "artifacts")
    temp = store.put_temp()
    temp.write(wav_bytes_1s)
    temp.close()
    ref = store.publish_atomic(temp, artifact_id="media-audio:1s")
    art = Artifact(
        artifact_id="media-audio:1s",
        content_hash=ref.content_hash,
        size_bytes=len(wav_bytes_1s),
        media_type="audio/wav",
        schema_id="dataforge.media.audio.wav",
        schema_version="1",
        source_asset_id="asset-1",
    )

    class _FakeASR:
        backend_id = "faster-whisper"
        runtime_fingerprint = "asr-runtime:sha256:test"
        model_fingerprint = "asr-model:sha256:test"
        config = FasterWhisperConfig(Path("/tmp/preprovisioned"), "cpu", "int8")

        def __init__(self, segments):
            self._segments = segments

        def transcribe(self, audio_path: Path, *, config: ASRDecodingConfig):
            return ASRResult(iter(self._segments), "en", 0.9)

    bad_stage = ASRStage(store, _FakeASR([ASRSegment(0.2, 1.5, "too long")]))
    with pytest.raises(MediaFailure) as caught:
        list(bad_stage.process([PublishedMediaArtifact("asset-1", art, ref)], StageContext()))
    assert caught.value.code == "DF213"

    ok_stage = ASRStage(store, _FakeASR([ASRSegment(0.2, 0.9, "within bounds")]))
    out = list(ok_stage.process([PublishedMediaArtifact("asset-1", art, ref)], StageContext()))
    assert len(out) == 1 and out[0].record_count == 1


def test_zip_archive_validates_safetensors_member_headers(tmp_path: Path) -> None:
    """P4-SEC-07: ZIP archive inspection validates .safetensors headers and rejects disguised pickles."""
    bad_zip = tmp_path / "disguised.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("model.safetensors", b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00.")

    bad_report = scan_model_artifact(bad_zip, policy=ModelSecurityPolicy(safetensors_only=True))
    bad_codes = {item["code"] for item in bad_report["findings"]}
    assert "DISGUISED_PICKLE_IN_SAFETENSORS" in bad_codes
    assert "NO_SAFETENSORS_IN_ARCHIVE" in bad_codes
    assert bad_report["blocked"] is True

    good_zip = tmp_path / "valid.zip"
    header = json.dumps({"w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
    payload = struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("model.safetensors", payload)

    good_report = scan_model_artifact(good_zip, policy=ModelSecurityPolicy(safetensors_only=True))
    assert good_report["findings"] == []
    assert good_report["blocked"] is False


def test_colab_disconnect_preserves_runtime_on_failure_and_clears_on_success(tmp_path: Path) -> None:
    """P7-M05: suppressed disconnect failures retain active runtime with cleanup_pending=True."""
    ws = tmp_path / "ws"
    ws.mkdir()
    init_workspace(ws)
    ColabTokenStore(ws).save_token(access_token="ya29.test", refresh_token="1//ref")

    should_fail = {"delete": True}

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        if method == "DELETE" and "/runtimes/" in url:
            if should_fail["delete"]:
                return 500, {}, b"server error"
            return 200, {}, b"{}"
        raise AssertionError(f"Unexpected call: {method} {url}")

    svc = StudioService(ws, colab_client_factory=lambda tok: ColabApiClient(tok, transport=transport))
    svc.colab_configure(client_id="cid.apps.googleusercontent.com", execution_mode="colab_api")
    svc._save_active_runtime(
        {
            "runtime_name": "projects/p/locations/us/runtimes/rt-keep-1",
            "spec_id": "gpu_t4",
            "connection_info": {"url": "https://rt-keep-1.prod.colab.dev", "token": "jup-1"},
        }
    )

    res_fail = svc.colab_disconnect(suppress_errors=True)
    assert res_fail["disconnected"] is False
    assert res_fail["cleanup_pending"] is True
    saved_after_fail = svc._load_active_runtime()
    assert saved_after_fail is not None
    assert saved_after_fail["runtime_name"] == "projects/p/locations/us/runtimes/rt-keep-1"
    assert saved_after_fail["cleanup_pending"] is True

    should_fail["delete"] = False
    res_ok = svc.colab_disconnect(suppress_errors=True)
    assert res_ok["disconnected"] is True
    assert res_ok["cleanup_pending"] is False
    assert svc._load_active_runtime() is None


def test_colab_download_requires_valid_content_range_on_206_and_416(tmp_path: Path) -> None:
    """P7-M10: HTTP 206 requires valid Content-Range; HTTP 416 EOF requires matching total bytes."""
    conn = {"url": "https://rt-dl.prod.colab.dev", "token": "proxy-tok"}

    def missing_cr_206(method: str, url: str, headers: dict[str, str], body: bytes | None):
        return 206, {}, b"abc"

    c1 = ColabApiClient("tok", transport=missing_cr_206)
    with pytest.raises(StudioError) as e1:
        c1.download_file_to_path(conn, "content/f.bin", tmp_path / "f1.bin", chunk_size=1024, retry_backoff_s=0.0)
    assert e1.value.code == "DF617"

    def unproven_416(method: str, url: str, headers: dict[str, str], body: bytes | None):
        rng = headers.get("Range", "")
        if rng.startswith("bytes=0-"):
            return 206, {"Content-Range": "bytes 0-1023/*"}, b"x" * 1024
        return 416, {}, b""

    c2 = ColabApiClient("tok", transport=unproven_416)
    with pytest.raises(StudioError) as e2:
        c2.download_file_to_path(conn, "content/f.bin", tmp_path / "f2.bin", chunk_size=1024, retry_backoff_s=0.0)
    assert e2.value.code == "DF617"

    def proven_416(method: str, url: str, headers: dict[str, str], body: bytes | None):
        rng = headers.get("Range", "")
        if rng.startswith("bytes=0-"):
            return 206, {"Content-Range": "bytes 0-1023/*"}, b"y" * 1024
        return 416, {"Content-Range": "bytes */1024"}, b""

    c3 = ColabApiClient("tok", transport=proven_416)
    out = c3.download_file_to_path(conn, "content/f.bin", tmp_path / "f3.bin", chunk_size=1024, retry_backoff_s=0.0)
    assert out["size_bytes"] == 1024
    assert (tmp_path / "f3.bin").read_bytes() == b"y" * 1024
