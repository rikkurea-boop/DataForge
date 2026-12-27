"""DF-107 reproducibility and offline fixture-based smoke tests.

All tests operate on clean temporary copies without network access, GPU,
``faster_whisper``, or private datasets. Repository fixtures are never mutated.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import os
import socketserver
import sqlite3
import subprocess
import sys
import threading
import urllib.request
import wave
from io import BytesIO
from pathlib import Path

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.artifacts.record_ndjson import iter_record_ndjson
from dataforge_workbench.cli import main as cli_main
from dataforge_workbench.connectors import ConnectionConfig, LocalIndexer
from dataforge_workbench.documents import DocumentParseStage
from dataforge_workbench.documents.errors import DocumentStageError
from dataforge_workbench.documents.models import DocumentSourceInput
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.domain.asset import SourceAsset
from dataforge_workbench.impact.paired_stats import mcnemar_exact_test
from dataforge_workbench.media import (
    ASRDecodingConfig,
    ASRResult,
    ASRSegment,
    ASRStage,
    AudioExtractStage,
    FasterWhisperConfig,
    FFmpegConfig,
    MediaSourceInput,
    PublishedMediaArtifact,
    model_fingerprint,
)
from dataforge_workbench.media.errors import MediaFailure
from dataforge_workbench.media.ffmpeg import validate_wav
from dataforge_workbench.pipeline.stage import StageContext
from dataforge_workbench.research_map import (
    ResearchMapStore,
    m2n2_example,
    no_code_example,
    simulate_m2n2,
)
from dataforge_workbench.sources import SourceIngestionService
from dataforge_workbench.state import (
    MigrationError,
    SQLiteSourceStateRepository,
    SQLiteStateRepository,
)
from dataforge_workbench.studio import huggingface as hf_module
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.subtitles import SubtitleImportStage
from dataforge_workbench.subtitles.errors import SubtitleFailure
from dataforge_workbench.subtitles.models import SubtitleSourceInput

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SUBTITLE_FIXTURES = ROOT / "tests" / "subtitles" / "fixtures"
CASE_STUDIES = ROOT / "examples" / "case_studies"
_PINNED_SHA = "a" * 40


def _load_pillar_a_module():
    path = ROOT / "examples" / "reproduce_pillar_a_stats.py"
    spec = importlib.util.spec_from_file_location("reproduce_pillar_a_stats", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _publish_bytes(
    store: LocalArtifactStore,
    artifact_id: str,
    payload: bytes,
    *,
    media_type: str = "application/octet-stream",
    schema_id: str | None = None,
    schema_version: str | None = None,
    source_asset_id: str = "asset-smoke",
):
    temp = store.put_temp()
    temp.write(payload)
    temp.close()
    ref = store.publish_atomic(temp, artifact_id=artifact_id)
    artifact = Artifact(
        artifact_id=artifact_id,
        content_hash=ref.content_hash,
        size_bytes=len(payload),
        media_type=media_type,
        schema_id=schema_id,
        schema_version=schema_version,
        source_asset_id=source_asset_id,
    )
    return artifact, ref


def _wav_bytes(*, seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * int(sample_rate * seconds))
    return buf.getvalue()


class _MinimalASRBackend:
    backend_id = "faster-whisper"
    runtime_fingerprint = "asr-runtime:sha256:smoke"
    model_fingerprint = "asr-model:sha256:smoke"
    config = FasterWhisperConfig(Path("/tmp/smoke-model"), "cpu", "int8")

    def transcribe(self, audio_path: Path, *, config: ASRDecodingConfig) -> ASRResult:
        del config
        assert audio_path.is_file()
        return ASRResult(
            iter([ASRSegment(0.0, 1.0, "Xin chào smoke fixture")]),
            "vi",
            0.99,
        )


def test_pillar_a_aggregate_reproduction_and_chrf_discrepancy() -> None:
    module = _load_pillar_a_module()
    report = module.compute_report()

    assert report["data_kind"] == "published_aggregate_summary"
    assert report["raw_per_item_outputs_available"] is False
    assert report["tsv_vs_sql_specialist_margin"] == {
        "sql_em_diff_pp": 0.5,
        "sql_em_diff_items": 1.0,
    }

    by_pair = {
        (row["candidate"], row["baseline"]): row for row in report["comparisons"]
    }
    tsv_avg = by_pair[("M3_DataForge_TSV_Surgery", "M1_LLaMAFactory_LinearAvg")]
    assert tsv_avg["computed_mcnemar_p_6dp"] == 0.003327
    assert mcnemar_exact_test(24, 7)["p_value"] == pytest.approx(0.003327, abs=5e-7)
    assert tsv_avg["sql_em_diff_pp"] == 8.5
    assert tsv_avg["sql_em_diff_items"] == 17.0
    assert tsv_avg["net_sql_items_from_discordant"] == 17
    assert tsv_avg["ja_chrf_table_diff"] == 0.414
    assert tsv_avg["reported_ja_chrf_delta"] == 0.248
    assert tsv_avg["ja_chrf_discrepancy"] == -0.166
    assert tsv_avg["ja_chrf_ci95_spans_zero"] is True

    tsv_sum = by_pair[("M3_DataForge_TSV_Surgery", "M1b_LLaMAFactory_LinearSum")]
    assert tsv_sum["computed_mcnemar_p_6dp"] == 0.012726
    assert tsv_sum["ja_chrf_table_diff"] == 1.027
    assert tsv_sum["reported_ja_chrf_delta"] == 0.842
    assert tsv_sum["ja_chrf_ci95_spans_zero"] is True

    ties_avg = by_pair[("M3b_DataForge_TIES_Surgery", "M1_LLaMAFactory_LinearAvg")]
    assert ties_avg["computed_mcnemar_p_6dp"] == 0.118469
    assert ties_avg["ja_chrf_ci95_spans_zero"] is True

    ties_sum = by_pair[("M3b_DataForge_TIES_Surgery", "M1b_LLaMAFactory_LinearSum")]
    assert ties_sum["computed_mcnemar_p_6dp"] == 1.0
    assert ties_sum["ja_chrf_ci95_spans_zero"] is True

    for check in report["anchor_dppl_cross_check"].values():
        assert abs(check["diff_pp"]) <= 0.01


def test_document_ingest_malformed_text_duplicates_and_safe_retry(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "docs"
    src_dir.mkdir()
    good_bytes = (FIXTURES / "s4_documents" / "simple.txt").read_bytes()
    bad_pdf_bytes = (FIXTURES / "s4_documents" / "malformed.pdf").read_bytes()

    (src_dir / "a_good.txt").write_bytes(good_bytes)
    (src_dir / "b_duplicate.txt").write_bytes(good_bytes)
    (src_dir / "c_bad_utf8.txt").write_bytes(b"\xff\xfe\xfa\x00invalid utf-8")
    (src_dir / "d_malformed.pdf").write_bytes(bad_pdf_bytes)

    store = LocalArtifactStore(tmp_path / "artifacts")
    conn = ConnectionConfig(kind="local", endpoint=str(src_dir))
    with SQLiteSourceStateRepository(tmp_path / "state.sqlite") as state:
        service = SourceIngestionService(state=state, store=store)
        descriptors = list(LocalIndexer().index(conn))
        assert len(descriptors) == 4
        by_key = {
            desc.metadata["provider_item_key"]: service.ingest_descriptor(desc, conn)
            for desc in descriptors
        }

        # Byte-identical duplicate shares content digest (content-addressed storage),
        # while retaining distinct per-source artifact IDs.
        assert (
            by_key["a_good.txt"].materialized.artifact.content_hash
            == by_key["b_duplicate.txt"].materialized.artifact.content_hash
        )
        assert (
            by_key["a_good.txt"].materialized.artifact.artifact_id
            != by_key["b_duplicate.txt"].materialized.artifact.artifact_id
        )

        # Safe retry reuses every already-ingested record without duplicating history.
        second_pass = service.ingest(conn)
        assert all(item.reused for item in second_pass)
        assert len(state.source_materialization_rows()) == len(descriptors)

        stage = DocumentParseStage(store)

        def parse_item(name: str):
            res = by_key[name]
            source = DocumentSourceInput(
                res.materialized.asset,
                state.get_artifact(res.materialized.artifact.artifact_id),
                res.materialized.artifact,
            )
            return next(stage.process([source], StageContext()))

        # Valid document parses cleanly.
        parsed_good = parse_item("a_good.txt")
        assert parsed_good.record_count > 0

        # Malformed UTF-8 and malformed PDF fail cleanly with diagnostic codes.
        with pytest.raises(DocumentStageError) as bad_txt_err:
            parse_item("c_bad_utf8.txt")
        assert bad_txt_err.value.code.startswith("DF2")

        with pytest.raises(DocumentStageError) as bad_pdf_err:
            parse_item("d_malformed.pdf")
        assert bad_pdf_err.value.code.startswith("DF2")

        # Retrying valid document after failures still succeeds cleanly.
        retried_good = parse_item("a_good.txt")
        assert retried_good.record_count == parsed_good.record_count


def test_subtitle_fixture_parsing_and_invalid_timestamp_error(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    stage = SubtitleImportStage(store)

    def run_fixture(path: Path, aid: str, suffix: str):
        copy = tmp_path / f"{aid}{suffix}"
        copy.write_bytes(path.read_bytes())
        payload = copy.read_bytes()
        artifact, ref = _publish_bytes(
            store,
            aid,
            payload,
            media_type="application/x-subrip",
            schema_id="dataforge.subtitle.source",
            schema_version="1",
            source_asset_id=f"asset-{aid}",
        )
        asset = SourceAsset(
            id=f"asset-{aid}",
            kind="subtitle",
            source_locator=f"local://{copy.name}",
            source_version=None,
            content_hash=ref.content_hash,
        )
        return next(stage.process([SubtitleSourceInput(asset, artifact, ref)], None))

    smoke = run_fixture(FIXTURES / "single_node" / "smoke.srt", "smoke-srt", ".srt")
    with store.open(smoke.ref) as stream:
        smoke_records = list(iter_record_ndjson(stream))
    assert len(smoke_records) == 2
    assert smoke_records[0].metadata["start_ms"] == 1000
    assert smoke_records[0].metadata["end_ms"] == 2500

    vi = run_fixture(SUBTITLE_FIXTURES / "vi-multiline.srt", "vi-srt", ".srt")
    with store.open(vi.ref) as stream:
        vi_records = list(iter_record_ndjson(stream))
    assert len(vi_records) >= 1
    assert any(rec.content.strip() for rec in vi_records)

    with pytest.raises(SubtitleFailure) as err:
        run_fixture(SUBTITLE_FIXTURES / "vi-invalid-time.srt", "bad-srt", ".srt")
    assert err.value.code == "DF260"


def test_audio_fixture_and_invalid_audio_graceful_errors_without_faster_whisper(
    tmp_path: Path,
) -> None:
    import dataforge_workbench

    assert "faster_whisper" not in sys.modules
    assert "faster_whisper" not in dataforge_workbench.__dict__

    # Valid synthetic PCM WAV passes validation and deterministic ASRStage smoke test.
    wav_path = tmp_path / "valid.wav"
    payload = _wav_bytes(seconds=1.0, sample_rate=16000)
    wav_path.write_bytes(payload)
    assert validate_wav(wav_path) == 1000

    store = LocalArtifactStore(tmp_path / "artifacts")
    audio_art, audio_ref = _publish_bytes(
        store,
        "media-audio:smoke",
        payload,
        media_type="audio/wav",
        schema_id="dataforge.media.audio.wav",
        schema_version="1",
    )
    asr_out = list(
        ASRStage(store, _MinimalASRBackend(), decoding=ASRDecodingConfig()).process(
            [PublishedMediaArtifact("asset-smoke", audio_art, audio_ref)], None
        )
    )
    assert asr_out[0].record_count == 1
    with store.open(asr_out[0].ref) as stream:
        rec = next(iter_record_ndjson(stream))
    assert rec.content == "Xin chào smoke fixture"

    # Corrupt bytes fail cleanly with DF206.
    corrupt_path = tmp_path / "corrupt.wav"
    corrupt_path.write_bytes(b"NOT_A_VALID_RIFF_WAV_FILE")
    with pytest.raises(MediaFailure) as wav_err:
        validate_wav(corrupt_path)
    assert wav_err.value.code == "DF206"

    # Empty model directory fails cleanly with DF211.
    empty_model = tmp_path / "empty-model"
    empty_model.mkdir()
    with pytest.raises(MediaFailure) as model_err:
        model_fingerprint(empty_model)
    assert model_err.value.code == "DF211"

    # Missing ffmpeg/ffprobe fails gracefully with MediaFailure rather than crashing.
    bad_art, bad_ref = _publish_bytes(store, "media-raw:smoke", b"not-audio")
    bad_asset = SourceAsset(
        id="asset-smoke",
        kind="media",
        source_locator="local://corrupt.bin",
        source_version=None,
        content_hash=bad_ref.content_hash,
    )
    missing_cfg = FFmpegConfig(
        str(tmp_path / "missing-ffmpeg"), str(tmp_path / "missing-ffprobe")
    )
    with pytest.raises(MediaFailure) as ffmpeg_err:
        list(
            AudioExtractStage(store, missing_cfg).process(
                [MediaSourceInput(bad_asset, bad_art, bad_ref)], None
            )
        )
    assert ffmpeg_err.value.code == "DF201"


def test_local_http_range_resume_download_and_sha256_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = (b"DataForge-Range-Resume-Block-" * 2048)[:40_000]
    expected_sha = hashlib.sha256(payload).hexdigest()
    drop_after = 11_000
    seen_ranges: list[str | None] = []
    lock = threading.Lock()

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            range_header = self.headers.get("Range")
            with lock:
                seen_ranges.append(range_header)
                attempt = len(seen_ranges)

            if range_header and range_header.startswith("bytes="):
                start = int(range_header.removeprefix("bytes=").split("-", 1)[0])
                end = len(payload) - 1
                body = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if attempt == 1:
                self.wfile.write(payload[:drop_after])
                self.wfile.flush()
                # Close socket early so client observes IncompleteRead and resumes.
                self.close_connection = True
                return
            self.wfile.write(payload)

        def log_message(self, format: str, *args) -> None:
            return

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    server = _ThreadedServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        def loopback_opener(req: urllib.request.Request):
            local_url = req.full_url.replace(
                "https://huggingface.co", f"http://127.0.0.1:{port}", 1
            )
            local_req = urllib.request.Request(
                local_url, headers=dict(req.header_items()), method=req.get_method()
            )
            return urllib.request.urlopen(local_req, timeout=5)

        monkeypatch.setattr(hf_module.time, "sleep", lambda _s: None)
        client = hf_module.HuggingFaceHubClient(opener=loopback_opener)

        dest = tmp_path / "fixture.bin"
        result = client._download_one_file(
            repo_id="org/fixture",
            revision=_PINNED_SHA,
            kind="model",
            rfilename="fixture.bin",
            dest_path=dest,
            expected_lfs_oid=expected_sha,
        )
        assert seen_ranges == [None, f"bytes={drop_after}-"]
        assert result == {"path": "fixture.bin", "size": len(payload), "sha256": expected_sha}
        assert dest.read_bytes() == payload
        assert not (tmp_path / ".fixture.bin.part").exists()

        # Wrong expected SHA-256 must fail closed and remove temporary .part file.
        bad_dest = tmp_path / "bad.bin"
        with pytest.raises(StudioError, match="SHA-256 mismatch"):
            client._download_one_file(
                repo_id="org/fixture",
                revision=_PINNED_SHA,
                kind="model",
                rfilename="bad.bin",
                dest_path=bad_dest,
                expected_lfs_oid="0" * 64,
            )
        assert not bad_dest.exists()
        assert not (tmp_path / ".bad.bin.part").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_workspace_upgrade_backup_abort_and_restore_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    store = ResearchMapStore(ws)
    store.create_project(m2n2_example())
    proj_path = ws / "research_map" / "m2n2.json"
    backup_path = ws / "research_map" / "m2n2.v1.backup.json"
    original_bytes = proj_path.read_bytes()
    original_sha = hashlib.sha256(original_bytes).hexdigest()

    # Simulate an abort mid-upgrade after backup creation; original backup must stay intact.
    def abort_write(project):
        raise RuntimeError("simulated crash during upgrade")

    monkeypatch.setattr(store, "_write", abort_write)
    with pytest.raises(RuntimeError, match="simulated crash"):
        store.upgrade_project_to_v2("m2n2")

    assert backup_path.is_file()
    assert hashlib.sha256(backup_path.read_bytes()).hexdigest() == original_sha
    assert proj_path.read_bytes() == original_bytes

    # Restore v1 backup into a fresh copy and confirm exact recovery.
    restore_ws = tmp_path / "restored-ws"
    (restore_ws / "research_map").mkdir(parents=True)
    (restore_ws / "research_map" / "m2n2.json").write_bytes(backup_path.read_bytes())
    restored = ResearchMapStore(restore_ws).load_project("m2n2")
    assert restored["store_version"] == "1.0"
    assert restored["id"] == "m2n2"

    # Retry clean upgrade on a fresh copy (since aborted attempt may have written claim files).
    clean_ws = tmp_path / "clean-ws"
    clean_store = ResearchMapStore(clean_ws)
    clean_store.create_project(m2n2_example())
    upgraded = clean_store.upgrade_project_to_v2("m2n2")
    assert upgraded["store_version"] == "2.0"
    assert clean_store.upgrade_project_to_v2("m2n2") == upgraded
    clean_backup = clean_ws / "research_map" / "m2n2.v1.backup.json"
    assert hashlib.sha256(clean_backup.read_bytes()).hexdigest() == original_sha

    # SQLite workspace copy: failing migration rolls back while backup copy stays intact.
    db_path = tmp_path / "state.sqlite"
    m1_dir = tmp_path / "m1-migrations"
    m1_dir.mkdir()
    m1_dir.joinpath("0001_initial.sql").write_text(
        (ROOT / "src/dataforge_workbench/state/migrations/0001_initial.sql").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    with SQLiteStateRepository(db_path, migrations_dir=m1_dir) as repo:
        repo.create_run("run-keep", "smoke")

    db_backup = tmp_path / "state.backup.sqlite"
    db_backup.write_bytes(db_path.read_bytes())
    db_copy = tmp_path / "state.copy.sqlite"
    db_copy.write_bytes(db_backup.read_bytes())

    bad_migs = tmp_path / "bad-migrations"
    bad_migs.mkdir()
    bad_migs.joinpath("0001_initial.sql").write_text(
        m1_dir.joinpath("0001_initial.sql").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    bad_migs.joinpath("0002_bad.sql").write_text(
        "CREATE TABLE partial (id TEXT); THIS IS INVALID SQL;", encoding="utf-8"
    )
    with pytest.raises(MigrationError):
        SQLiteStateRepository(db_copy, migrations_dir=bad_migs)

    # Backup remains untouched and readable.
    conn = sqlite3.connect(db_backup)
    try:
        rows = conn.execute("SELECT run_id, pipeline_name FROM runs").fetchall()
        assert rows == [("run-keep", "smoke")]
    finally:
        conn.close()


def test_surgery_quickstart_demo_receipt_sha256(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(["surgery", "quickstart-demo", "--output-dir", str(tmp_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synthetic"] is True

    receipt = json.loads((tmp_path / "receipt.json").read_bytes())
    merged_sha = hashlib.sha256((tmp_path / "merged.safetensors").read_bytes()).hexdigest()
    assert payload["merge"] == receipt
    assert receipt["output_digest"] == merged_sha
    assert receipt["input_digests"] == [
        hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        for name in ("A.safetensors", "B.safetensors")
    ]
    assert payload["quant_plan"]["gguf"]["lines"]
    assert [c["status"] for c in payload["pareto"]["candidates"]] == ["PASS", "FAIL"]


@pytest.mark.parametrize(
    ("case_dir", "expected_rc", "expected_verdict"),
    [
        ("01_unsloth_regression_check", 1, "FAIL"),
        ("02_vietnamese_adapter_retention", 0, "PASS"),
        ("03_gguf_release_artifact_gate", 0, "PASS"),
    ],
)
def test_examples_case_studies_01_to_03(
    tmp_path: Path, case_dir: str, expected_rc: int, expected_verdict: str
) -> None:
    out_dir = tmp_path / case_dir
    proc = subprocess.run(
        [
            sys.executable,
            str(CASE_STUDIES / case_dir / "run_case_study.py"),
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == expected_rc, (proc.stdout, proc.stderr)
    summary = json.loads(proc.stdout)
    assert summary["gate"]["verdict"] == expected_verdict
    if case_dir.startswith("01_"):
        assert summary["comparison"]["matrix"]["pass_to_fail"] == 2


def test_examples_case_studies_04_and_05() -> None:
    proc_04 = subprocess.run(
        [
            sys.executable,
            str(CASE_STUDIES / "04_v110_tool_call_and_aa_gate" / "run_case_study.py"),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_04.returncode == 0, (proc_04.stdout, proc_04.stderr)
    summary_04 = json.loads(proc_04.stdout)
    assert summary_04["gate"]["verdict"] == "INCONCLUSIVE"
    assert "WITHIN_AA_NOISE_BAND" in summary_04["gate"]["reasons"]

    proc_05 = subprocess.run(
        [
            sys.executable,
            str(CASE_STUDIES / "05_vi_tool_call_starter" / "run_case_study.py"),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_05.returncode == 0, (proc_05.stdout, proc_05.stderr)
    summary_05 = json.loads(proc_05.stdout)
    assert summary_05["verdict"] == "INCONCLUSIVE"


def test_research_map_scope_boundaries() -> None:
    comp = simulate_m2n2("complementarity")
    assert comp["probabilities"]["C"] == pytest.approx(2 / 3)
    assert comp["probabilities"]["B"] == pytest.approx(1 / 3)
    assert comp["probabilities"]["D"] == 0.0
    assert len(comp["per_question"]) == 8

    uni = simulate_m2n2("uniform")
    assert all(p == pytest.approx(1 / 3) for p in uni["probabilities"].values())

    best = simulate_m2n2("highest_score")
    assert best["selected_candidate"] == "B"

    no_code = no_code_example()
    assert no_code.executable is False
    assert no_code.has_code is False
    assert m2n2_example().executable is True
