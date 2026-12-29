from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.datasets import (
    DatasetExportStage,
    DatasetSplitStage,
    DeterministicQAStage,
    TrainingCandidateConfig,
    TrainingCandidateStage,
)
from dataforge_workbench.datasets.models import (
    DatasetExportArtifact,
    DatasetExportInput,
    DatasetManifest,
    DatasetManifestArtifact,
    QAResultArtifact,
    SplitAssignmentArtifact,
    TrainingCandidateArtifact,
    TrainingCandidateInput,
    TrainingRecordArtifact,
)
from dataforge_workbench.datasets.verify import verify_dataset_manifest
from dataforge_workbench.documents import (
    DocumentParseConfig,
    DocumentParseStage,
    DocumentSegmentStage,
)
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.asset import SourceAsset
from dataforge_workbench.executors._coordinator import StageCommitCoordinator, StagePlan
from dataforge_workbench.media import (
    ASRDecodingConfig,
    ASRStage,
    AudioExtractStage,
    FasterWhisperBackend,
    FasterWhisperConfig,
    FFmpegConfig,
    FFmpegRuntime,
    PublishedMediaArtifact,
    RecordArtifact,
)
from dataforge_workbench.pipeline.stage import StageContext
from dataforge_workbench.segmenters import ConversationSegmentStage
from dataforge_workbench.sources import SourceIngestionService
from dataforge_workbench.state import (
    LocalFileLock,
    RunLockBusyError,
    RunPlanMismatchError,
    RunState,
    SQLiteExternalJobRepository,
    SQLiteSourceStateRepository,
    StageExecutionState,
    StateError,
)
from dataforge_workbench.subtitles import SubtitleImportStage

_PIPELINE_PREFIX = "dataforge-single-node-v1:"
_M11_PIPELINE_PREFIX = "dataforge-m11-profile-v1:"
_CHUNK = 1024 * 1024
_TEXT_SUFFIXES = {".txt", ".md"}
_SUBTITLE_SUFFIXES = {".srt", ".vtt", ".ass", ".ssa"}
_DOCUMENT_SUFFIXES = _TEXT_SUFFIXES | {".pdf", ".docx", ".pptx"}


def workspace_paths(
    workspace: str | Path,
    *,
    state_db: str | Path | None = None,
    artifact_root: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    root = Path(workspace).expanduser().absolute()
    state_value = state_db or os.environ.get("DATAFORGE_STATE_DB")
    artifact_value = artifact_root or os.environ.get("DATAFORGE_ARTIFACT_ROOT")
    state_path = Path(state_value).expanduser() if state_value else root / "state" / "dataforge.sqlite"
    artifact_path = Path(artifact_value).expanduser() if artifact_value else root / "artifacts"
    if not state_path.is_absolute():
        state_path = Path.cwd() / state_path
    if not artifact_path.is_absolute():
        artifact_path = Path.cwd() / artifact_path
    return root, state_path.absolute(), artifact_path.absolute()


def init_workspace(
    workspace: str | Path,
    *,
    state_db: str | Path | None = None,
    artifact_root: str | Path | None = None,
    display_name: str | None = None,
    persist_identity: bool = True,
) -> dict[str, object]:
    from dataforge_workbench.state.project_identity import (
        ensure_project_identity,
        validate_display_name,
    )

    if display_name is not None:
        display_name = validate_display_name(display_name)
    root, state_path, artifact_path = workspace_paths(workspace, state_db=state_db, artifact_root=artifact_root)
    was_new = not root.exists()
    if not was_new and root.is_dir():
        try:
            was_new = next(root.iterdir(), None) is None
        except OSError:
            was_new = False
    root.mkdir(parents=True, exist_ok=True)
    artifact_store = LocalArtifactStore(artifact_path)
    with SQLiteSourceStateRepository(state_path) as state:
        migrations = [row["version"] for row in state.migration_rows()]
    result: dict[str, object] = {
        "workspace": str(root),
        "state_db": str(state_path),
        "artifact_root": str(artifact_store.root),
        "migrations": migrations,
        "created_or_reused": True,
    }
    if persist_identity:
        identity = ensure_project_identity(
            root,
            display_name=display_name,
            origin="created" if was_new else "opened_legacy",
        )
        result["project_id"] = identity.project_id
        result["display_name"] = identity.display_name
        result["origin"] = identity.origin
        result["project_schema_version"] = identity.schema_version
    return result


def _require_initialized(root: Path, state_path: Path, artifact_path: Path) -> None:
    if not root.is_dir() or not state_path.is_file() or not (artifact_path / "objects").is_dir():
        raise StateError("workspace is not initialized; run dataforge init first")


def _pipeline_identity(profile: str, teacher: str, asset_id: str, options_hash: str) -> str:
    payload = {
        "profile": profile,
        "teacher": teacher,
        "source_asset_id": asset_id,
        "options_hash": options_hash,
    }
    return _PIPELINE_PREFIX + json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _parse_pipeline_identity(value: str) -> dict[str, str]:
    if not value.startswith(_PIPELINE_PREFIX):
        raise StateError("run is not a DataForge single-node workflow")
    try:
        parsed = json.loads(value[len(_PIPELINE_PREFIX) :])
    except json.JSONDecodeError as exc:
        raise StateError("stored workflow identity is invalid") from exc
    if (
        not isinstance(parsed, dict)
        or set(parsed) != {"profile", "teacher", "source_asset_id", "options_hash"}
        or any(not isinstance(item, str) for item in parsed.values())
    ):
        raise StateError("stored workflow identity is invalid")
    return parsed


def _m11_pipeline_identity(
    profile: str,
    *,
    record_artifact: Artifact | None = None,
    manifest_artifact: Artifact | None = None,
) -> str:
    if profile in {"monolingual_cleanup", "instruction_dataset"}:
        if record_artifact is None or manifest_artifact is not None:
            raise StateError("M11 profile requires exactly one Record Artifact")
        inputs = {"record_artifact_id": record_artifact.artifact_id, "record_hash": record_artifact.content_hash}
    elif profile == "parallel_book_dataset":
        if manifest_artifact is None or record_artifact is not None:
            raise StateError("parallel profile requires exactly one mapping Artifact")
        inputs = {"pair_manifest_artifact_id": manifest_artifact.artifact_id, "pair_manifest_hash": manifest_artifact.content_hash}
    else:
        raise StateError("unsupported M11 profile")
    return _M11_PIPELINE_PREFIX + json.dumps(
        {"profile": profile, **inputs}, sort_keys=True, separators=(",", ":")
    )


def _parse_m11_pipeline_identity(value: str) -> dict[str, str]:
    if not value.startswith(_M11_PIPELINE_PREFIX):
        raise StateError("run is not an M11 profile workflow")
    try:
        payload = json.loads(value[len(_M11_PIPELINE_PREFIX) :])
    except json.JSONDecodeError as exc:
        raise StateError("stored M11 profile identity is invalid") from exc
    if not isinstance(payload, dict) or not all(
        isinstance(item, str) and item for item in payload.values()
    ):
        raise StateError("stored M11 profile identity is invalid")
    profile = payload.get("profile")
    expected = {
        "monolingual_cleanup": {"profile", "record_artifact_id", "record_hash"},
        "instruction_dataset": {"profile", "record_artifact_id", "record_hash"},
        "parallel_book_dataset": {"profile", "pair_manifest_artifact_id", "pair_manifest_hash"},
    }
    if profile not in expected or set(payload) != expected[profile]:
        raise StateError("stored M11 profile identity is invalid")
    return payload


def _identity_hash(value: object) -> str:
    data = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(data).hexdigest()


def _suffix(path: Path) -> str:
    return path.suffix.lower()


def _check_source(path_value: str | Path, profile: str) -> Path:
    path = Path(path_value).expanduser().absolute()
    try:
        mode = path.lstat().st_mode
    except OSError as exc:
        raise WorkflowFailure("DF102") from exc
    if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
        raise WorkflowFailure("DF103")
    suffix = _suffix(path)
    allowed = {
        "text": _TEXT_SUFFIXES,
        "subtitle": _SUBTITLE_SUFFIXES,
        "document": _DOCUMENT_SUFFIXES,
        "media": None,
    }.get(profile)
    if profile not in {"text", "subtitle", "document", "media"}:
        raise WorkflowFailure("DF103")
    if allowed is not None and suffix not in allowed:
        raise WorkflowFailure("DF103")
    return path


def _make_nllb(args: Any):
    if not args.teacher_model_root:
        raise WorkflowFailure("DF350")
    if not args.source_language or not args.target_language:
        raise WorkflowFailure("DF350")
    from dataforge_workbench.teachers.nllb import (
        NLLBLocalTeacherAdapter,
        NLLBRuntimeConfig,
        NLLBSemanticConfig,
    )

    model_root = Path(args.teacher_model_root).expanduser().absolute()
    adapter = NLLBLocalTeacherAdapter(
        NLLBSemanticConfig(
            model_id=args.teacher_model_id,
            source_language=args.source_language,
            target_language=args.target_language,
        ),
        NLLBRuntimeConfig(model_root, stage_memory_mb=args.teacher_memory_mb),
    )
    request_config = adapter.teacher_request_config()
    return adapter, request_config


def _prepare_runtime(
    profile: str, teacher: str, args: Any, *, suffix: str
) -> tuple[dict[str, object], object | None, object | None]:
    identity: dict[str, object] = {"profile": profile, "teacher": teacher}
    media_backend = None
    nllb_adapter = None
    if profile == "document" and suffix not in _TEXT_SUFFIXES:
        from dataforge_workbench.diagnostics.documents import document_doctor

        data, findings = document_doctor(
            policy=args.document_policy,
            artifacts_path=Path(args.docling_artifacts) if args.docling_artifacts else None,
        )
        if any(finding.severity.value >= 2 for finding in findings):
            first = findings[0]
            raise WorkflowFailure(first.code)
        identity["document_runtime"] = data["backends"]
    if profile == "media":
        model = Path(args.asr_model).expanduser().absolute() if args.asr_model else None
        if model is None:
            raise WorkflowFailure("DF211")
        config = FasterWhisperConfig(model, args.asr_device, args.compute_type)
        ffmpeg = FFmpegConfig(args.ffmpeg, args.ffprobe)
        runtime = FFmpegRuntime.discover(ffmpeg)
        media_backend = FasterWhisperBackend(config)
        identity["media"] = {
            "ffmpeg": runtime.fingerprint,
            "asr": media_backend.runtime_fingerprint,
            "model": media_backend.model_fingerprint,
            "device": config.device,
            "compute_type": config.compute_type,
            "cpu_threads": config.cpu_threads,
        }
    if teacher == "nllb":
        nllb_adapter, teacher_config = _make_nllb(args)
        availability = nllb_adapter.availability()
        if not availability.available:
            raise WorkflowFailure("DF350")
        identity["teacher_request_config"] = dict(teacher_config.request_config)
        identity["teacher_model_id"] = teacher_config.model_id
        identity["source_language"] = args.source_language
        identity["target_language"] = args.target_language
    elif teacher != "none":
        raise StateError("unsupported teacher profile")
    return identity, media_backend, nllb_adapter


def _source_from_history(state: SQLiteSourceStateRepository, store: LocalArtifactStore, asset_id: str):
    rows = state.source_materialization_rows(source_asset_id=asset_id)
    if not rows:
        raise StateError("source materialization is unavailable")
    row = rows[0]
    artifact = state.get_artifact(row.artifact_id)
    ref = ArtifactRef(row.artifact_id, row.content_hash)
    if (
        artifact.content_hash != row.content_hash
        or artifact.size_bytes != store.stat(ref).size_bytes
        or store.hash(ref) != row.content_hash
    ):
        raise StateError("source Artifact failed integrity verification")
    asset = SourceAsset(
        id=row.source_asset_id,
        kind=row.connector_kind,
        source_locator=row.source_locator,
        source_version=row.source_version,
        content_hash=row.content_hash,
        metadata=row.metadata,
        provenance=row.provenance,
    )
    return asset, artifact, ref


class WorkflowFailure(StateError):
    def __init__(self, diagnostic_code: str):
        self.diagnostic_code = diagnostic_code
        super().__init__(diagnostic_code)


class RunExecutionFailure(WorkflowFailure):
    def __init__(self, run_id: str, diagnostic_code: str, *, run_state: str = "FAILED"):
        self.run_id = run_id
        self.run_state = run_state
        super().__init__(diagnostic_code)


def _failure_code(exc: BaseException) -> str:
    code = getattr(exc, "diagnostic_code", None) or getattr(exc, "code", None)
    finding = getattr(exc, "finding", None)
    if not code and callable(finding):
        try:
            code = finding().code
        except (AttributeError, TypeError, ValueError):
            code = None
    return str(code) if isinstance(code, str) else "DF099"


def _refs(value: object) -> tuple[ArtifactRef, ...]:
    from dataforge_workbench.datasets.m11 import (
        M11CandidateInput,
        M11ExportInput,
        M11SplitInput,
        SourcePairInput,
    )

    if isinstance(value, M11CandidateInput):
        refs = [value.candidates.ref, value.evidence.ref]
        for proof in (
            value.source_pair_original_candidates,
            value.source_pair_original_qa_results,
            value.source_pair_decisions,
        ):
            if proof is not None:
                refs.append(proof.ref)
        return tuple(refs)
    if isinstance(value, M11SplitInput):
        return (
            value.training.ref,
            value.qa_results.ref,
            value.candidates.ref,
            value.evidence.ref,
        )
    if isinstance(value, M11ExportInput):
        return (
            value.training.ref,
            value.split.ref,
            value.qa_results.ref,
            value.candidates.ref,
            value.evidence.ref,
        )
    if isinstance(value, SourcePairInput):
        return (value.manifest.ref,)
    refs: list[ArtifactRef] = []
    for name in ("record", "teacher_result", "accepted_training", "split_assignment"):
        item = getattr(value, name, None)
        ref = getattr(item, "ref", None)
        if isinstance(ref, ArtifactRef):
            refs.append(ref)
    ref = getattr(value, "ref", None)
    if isinstance(ref, ArtifactRef):
        refs.append(ref)
    if isinstance(value, DatasetExportInput):
        refs = [value.accepted_training.ref, value.split_assignment.ref]
    return tuple(refs)


def _artifact_from_ref(state: SQLiteSourceStateRepository, store: LocalArtifactStore, ref: ArtifactRef) -> Artifact:
    artifact = state.get_artifact(ref.artifact_id)
    if artifact.content_hash != ref.content_hash:
        raise StateError("Artifact metadata does not match its reference")
    if not store.exists(ref) or store.hash(ref) != ref.content_hash:
        raise StateError("published Artifact failed integrity verification")
    if store.stat(ref).size_bytes != artifact.size_bytes:
        raise StateError("published Artifact size does not match metadata")
    return artifact


def _restore_outputs(
    stage: object,
    refs: tuple[ArtifactRef, ...],
    inputs: object,
    source_asset_id: str,
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
) -> list[object]:
    artifacts = [_artifact_from_ref(state, store, ref) for ref in refs]
    name = stage.spec.name
    if name in {
        "document_parse",
        "document_segment",
        "subtitle_import",
        "conversation_segment",
        "asr",
    }:
        return [
            RecordArtifact(
                source_asset_id,
                artifact,
                ref,
                int(artifact.metadata.get("record_count", 0)),
            )
            for artifact, ref in zip(artifacts, refs)
        ]
    if name in {"m11_monolingual_cleanup", "m11_instruction_dataset", "m11_parallel_book_dataset"}:
        from dataforge_workbench.datasets.m11 import ProfileEvidenceArtifact

        output: list[object] = []
        source_artifact = None
        if name in {"m11_monolingual_cleanup", "m11_instruction_dataset"}:
            source_artifact = inputs.artifact
        elif name == "m11_parallel_book_dataset":
            source_binding = inputs.manifest.artifact.provenance.get(
                "source_record_artifact"
            )
            if isinstance(source_binding, Mapping):
                source_artifact = state.get_artifact(str(source_binding["artifact_id"]))
                source_ref = ArtifactRef(
                    source_artifact.artifact_id, source_artifact.content_hash
                )
                _artifact_from_ref(state, store, source_ref)
        for artifact, ref in zip(artifacts, refs):
            if artifact.schema_id == "dataforge.record.ndjson":
                source_asset_id = artifact.source_asset_id
                if not isinstance(source_asset_id, str) or not source_asset_id:
                    raise StateError("M11 Record output has no source Asset identity")
                output.append(
                    RecordArtifact(
                        source_asset_id,
                        artifact,
                        ref,
                        int(artifact.metadata["record_count"]),
                    )
                )
            elif artifact.schema_id in {
                "dataforge.source-pair-evidence.ndjson",
                "dataforge.m11-filter-evidence.ndjson",
            }:
                output.append(
                    ProfileEvidenceArtifact(
                        artifact,
                        ref,
                        int(artifact.metadata["record_count"]),
                        str(artifact.metadata["profile_id"]),
                    )
                )
            elif artifact.schema_id == "dataforge.training-candidate.ndjson":
                if source_artifact is None:
                    raise StateError("M11 Candidate input cannot be restored")
                evidence = next(
                    (
                        item
                        for item in artifacts
                        if item.schema_id == "dataforge.source-pair-evidence.ndjson"
                    ),
                    None,
                )
                evidence_ref = next(
                    (
                        item_ref
                        for item, item_ref in zip(artifacts, refs)
                        if item.schema_id == "dataforge.source-pair-evidence.ndjson"
                    ),
                    None,
                )
                if evidence is None or evidence_ref is None:
                    raise StateError("M11 Candidate evidence output is missing")
                output.append(
                    TrainingCandidateArtifact(
                        artifact,
                        ref,
                        int(artifact.metadata["candidate_count"]),
                        "source_pair",
                        source_artifact,
                        None,
                        evidence,
                    )
                )
        if len(output) != len(artifacts):
            raise StateError("M11 profile outputs cannot be restored")
        return output
    if name == "audio_extract":
        return [PublishedMediaArtifact(source_asset_id, artifacts[0], refs[0])]
    if name == "teacher_request":
        from dataforge_workbench.teachers.models import TeacherRequestArtifact

        artifact, ref = artifacts[0], refs[0]
        return [
            TeacherRequestArtifact(
                artifact,
                ref,
                str(artifact.metadata["batch_identity"]),
                int(artifact.metadata["expected_count"]),
                str(artifact.metadata["provider_id"]),
                str(artifact.metadata["model_id"]),
                str(artifact.metadata["prompt_id"]),
                str(artifact.metadata["prompt_version"]),
            )
        ]
    if name == "training_candidate":
        artifact, ref = artifacts[0], refs[0]
        value = inputs if isinstance(inputs, TrainingCandidateInput) else TrainingCandidateInput(inputs)
        return [
            TrainingCandidateArtifact(
                artifact,
                ref,
                int(artifact.metadata["candidate_count"]),
                str(artifact.metadata["mode"]),
                value.record.artifact,
                value.teacher_result.artifact if value.teacher_result else None,
            )
        ]
    if name == "replacement_candidate":
        from dataforge_workbench.reviews.models import (
            ReplacementCandidateArtifact,
            ReplacementCandidateInput,
        )

        artifact, ref = artifacts[0], refs[0]
        if not isinstance(inputs, ReplacementCandidateInput):
            raise StateError("replacement stage input cannot be restored")
        return [
            ReplacementCandidateArtifact(
                artifact,
                ref,
                int(artifact.metadata["candidate_count"]),
                inputs.candidates.artifact,
                inputs.qa_results.artifact,
                inputs.decisions.artifact,
            )
        ]
    if name == "deterministic_qa":
        by_schema = {artifact.schema_id: (artifact, ref) for artifact, ref in zip(artifacts, refs)}
        candidate = inputs
        qa_artifact, qa_ref = by_schema["dataforge.qa-result.ndjson"]
        training_artifact, training_ref = by_schema["dataforge.training-record.ndjson"]
        qa = QAResultArtifact(
            qa_artifact,
            qa_ref,
            int(qa_artifact.metadata["candidate"]),
            int(qa_artifact.metadata["accepted"]),
            int(qa_artifact.metadata["rejected"]),
            int(qa_artifact.metadata["suspicious"]),
        )
        training = TrainingRecordArtifact(
            training_artifact,
            training_ref,
            int(training_artifact.metadata["record_count"]),
            candidate.artifact,
            qa_artifact,
        )
        return [qa, training]
    if name == "m11_deterministic_qa":
        from dataforge_workbench.datasets.m11 import M11CandidateInput

        if not isinstance(inputs, M11CandidateInput):
            raise StateError("M11 QA input cannot be restored")
        by_schema = {artifact.schema_id: (artifact, ref) for artifact, ref in zip(artifacts, refs)}
        qa_artifact, qa_ref = by_schema["dataforge.qa-result.ndjson"]
        training_artifact, training_ref = by_schema["dataforge.training-record.ndjson"]
        qa = QAResultArtifact(
            qa_artifact,
            qa_ref,
            int(qa_artifact.metadata["candidate"]),
            int(qa_artifact.metadata["accepted"]),
            int(qa_artifact.metadata["rejected"]),
            int(qa_artifact.metadata["suspicious"]),
        )
        training = TrainingRecordArtifact(
            training_artifact,
            training_ref,
            int(training_artifact.metadata["record_count"]),
            inputs.candidates.artifact,
            qa_artifact,
        )
        return [qa, training]
    if name == "dataset_split":
        training = inputs
        return [
            SplitAssignmentArtifact(
                artifacts[0],
                refs[0],
                int(artifacts[0].metadata["record_count"]),
                training.artifact,
            )
        ]
    if name == "m11_dataset_split":
        training = inputs.training
        return [
            SplitAssignmentArtifact(
                artifacts[0],
                refs[0],
                int(artifacts[0].metadata["record_count"]),
                training.artifact,
            )
        ]
    if name == "dataset_export":
        output: list[object] = []
        for artifact, ref in zip(artifacts, refs):
            if artifact.schema_id == "dataforge.dataset-manifest.json":
                with store.open(ref) as stream:
                    manifest = DatasetManifest(**json.load(stream))
                output.append(DatasetManifestArtifact(artifact, ref, manifest))
            else:
                output.append(
                    DatasetExportArtifact(
                        artifact,
                        ref,
                        str(artifact.metadata["split"]),
                        int(artifact.metadata["record_count"]),
                    )
                )
        return output
    if name == "m11_dataset_export":
        from dataforge_workbench.datasets.m11 import (
            M11DatasetExportArtifact,
            M11DatasetManifestArtifact,
        )

        output = []
        for artifact, ref in zip(artifacts, refs):
            if artifact.schema_id == "dataforge.m11-dataset-manifest.json":
                with store.open(ref) as stream:
                    manifest = json.loads(stream.read(1024 * 1024 + 1).decode("utf-8"))
                output.append(
                    M11DatasetManifestArtifact(
                        artifact,
                        ref,
                        str(manifest["dataset_id"]),
                        manifest["counts"],
                    )
                )
            elif artifact.schema_id == "dataforge.m11-training-example.ndjson":
                output.append(
                    M11DatasetExportArtifact(
                        artifact,
                        ref,
                        str(artifact.metadata["split"]),
                        int(artifact.metadata["record_count"]),
                    )
                )
            else:
                raise StateError("M11 export output schema is unsupported")
        return output
    raise StateError("cannot restore outputs for this stage")


def _run_stage(
    stage: object,
    input_value: object,
    *,
    index: int,
    run_id: str,
    pipeline_name: str,
    source_asset_id: str,
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
    coordinator: StageCommitCoordinator,
) -> list[object]:
    # M8 workers may execute equivalent stages in separate M1 runs. Serialize
    # only that signature's cache lookup/publication so a peer rechecks the
    # durable M1 cache after the first worker commits. M0-M7 runs are unchanged.
    if run_id.startswith("m8-run:"):
        signature = stage.signature(input_value)
        lock_key = hashlib.sha256(signature.encode("utf-8")).hexdigest()
        lock_path = Path(state.path).parent / ".dataforge" / "m8" / "stage-signature-locks" / f"{lock_key}.lock"
        with LocalFileLock(lock_path, timeout=86_400):
            return _run_stage_unlocked(
                stage,
                input_value,
                index=index,
                run_id=run_id,
                pipeline_name=pipeline_name,
                source_asset_id=source_asset_id,
                state=state,
                store=store,
                coordinator=coordinator,
            )
    return _run_stage_unlocked(
        stage,
        input_value,
        index=index,
        run_id=run_id,
        pipeline_name=pipeline_name,
        source_asset_id=source_asset_id,
        state=state,
        store=store,
        coordinator=coordinator,
    )


def _run_stage_unlocked(
    stage: object,
    input_value: object,
    *,
    index: int,
    run_id: str,
    pipeline_name: str,
    source_asset_id: str,
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
    coordinator: StageCommitCoordinator,
) -> list[object]:
    signature = stage.signature(input_value)
    deps = tuple(ref.content_hash for ref in _refs(input_value))
    plan = StagePlan(
        index,
        stage.spec.stage_class,
        stage.spec.stage_version,
        "1",
        signature,
        deps,
    )
    decision = coordinator.prepare_resume(run_id, pipeline_name, (plan,))[index]
    if decision[0] == "REUSE":
        return _restore_outputs(stage, decision[1] or (), input_value, source_asset_id, state, store)
    with coordinator.acquire_run(run_id, timeout=30.0):
        run = state.get_run(run_id)
        if run.state != RunState.RUNNING:
            raise StateError("run is not in a resumable state")
        previous = state.latest_stage_execution(run_id, index)
        if previous is not None and previous.state == StageExecutionState.SUCCEEDED:
            refs = state.get_stage_outputs(previous.stage_execution_id)
            try:
                return _restore_outputs(stage, refs, input_value, source_asset_id, state, store)
            except (OSError, StateError, ValueError, TypeError, KeyError):
                pass
        cached = coordinator.reuse_cache(run_id, plan)
        if cached is not None:
            return _restore_outputs(stage, cached, input_value, source_asset_id, state, store)
        execution = coordinator.begin_stage(run_id, plan)
        ctx = StageContext(
            run_id=run_id,
            stage_run_id=execution.stage_execution_id,
            attempt=execution.attempt,
        )
        try:
            stage.setup(ctx)
            try:
                outputs = list(stage.process([input_value], ctx))
            except BaseException as process_error:
                try:
                    stage.teardown(ctx)
                except Exception as teardown_error:  # noqa: BLE001 - preserve the primary stage error
                    process_error.add_note(f"stage teardown also failed: {type(teardown_error).__name__}")
                raise
            else:
                stage.teardown(ctx)
            artifacts = [item.artifact for item in outputs]
            output_refs = [item.ref for item in outputs]
            if not outputs or any(not isinstance(ref, ArtifactRef) for ref in output_refs):
                raise StateError("stage produced no valid durable Artifact outputs")
            coordinator.commit_published_outputs(
                execution.stage_execution_id,
                artifacts=artifacts,
                outputs=output_refs,
                cache_enabled=stage.spec.cache.enabled,
            )
            return outputs
        except Exception:
            try:
                coordinator.fail_stage(execution.stage_execution_id)
            except StateError:
                pass
            raise


def _recover_imported_teacher(request: object, state: SQLiteSourceStateRepository, store: LocalArtifactStore):
    from dataforge_workbench.teachers.models import TeacherResultArtifact
    from dataforge_workbench.teachers.wire import iter_request_sections

    selected = None
    for section, row in iter_request_sections(store, request.ref):
        if section != "expected":
            continue
        entry = state.lookup_request_cache(row["request_signature"])
        if entry is None:
            raise StateError("M6 imported result cache is incomplete")
        current = (entry.result_artifact_id, entry.result_artifact_hash)
        if selected is not None and selected != current:
            raise StateError("M6 imported result cache bindings conflict")
        selected = current
    if selected is None:
        raise StateError("M6 imported result cannot be recovered from request cache")
    artifact = state.get_artifact(selected[0])
    ref = ArtifactRef(*selected)
    if artifact.content_hash != ref.content_hash or artifact.schema_id != "dataforge.teacher-result.ndjson":
        raise StateError("M6 imported result Artifact is invalid")
    if not store.exists(ref) or store.hash(ref) != ref.content_hash:
        raise StateError("M6 imported result bytes are invalid")
    return TeacherResultArtifact(
        artifact,
        ref,
        int(artifact.metadata["result_count"]),
        str(artifact.metadata["batch_identity"]),
        int(artifact.metadata["attempt"]),
    )


def _execute_pipeline(
    *,
    profile: str,
    teacher: str,
    pipeline_name: str,
    run_id: str,
    asset: SourceAsset,
    source_artifact: Artifact,
    source_ref: ArtifactRef,
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
    args: Any,
    media_backend: object | None,
    nllb_adapter: object | None,
) -> DatasetManifestArtifact:
    from dataforge_workbench.documents.models import DocumentSourceInput
    from dataforge_workbench.media.models import MediaSourceInput
    from dataforge_workbench.subtitles.models import SubtitleSourceInput

    coordinator = StageCommitCoordinator(state, store)
    next_index = 0
    if profile in {"text", "document"}:
        document_source = DocumentSourceInput(asset, source_artifact, source_ref)
        parse = DocumentParseStage(
            store,
            DocumentParseConfig(backend_policy=args.document_policy),
            artifacts_path=args.docling_artifacts,
        )
        parsed = _run_stage(
            parse,
            document_source,
            index=next_index,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset.id,
            state=state,
            store=store,
            coordinator=coordinator,
        )[0]
        next_index += 1
        segmented = _run_stage(
            DocumentSegmentStage(store),
            parsed,
            index=next_index,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset.id,
            state=state,
            store=store,
            coordinator=coordinator,
        )[0]
        next_index += 1
    elif profile == "subtitle":
        subtitle = _run_stage(
            SubtitleImportStage(store),
            SubtitleSourceInput(asset, source_artifact, source_ref),
            index=next_index,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset.id,
            state=state,
            store=store,
            coordinator=coordinator,
        )[0]
        next_index += 1
        # Imported subtitle cues already are ordered, timestamped Records. Feeding
        # them through the M4 audio conversation verifier would misclassify them.
        segmented = subtitle
    elif profile == "media":
        extracted = _run_stage(
            AudioExtractStage(store, FFmpegConfig(args.ffmpeg, args.ffprobe)),
            MediaSourceInput(asset, source_artifact, source_ref),
            index=next_index,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset.id,
            state=state,
            store=store,
            coordinator=coordinator,
        )[0]
        next_index += 1
        asr_config = FasterWhisperConfig(
            Path(args.asr_model).expanduser().absolute(),
            args.asr_device,
            args.compute_type,
        )
        asr = _run_stage(
            ASRStage(
                store,
                media_backend,
                asr_config,
                ASRDecodingConfig(language=args.asr_language),
            ),
            extracted,
            index=next_index,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset.id,
            state=state,
            store=store,
            coordinator=coordinator,
        )[0]
        next_index += 1
        segmented = _run_stage(
            ConversationSegmentStage(store),
            asr,
            index=next_index,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset.id,
            state=state,
            store=store,
            coordinator=coordinator,
        )[0]
        next_index += 1
    else:
        raise StateError("unsupported workflow profile")

    teacher_result = None
    if teacher == "nllb":
        from dataforge_workbench.external import ExternalJobCoordinator
        from dataforge_workbench.teachers.models import (
            TeacherResultArtifact,
        )
        from dataforge_workbench.teachers.stages import TeacherRequestStage

        request_config = nllb_adapter.teacher_request_config()
        request_stage = TeacherRequestStage(store, request_config)
        request = _run_stage(
            request_stage,
            segmented,
            index=next_index,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset.id,
            state=state,
            store=store,
            coordinator=coordinator,
        )[0]
        next_index += 1
        jobs = SQLiteExternalJobRepository(state)
        external = ExternalJobCoordinator(jobs, store, nllb_adapter, state=state)
        current = jobs.get_latest_attempt(request.batch_identity)
        outcome = external.run_once(request, current)
        current = jobs.get_latest_attempt(request.batch_identity)
        if current is None:
            raise StateError("M6 did not persist an ExternalJob")
        if current.status.value == "READY":
            imported = external.import_ready(request, current)
            teacher_result = (
                imported
                if isinstance(imported, TeacherResultArtifact)
                else _recover_imported_teacher(request, state, store)
            )
        elif current.status.value == "IMPORTED":
            teacher_result = _recover_imported_teacher(request, state, store)
        else:
            del outcome
            raise StateError("local teacher job did not reach READY")

    candidate_stage = TrainingCandidateStage(
        store,
        TrainingCandidateConfig(mode="teacher_pair" if teacher_result else "source_only"),
    )
    candidate_input = TrainingCandidateInput(segmented, teacher_result)
    candidate = _run_stage(
        candidate_stage,
        candidate_input,
        index=next_index,
        run_id=run_id,
        pipeline_name=pipeline_name,
        source_asset_id=asset.id,
        state=state,
        store=store,
        coordinator=coordinator,
    )[0]
    next_index += 1
    qa = _run_stage(
        DeterministicQAStage(store),
        candidate,
        index=next_index,
        run_id=run_id,
        pipeline_name=pipeline_name,
        source_asset_id=asset.id,
        state=state,
        store=store,
        coordinator=coordinator,
    )
    qa_result = next(item for item in qa if isinstance(item, QAResultArtifact))
    accepted = next(item for item in qa if isinstance(item, TrainingRecordArtifact))
    next_index += 1
    split = _run_stage(
        DatasetSplitStage(store),
        accepted,
        index=next_index,
        run_id=run_id,
        pipeline_name=pipeline_name,
        source_asset_id=asset.id,
        state=state,
        store=store,
        coordinator=coordinator,
    )[0]
    next_index += 1
    export_input = DatasetExportInput(
        accepted,
        split,
        segmented.artifact,
        teacher_result.artifact if teacher_result else None,
        candidate.artifact,
        qa_result.artifact,
    )
    exported = _run_stage(
        DatasetExportStage(store),
        export_input,
        index=next_index,
        run_id=run_id,
        pipeline_name=pipeline_name,
        source_asset_id=asset.id,
        state=state,
        store=store,
        coordinator=coordinator,
    )
    next_index += 1
    manifest = next(item for item in exported if isinstance(item, DatasetManifestArtifact))
    verification = verify_dataset_manifest(store, manifest)
    if not verification.ok:
        raise StateError("M7 manifest failed deep verification")
    coordinator.mark_run_succeeded(run_id, tuple(range(next_index)))
    return manifest


def _m11_load_artifact(
    artifact_id: str,
    *,
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
) -> tuple[Artifact, ArtifactRef]:
    artifact = state.get_artifact(artifact_id)
    ref = ArtifactRef(artifact.artifact_id, artifact.content_hash)
    _artifact_from_ref(state, store, ref)
    return artifact, ref


def _m11_record_input(
    artifact_id: str,
    *,
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
) -> RecordArtifact:
    artifact, ref = _m11_load_artifact(artifact_id, state=state, store=store)
    count = artifact.metadata.get("record_count")
    if (
        artifact.schema_id != "dataforge.record.ndjson"
        or artifact.schema_version != "1"
        or not isinstance(artifact.source_asset_id, str)
        or not artifact.source_asset_id
        or type(count) is not int
        or count < 0
    ):
        raise StateError("M11 input is not a valid Record Artifact")
    return RecordArtifact(artifact.source_asset_id, artifact, ref, count)


def _m11_manifest_input(
    artifact_id: str,
    *,
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
):
    from dataforge_workbench.datasets.m11 import (
        PAIR_MANIFEST_SCHEMA,
        PAIR_MANIFEST_VERSION,
        SourcePairManifestArtifact,
    )

    artifact, ref = _m11_load_artifact(artifact_id, state=state, store=store)
    count = artifact.metadata.get("mapping_count")
    if (
        artifact.schema_id != PAIR_MANIFEST_SCHEMA
        or artifact.schema_version != PAIR_MANIFEST_VERSION
        or type(count) is not int
        or count < 0
    ):
        raise StateError("M11 input is not a valid pair manifest Artifact")
    return SourcePairManifestArtifact(artifact, ref, count)


def _m11_pair_records(
    manifest: object,
    *,
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
) -> tuple[Artifact, Artifact]:
    provenance = manifest.artifact.provenance
    artifacts: list[Artifact] = []
    for name in ("source_record_artifact", "target_record_artifact"):
        binding = provenance.get(name)
        if not isinstance(binding, Mapping):
            raise StateError("M11 pair manifest is missing its Record binding")
        artifact, _ref = _m11_load_artifact(
            str(binding.get("artifact_id", "")), state=state, store=store
        )
        if (
            artifact.content_hash != binding.get("content_hash")
            or artifact.schema_id != "dataforge.record.ndjson"
            or artifact.schema_version != "1"
        ):
            raise StateError("M11 pair manifest Record binding is invalid")
        artifacts.append(artifact)
    return artifacts[0], artifacts[1]


def _execute_m11_profile(
    *,
    run_id: str,
    pipeline_name: str,
    payload: dict[str, str],
    state: SQLiteSourceStateRepository,
    store: LocalArtifactStore,
) -> dict[str, object]:
    from dataforge_workbench.datasets.config import DatasetSplitConfig
    from dataforge_workbench.datasets.m11 import (
        InstructionDatasetStage,
        M11CandidateInput,
        M11DatasetExportStage,
        M11DatasetManifestArtifact,
        M11DatasetSplitStage,
        M11DeterministicQAStage,
        M11ExportInput,
        M11SplitInput,
        MonolingualCleanupStage,
        ParallelBookDatasetStage,
        SourcePairInput,
        verify_m11_dataset_manifest,
    )

    profile = payload["profile"]
    coordinator = StageCommitCoordinator(state, store)
    if profile in {"monolingual_cleanup", "instruction_dataset"}:
        source = _m11_record_input(payload["record_artifact_id"], state=state, store=store)
        if source.ref.content_hash != payload["record_hash"]:
            raise RunPlanMismatchError("M11 input Artifact changed since run creation")
        asset_id = source.source_asset_id
        stage = MonolingualCleanupStage(store) if profile == "monolingual_cleanup" else InstructionDatasetStage(store)
        first_outputs = _run_stage(
            stage,
            source,
            index=0,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset_id,
            state=state,
            store=store,
            coordinator=coordinator,
        )
        if profile == "monolingual_cleanup":
            cleaned, evidence = first_outputs
            coordinator.mark_run_succeeded(run_id, (0,))
            return {
                "run_id": run_id,
                "state": "SUCCEEDED",
                "profile": profile,
                "record_artifact_id": cleaned.artifact.artifact_id,
                "record_content_hash": cleaned.ref.content_hash,
                "record_count": cleaned.record_count,
                "evidence_artifact_id": evidence.artifact.artifact_id,
                "evidence_count": evidence.record_count,
            }
        source_record_artifact = source.artifact
        target_record_artifact = None
    else:
        manifest = _m11_manifest_input(payload["pair_manifest_artifact_id"], state=state, store=store)
        if manifest.ref.content_hash != payload["pair_manifest_hash"]:
            raise RunPlanMismatchError("M11 pair manifest changed since run creation")
        asset_id = manifest.artifact.source_asset_id
        if not isinstance(asset_id, str) or not asset_id:
            raise StateError("M11 pair manifest has no source Asset identity")
        first_outputs = _run_stage(
            ParallelBookDatasetStage(store),
            SourcePairInput(manifest),
            index=0,
            run_id=run_id,
            pipeline_name=pipeline_name,
            source_asset_id=asset_id,
            state=state,
            store=store,
            coordinator=coordinator,
        )
        source_record_artifact, target_record_artifact = _m11_pair_records(
            manifest, state=state, store=store
        )

    candidates, evidence = first_outputs
    candidate_input = M11CandidateInput(candidates, evidence)
    qa_outputs = _run_stage(
        M11DeterministicQAStage(store),
        candidate_input,
        index=1,
        run_id=run_id,
        pipeline_name=pipeline_name,
        source_asset_id=asset_id,
        state=state,
        store=store,
        coordinator=coordinator,
    )
    qa_result = next(item for item in qa_outputs if isinstance(item, QAResultArtifact))
    accepted = next(item for item in qa_outputs if isinstance(item, TrainingRecordArtifact))
    split_input = M11SplitInput(accepted, qa_result, candidates, evidence)
    split = _run_stage(
        M11DatasetSplitStage(store, DatasetSplitConfig()),
        split_input,
        index=2,
        run_id=run_id,
        pipeline_name=pipeline_name,
        source_asset_id=asset_id,
        state=state,
        store=store,
        coordinator=coordinator,
    )[0]
    export_input = M11ExportInput(
        accepted,
        split,
        qa_result,
        candidates,
        evidence,
        source_record_artifact,
        target_record_artifact,
    )
    exported = _run_stage(
        M11DatasetExportStage(store),
        export_input,
        index=3,
        run_id=run_id,
        pipeline_name=pipeline_name,
        source_asset_id=asset_id,
        state=state,
        store=store,
        coordinator=coordinator,
    )
    dataset = next(item for item in exported if isinstance(item, M11DatasetManifestArtifact))
    verification = verify_m11_dataset_manifest(store, dataset)
    if not verification.ok:
        raise StateError("M11 manifest failed deep verification")
    coordinator.mark_run_succeeded(run_id, (0, 1, 2, 3))
    return {
        "run_id": run_id,
        "state": "SUCCEEDED",
        "profile": profile,
        "manifest_artifact_id": dataset.artifact.artifact_id,
        "manifest_content_hash": dataset.ref.content_hash,
        "dataset_id": dataset.dataset_id,
        "counts": dict(dataset.counts),
    }


def _run_m11_identity(
    *,
    workspace: str | Path,
    state_db: str | Path | None,
    artifact_root: str | Path | None,
    run_id: str,
    payload: dict[str, str],
    pipeline_name: str,
    create: bool,
) -> dict[str, object]:
    root, state_path, artifact_path = workspace_paths(workspace, state_db=state_db, artifact_root=artifact_root)
    _require_initialized(root, state_path, artifact_path)
    store = LocalArtifactStore(artifact_path, create=False)
    with SQLiteSourceStateRepository(state_path) as state:
        run = state.create_run(run_id, pipeline_name) if create else state.get_run(run_id)
        if not create and (run.state != RunState.RUNNING or run.pipeline_name != pipeline_name):
            raise StateError("M11 run is not resumable")
        try:
            return _execute_m11_profile(
                run_id=run_id,
                pipeline_name=pipeline_name,
                payload=payload,
                state=state,
                store=store,
            )
        except RunPlanMismatchError:
            raise
        except RunLockBusyError:
            raise RunExecutionFailure(run_id, "DF108", run_state="RUNNING") from None
        except Exception as exc:  # noqa: BLE001 - persist failure; CLI emits only a catalog code
            try:
                state.mark_run_failed(run_id)
            except StateError:
                pass
            raise RunExecutionFailure(run_id, _failure_code(exc)) from None


def run_m11_profile_workspace(
    *,
    workspace: str | Path,
    profile: str,
    record_artifact_id: str | None,
    pair_manifest_artifact_id: str | None,
    state_db: str | Path | None,
    artifact_root: str | Path | None,
) -> dict[str, object]:
    root, state_path, artifact_path = workspace_paths(workspace, state_db=state_db, artifact_root=artifact_root)
    _require_initialized(root, state_path, artifact_path)
    store = LocalArtifactStore(artifact_path, create=False)
    with SQLiteSourceStateRepository(state_path) as state:
        if profile in {"monolingual_cleanup", "instruction_dataset"}:
            if record_artifact_id is None or pair_manifest_artifact_id is not None:
                raise StateError("M11 profile requires --record-artifact only")
            source = _m11_record_input(record_artifact_id, state=state, store=store)
            pipeline_name = _m11_pipeline_identity(profile, record_artifact=source.artifact)
            payload = _parse_m11_pipeline_identity(pipeline_name)
        elif profile == "parallel_book_dataset":
            if pair_manifest_artifact_id is None or record_artifact_id is not None:
                raise StateError("parallel profile requires --pair-manifest only")
            manifest = _m11_manifest_input(pair_manifest_artifact_id, state=state, store=store)
            pipeline_name = _m11_pipeline_identity(profile, manifest_artifact=manifest.artifact)
            payload = _parse_m11_pipeline_identity(pipeline_name)
        else:
            raise StateError("unsupported M11 profile")
        run_id = f"m11-run:{uuid.uuid4().hex}"
    return _run_m11_identity(
        workspace=workspace,
        state_db=state_db,
        artifact_root=artifact_root,
        run_id=run_id,
        payload=payload,
        pipeline_name=pipeline_name,
        create=True,
    )


def resume_m11_profile_workspace(
    *,
    workspace: str | Path,
    run_id: str,
    state_db: str | Path | None,
    artifact_root: str | Path | None,
) -> dict[str, object]:
    root, state_path, artifact_path = workspace_paths(workspace, state_db=state_db, artifact_root=artifact_root)
    _require_initialized(root, state_path, artifact_path)
    with SQLiteSourceStateRepository(state_path) as state:
        run = state.get_run(run_id)
    payload = _parse_m11_pipeline_identity(run.pipeline_name)
    return _run_m11_identity(
        workspace=workspace,
        state_db=state_db,
        artifact_root=artifact_root,
        run_id=run_id,
        payload=payload,
        pipeline_name=run.pipeline_name,
        create=False,
    )


def retry_m11_profile_workspace(
    *,
    workspace: str | Path,
    run_id: str,
    state_db: str | Path | None,
    artifact_root: str | Path | None,
) -> dict[str, object]:
    root, state_path, artifact_path = workspace_paths(workspace, state_db=state_db, artifact_root=artifact_root)
    _require_initialized(root, state_path, artifact_path)
    with SQLiteSourceStateRepository(state_path) as state:
        old = state.get_run(run_id)
        if old.state != RunState.FAILED:
            raise StateError("M11 retry requires a FAILED run")
    payload = _parse_m11_pipeline_identity(old.pipeline_name)
    new_run_id = f"m11-run:{uuid.uuid4().hex}"
    result = _run_m11_identity(
        workspace=workspace,
        state_db=state_db,
        artifact_root=artifact_root,
        run_id=new_run_id,
        payload=payload,
        pipeline_name=old.pipeline_name,
        create=True,
    )
    result["retried_from_run_id"] = run_id
    return result


def run_workspace(
    *,
    workspace: str | Path,
    source: str | Path,
    profile: str,
    teacher: str,
    state_db: str | Path | None,
    artifact_root: str | Path | None,
    args: Any,
) -> dict[str, object]:
    source_path = _check_source(source, profile)
    args.source = str(source_path)
    runtime_identity, media_backend, nllb_adapter = _prepare_runtime(
        profile, teacher, args, suffix=_suffix(source_path)
    )
    root, state_path, artifact_path = workspace_paths(workspace, state_db=state_db, artifact_root=artifact_root)
    _require_initialized(root, state_path, artifact_path)
    store = LocalArtifactStore(artifact_path, create=False)
    with SQLiteSourceStateRepository(state_path) as state:
        ingestion = SourceIngestionService(state=state, store=store)
        from dataforge_workbench.connectors import ConnectionConfig

        connection = ConnectionConfig(kind="local", endpoint=str(source_path), options={"recursive": False})
        results = ingestion.ingest(connection)
        if len(results) != 1:
            raise StateError("one-file workflow requires exactly one discovered source")
        result = results[0]
        asset = result.materialized.asset
        source_ref = result.materialized.artifact
        source_artifact = state.get_artifact(source_ref.artifact_id)
        options_hash = _identity_hash(runtime_identity)
        pipeline_name = _pipeline_identity(profile, teacher, asset.id, options_hash)
        run_id = f"run:{uuid.uuid4().hex}"
        run = state.create_run(run_id, pipeline_name)
        try:
            manifest = _execute_pipeline(
                profile=profile,
                teacher=teacher,
                pipeline_name=pipeline_name,
                run_id=run_id,
                asset=asset,
                source_artifact=source_artifact,
                source_ref=source_ref,
                state=state,
                store=store,
                args=args,
                media_backend=media_backend,
                nllb_adapter=nllb_adapter,
            )
        except RunPlanMismatchError:
            raise
        except RunLockBusyError:
            raise RunExecutionFailure(run_id, "DF108", run_state="RUNNING") from None
        except Exception as exc:  # noqa: BLE001 - persist failure, then expose only its catalog code
            try:
                state.mark_run_failed(run_id)
            except StateError:
                pass
            raise RunExecutionFailure(run_id, _failure_code(exc)) from None
        return _run_summary(run, manifest, state)


def _run_summary(
    run: object, manifest: DatasetManifestArtifact, state: SQLiteSourceStateRepository
) -> dict[str, object]:
    return {
        "run_id": run.run_id,
        "state": state.get_run(run.run_id).state.value,
        "mode": "teacher_pair" if manifest.manifest.inputs.get("teacher_result_artifact") else "source_only",
        "quality_ceiling": "SILVER",
        "manifest_artifact_id": manifest.artifact.artifact_id,
        "manifest_content_hash": manifest.ref.content_hash,
        "dataset_id": manifest.manifest.dataset_id,
        "counts": dict(manifest.manifest.counts),
        "exports": dict(manifest.manifest.exports),
    }


def _resume_or_retry(
    *,
    workspace: str | Path,
    run_id: str,
    retry: bool,
    state_db: str | Path | None,
    artifact_root: str | Path | None,
    args: Any,
) -> dict[str, object]:
    root, state_path, artifact_path = workspace_paths(workspace, state_db=state_db, artifact_root=artifact_root)
    _require_initialized(root, state_path, artifact_path)
    store = LocalArtifactStore(artifact_path, create=False)
    with SQLiteSourceStateRepository(state_path) as state:
        old = state.get_run(run_id)
        required_state = RunState.FAILED if retry else RunState.RUNNING
        if old.state != required_state:
            raise StateError(f"run must be {required_state.value} for this operation")
        identity = _parse_pipeline_identity(old.pipeline_name)
        profile = identity["profile"]
        teacher = identity["teacher"]
        if getattr(args, "profile", None) not in (None, profile):
            raise RunPlanMismatchError("requested profile differs from the stored run")
        if getattr(args, "teacher", None) not in (None, teacher):
            raise RunPlanMismatchError("requested teacher differs from the stored run")
        asset, source_artifact, source_ref = _source_from_history(state, store, identity["source_asset_id"])
        runtime_identity, media_backend, nllb_adapter = _prepare_runtime(
            profile, teacher, args, suffix=str(asset.metadata.get("logical_suffix", ""))
        )
        if _identity_hash(runtime_identity) != identity["options_hash"]:
            raise RunPlanMismatchError("runtime/profile signature differs from the stored run")
        if retry:
            new_id = f"run:{uuid.uuid4().hex}"
            run = state.create_run(new_id, old.pipeline_name)
        else:
            new_id = old.run_id
            run = old
        try:
            manifest = _execute_pipeline(
                profile=profile,
                teacher=teacher,
                pipeline_name=run.pipeline_name,
                run_id=new_id,
                asset=asset,
                source_artifact=source_artifact,
                source_ref=source_ref,
                state=state,
                store=store,
                args=args,
                media_backend=media_backend,
                nllb_adapter=nllb_adapter,
            )
        except RunPlanMismatchError:
            raise
        except RunLockBusyError:
            raise RunExecutionFailure(new_id, "DF108", run_state="RUNNING") from None
        except Exception as exc:  # noqa: BLE001 - preserve failed history and expose only its catalog code
            try:
                state.mark_run_failed(new_id)
            except StateError:
                pass
            raise RunExecutionFailure(new_id, _failure_code(exc)) from None
        summary = _run_summary(run, manifest, state)
        if retry:
            summary["retried_from_run_id"] = run_id
        return summary


def resume_workspace(**kwargs: Any) -> dict[str, object]:
    return _resume_or_retry(retry=False, **kwargs)


def retry_workspace(**kwargs: Any) -> dict[str, object]:
    return _resume_or_retry(retry=True, **kwargs)


def export_workspace(
    *,
    workspace: str | Path,
    run_id: str,
    output: str | Path,
    state_db: str | Path | None,
    artifact_root: str | Path | None,
) -> dict[str, object]:
    root, state_path, artifact_path = workspace_paths(workspace, state_db=state_db, artifact_root=artifact_root)
    _require_initialized(root, state_path, artifact_path)
    destination = Path(output).expanduser().absolute()
    if os.path.lexists(destination):
        raise StateError("export destination already exists; refusing to overwrite")
    store = LocalArtifactStore(artifact_path, create=False)
    with SQLiteSourceStateRepository(state_path) as state:
        run = state.get_run(run_id)
        if run.state != RunState.SUCCEEDED:
            raise StateError("only a succeeded run can be exported")
        attempts = state.list_stage_executions(run_id)
        successes = [
            item
            for item in attempts
            if item.stage_class == "dataforge.datasets.DatasetExportStage"
            and item.state == StageExecutionState.SUCCEEDED
        ]
        if not successes:
            raise StateError("run has no successful dataset export stage")
        final = max(successes, key=lambda item: (item.stage_index, item.attempt))
        refs = state.get_stage_outputs(final.stage_execution_id)
        manifest_ref = next(
            (ref for ref in refs if state.get_artifact(ref.artifact_id).schema_id == "dataforge.dataset-manifest.json"),
            None,
        )
        if manifest_ref is None:
            raise StateError("latest successful export stage has no manifest")
        manifest_artifact = state.get_artifact(manifest_ref.artifact_id)
        verification = verify_dataset_manifest(
            store,
            DatasetManifestArtifact(manifest_artifact, manifest_ref, _load_manifest(store, manifest_ref)),
        )
        if not verification.ok:
            raise StateError("dataset manifest failed deep verification")
        manifest_data = _load_manifest(store, manifest_ref)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.with_name(f".{destination.name}.dataforge-{uuid.uuid4().hex}.tmp")
        staging.mkdir()
        try:
            for name, filename in (
                ("train", "train.jsonl"),
                ("validation", "validation.jsonl"),
                ("test", "test.jsonl"),
            ):
                export = manifest_data["exports"][name]
                ref = ArtifactRef(export["artifact_id"], export["content_hash"])
                target = staging / filename
                with store.open(ref) as source, target.open("xb") as sink:
                    shutil.copyfileobj(source, sink, length=_CHUNK)
                    sink.flush()
                    os.fsync(sink.fileno())
                if _file_hash(target) != ref.content_hash:
                    raise StateError("copied export failed hash verification")
            manifest_target = staging / "manifest.json"
            with store.open(manifest_ref) as source, manifest_target.open("xb") as sink:
                shutil.copyfileobj(source, sink, length=_CHUNK)
                sink.flush()
                os.fsync(sink.fileno())
            if _file_hash(manifest_target) != manifest_ref.content_hash:
                raise StateError("copied manifest failed hash verification")
            if os.path.lexists(destination):
                raise StateError("export destination already exists; refusing to overwrite")
            os.rename(staging, destination)
            _fsync_directory(destination.parent)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return {
            "run_id": run_id,
            "destination": str(destination),
            "dataset_id": manifest_data["dataset_id"],
            "manifest_artifact_id": manifest_ref.artifact_id,
            "counts": manifest_data["counts"],
            "quality_ceiling": "SILVER",
            "files": ["train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"],
        }


def _load_manifest(store: LocalArtifactStore, ref: ArtifactRef) -> dict[str, Any]:
    with store.open(ref) as stream:
        return json.load(stream)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
