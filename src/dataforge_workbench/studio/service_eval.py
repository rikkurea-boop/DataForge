"""Workspace-backed rubric grading and experiment comparisons."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
import zipfile
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, suppress
from copy import copy
from dataclasses import replace
from datetime import UTC, datetime
from heapq import nlargest
from itertools import islice
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from dataforge_workbench.security.paths import (
    external_relative_path,
    is_link_metadata,
    open_artifact,
    open_artifact_file,
    pin_artifact_directory,
    regular_artifact_mode,
)
from dataforge_workbench.security.secrets import redact_secret_text

from .eval_lab import (
    MAX_RULES,
    MAX_SAMPLE_CHARS,
    MAX_SAMPLES,
    EvalRubricSpec,
    EvalSuiteRequest,
    EvalSuiteResult,
    _reject_json_constant,
    _unique_json_object,
    diff_experiment_runs,
    grade_rubric_suite,
    validate_eval_adapter_path,
)
from .eval_provenance import extract_speech_profiles
from .models import (
    StudioError,
    StudioRunRecord,
    has_parent_traversal,
    require_text,
    stable_digest,
)

_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_SCAN_FILES = 2_000
_MAX_SCAN_BYTES = 64 * 1024 * 1024
MAX_IPC_RESULT_BYTES = 768 * 1024
_ZIP_CHUNK_BYTES = 64 * 1024
_NO_OUTPUTS = (
    "Supply evaluation samples or run outputs before grading; "
    "offline local adapter generation requires runtime execution."
)
_OUTPUT_KEYS = ("eval_outputs", "samples", "outputs", "predictions", "batch_results", "eval_samples", "eval_predictions")
_OUTPUT_FILES = ("outputs.json", "predictions.json", "eval_outputs.json", "eval_predictions.json")
_OUTPUT_FIELDS = ("output", "prediction", "generated_text", "finetuned_output", "steered_output", "base_output")
_SECRET_KEYS = {
    "access_token", "refresh_token", "client_secret", "api_key", "password",
    "hf_token", "token", "authorization", "private_key",
}
_SECRET_FIELD = re.compile(
    r'''(?i)(?<![\w"'])(?P<quote>["']?)(?P<key>''' + "|".join(sorted(_SECRET_KEYS)) +
    r''')(?P=quote)\s*[:=]\s*(?:(?:Basic|Bearer)[ \t]+)?'''
    r'''(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^\s,;}\]"']+)'''
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?P<kind>[A-Z0-9 ]*PRIVATE KEY)-----.*?(?:-----END (?P=kind)-----|\Z)",
    re.DOTALL,
)


def _workspace(service: Any) -> Path:
    return _absolute_path(Path(service.workspace))


def _absolute_path(path: Path) -> Path:
    path = path.absolute()
    if ".." in path.parts:
        raise StudioError("DF618", "Invalid Eval Lab path")
    # Match open_artifact_file's normalization of macOS-owned root aliases.
    if sys.platform == "darwin" and len(path.parts) > 1 and path.parts[1] in {"tmp", "var", "etc"}:
        return Path("/private").joinpath(*path.parts[1:])
    return path


def _run_id(value: str) -> str:
    clean_id = require_text(value, "run_id", max_chars=128)
    try:
        if ".." in clean_id or external_relative_path(clean_id).parts != (clean_id,):
            raise ValueError
    except ValueError:
        raise StudioError("DF618", "Invalid run_id") from None
    return clean_id


def _finite_json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def _decode_json(value: str | bytes | bytearray) -> Any:
    return json.loads(
        value, parse_constant=_reject_json_constant, object_pairs_hook=_unique_json_object,
        parse_float=_finite_json_float,
    )


def _read_json(source: BinaryIO, size: int) -> Any:
    if not 0 <= size <= _MAX_JSON_BYTES:
        raise ValueError("Eval Lab JSON exceeds its byte limit")
    encoded = source.read(size + 1)
    if len(encoded) > size:
        raise ValueError("Eval Lab artifact grew while reading")
    return _decode_json(encoded)


def _read_json_file(path: Path) -> Any:
    with open_artifact_file(path) as source:
        return _read_json(source, os.fstat(source.fileno()).st_size)


def _open_anchored_file(path: Path, parent_fd: int | None) -> BinaryIO:
    if parent_fd is None:
        return open_artifact_file(path)
    with open_artifact(Path(path.name), root_fd=parent_fd) as fd:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular Eval Lab artifact file")
        return os.fdopen(os.dup(fd), "rb")


def _load_run(workspace: Path, clean_id: str) -> tuple[StudioRunRecord, dict[str, Any]]:
    try:
        raw = _read_json_file(workspace / "studio" / "runs" / f"{clean_id}.json")
        if not isinstance(raw, dict) or raw.get("run_id") != clean_id:
            raise ValueError("Invalid run record")
        return StudioRunRecord.from_dict(raw), raw
    except FileNotFoundError:
        raise StudioError("DF102", "Studio run not found") from None
    except (OSError, ValueError, TypeError, RecursionError, StudioError):
        raise StudioError("DF618", "Could not safely load Studio run") from None


def _artifact_path(workspace: Path, value: str) -> Path:
    if (
        not isinstance(value, str) or not value.strip() or has_parent_traversal(value)
        or any(ord(char) < 32 for char in value)
    ):
        raise StudioError("DF618", "Invalid Eval Lab artifact path")
    native_path = Path(value)
    if not native_path.is_absolute() and (PureWindowsPath(value).drive or PureWindowsPath(value).root):
        raise StudioError("DF618", "Invalid Eval Lab artifact path")
    path = _absolute_path(workspace / native_path)
    validate_eval_adapter_path(str(path))
    if not path.is_relative_to(workspace) or ".secrets" in {
        part.casefold() for part in path.relative_to(workspace).parts
    }:
        raise StudioError("DF618", "Eval Lab artifacts must be inside the workspace")
    if path != workspace:
        relative = path.relative_to(workspace)
        if external_relative_path(relative.as_posix()).parts != relative.parts:
            raise ValueError("Unsafe Eval Lab path components")
    return path


def _sample_rows(value: Any, *, depth: int = 0) -> tuple[dict[str, Any], ...]:
    if depth > 16:
        raise ValueError("Saved outputs are nested too deeply")
    if isinstance(value, Mapping):
        for key in _OUTPUT_KEYS:
            rows = _sample_rows(value.get(key), depth=depth + 1)
            if rows:
                return rows
        value = [value] if any(key in value for key in _OUTPUT_FIELDS) else None
    if not isinstance(value, (list, tuple)):
        return ()
    if len(value) > MAX_SAMPLES:
        raise ValueError("Too many saved evaluation samples")
    rows = []
    for item in value:
        if isinstance(item, str):
            item = {"output": item}
        if not isinstance(item, Mapping):
            raise TypeError("Saved evaluation samples must contain outputs")
        output = next((item[key] for key in _OUTPUT_FIELDS if key in item), None)
        if output is None:
            continue
        if not isinstance(output, str):
            raise TypeError("Saved evaluation samples must contain text outputs")
        row = {key: item[key] for key in ("sample_id", "prompt", "input", "reference") if key in item}
        rows.append({**row, "output": output})
    return tuple(rows)


def _saved_run_outputs(workspace: Path, record: StudioRunRecord, raw: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    artifacts = raw.get("artifacts")
    if not isinstance(artifacts, Mapping):
        artifacts = record.artifacts
    for entry in (raw, record.config_summary, *reversed(record.events), artifacts):
        rows = _sample_rows(entry)
        if rows:
            return rows
        for key in _OUTPUT_KEYS:
            value = entry.get(f"{key}_path") or entry.get(f"{key}_json") or entry.get(key)
            if isinstance(value, str) and value.strip():
                if value.lstrip().startswith(("[", "{")):
                    rows = _sample_rows(_decode_json(value))
                else:
                    try:
                        rows = _sample_rows(_read_json_file(_artifact_path(workspace, value)))
                    except FileNotFoundError:
                        continue
                if rows:
                    return rows
    return ()


def _zip_output_json(archive: ZipFile, item: zipfile.ZipInfo) -> Any:
    if (
        item.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
        or item.file_size > _MAX_JSON_BYTES
        or item.compress_size > _MAX_JSON_BYTES + _ZIP_CHUNK_BYTES
    ):
        raise ValueError("Unsafe saved outputs in adapter archive")
    # ZipExtFile normally stops at the advertised size, even for understated headers.
    member = copy(item)
    member.file_size = _MAX_JSON_BYTES + _ZIP_CHUNK_BYTES
    encoded = bytearray()
    with archive.open(member) as source:
        while chunk := source.read(min(_ZIP_CHUNK_BYTES, _MAX_JSON_BYTES + 1 - len(encoded))):
            encoded.extend(chunk)
            if len(encoded) > _MAX_JSON_BYTES:
                raise ValueError("Eval Lab JSON exceeds its byte limit")
    if len(encoded) != item.file_size:
        raise ValueError("Incorrect size for saved outputs in adapter archive")
    return _decode_json(encoded)


def _zip_adapter_outputs(source: BinaryIO) -> tuple[dict[str, Any], ...]:
    # ZipFile reads the entire central directory before opening a member.
    directory = zipfile._EndRecData(source)
    if not directory or not (0 <= directory[zipfile._ECD_SIZE] <= 4 * 1024**2):
        raise BadZipFile("Invalid or oversized adapter ZIP directory")
    with ZipFile(source) as archive:
        eligible = {}
        for item in archive.infolist():
            if item.is_dir():
                continue
            filename = item.filename.replace("\\", "/")
            if filename.endswith("/"):
                continue
            name = PurePosixPath(filename).name
            if name in _OUTPUT_FILES:
                if name in eligible:
                    raise ValueError("Ambiguous saved outputs in adapter archive")
                eligible[name] = item
        for name in _OUTPUT_FILES:
            if name not in eligible:
                continue
            item = eligible[name]
            external_relative_path(item.filename)
            member_type = stat.S_IFMT(item.external_attr >> 16)
            if member_type not in (0, stat.S_IFREG):
                raise ValueError("Unsafe saved outputs in adapter archive")
            rows = _sample_rows(_zip_output_json(archive, item))
            if rows:
                return rows
    return ()


def _adapter_outputs(path: Path, *, load: bool) -> tuple[dict[str, Any], ...]:
    with pin_artifact_directory(path.parent) as fd, ExitStack() as stack:
        target = path.name if fd is not None else path
        dir_kwargs = {"dir_fd": fd} if fd is not None else {}
        before = os.stat(target, follow_symlinks=False, **dir_kwargs)
        mode = regular_artifact_mode(before)
        child_fd = stack.enter_context(open_artifact(Path(path.name), root_fd=fd)) if fd is not None else None
        if stat.S_ISDIR(mode):
            if child_fd is None:
                stack.enter_context(pin_artifact_directory(path))
            current = os.fstat(child_fd) if child_fd is not None else os.stat(path, follow_symlinks=False)
            if not os.path.samestat(before, current):
                raise ValueError("Evaluation adapter changed while opening")
            for name in _OUTPUT_FILES if load else ():
                try:
                    with _open_anchored_file(path / name, child_fd) as source:
                        rows = _sample_rows(_read_json(source, os.fstat(source.fileno()).st_size))
                except FileNotFoundError:
                    continue
                if rows:
                    return rows
        else:
            source = stack.enter_context(
                open_artifact_file(path) if child_fd is None else os.fdopen(os.dup(child_fd), "rb")
            )
            current = os.fstat(source.fileno())
            if not os.path.samestat(before, current):
                raise ValueError("Evaluation adapter changed while opening")
            if load and path.suffix.lower() == ".json":
                return _sample_rows(_read_json(source, current.st_size))
            if load and path.suffix.lower() == ".zip":
                return _zip_adapter_outputs(source)
    return ()


def _redact_result(value: Any, *, max_chars: int | None = None) -> Any:
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if key.casefold() in _SECRET_KEYS else _redact_result(
                item, max_chars=128 if key in {"sample_id", "run_id"} else (
                    256 if key in {"suite_name", "rubric_id"} else MAX_SAMPLE_CHARS
                ),
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_result(item) for item in value]
    if isinstance(value, str):
        protected = _PRIVATE_KEY.sub("[REDACTED]", value)
        cleaned = redact_secret_text(_SECRET_FIELD.sub(r'"\g<key>":"[REDACTED]"', protected))
        return cleaned[:max_chars]
    return value


def _persist_result(workspace: Path, result: EvalSuiteResult) -> dict[str, Any]:
    directory = workspace / "studio" / "evals"
    name = f"{result.eval_id}.json"
    temp_name = f".{result.eval_id}.{uuid4().hex}.tmp"
    path = directory / name
    payload = {**_redact_result(result.to_dict()), "artifact_path": str(path)}
    # mkdir and replace are relative to pinned parents on POSIX.
    try:
        for parent, child in ((workspace, "studio"), (directory.parent, directory.name)):
            with pin_artifact_directory(parent) as fd, suppress(FileExistsError):
                if fd is None:
                    (parent / child).mkdir(mode=0o700)
                else:
                    os.mkdir(child, mode=0o700, dir_fd=fd)
        with pin_artifact_directory(directory) as fd:
            dir_kwargs = {"dir_fd": fd} if fd is not None else {}
            replace_kwargs = {"src_dir_fd": fd, "dst_dir_fd": fd} if fd is not None else {}
            target = directory / name if fd is None else name
            temporary = directory / temp_name if fd is None else temp_name
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            file_fd = os.open(temporary, flags, 0o600, **dir_kwargs)
            try:
                with os.fdopen(file_fd, "w", encoding="utf-8") as output:
                    json.dump(payload, output, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    output.write("\n")
                    output.flush()
                    os.fsync(output.fileno())
                with suppress(FileNotFoundError):
                    existing = os.stat(target, follow_symlinks=False, **dir_kwargs)
                    if is_link_metadata(existing) or not stat.S_ISREG(existing.st_mode):
                        raise ValueError("Unsafe evaluation destination")
                os.replace(temporary, target, **replace_kwargs)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(temporary, **dir_kwargs)
    except (OSError, ValueError, TypeError):
        raise StudioError("DF618", "Could not safely persist evaluation result") from None
    return payload


def _ipc_size(value: Any, limit: int = MAX_IPC_RESULT_BYTES) -> int:
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    size = 0
    for chunk in encoder.iterencode(value):
        size += len(chunk.encode("utf-8"))
        if size > limit:
            break
    return size


def _fit_result(payload: dict[str, Any]) -> dict[str, Any]:
    if _ipc_size(payload) <= MAX_IPC_RESULT_BYTES:
        return payload
    samples = [
        {**sample, **{key: sample[key][:256] for key in ("prompt", "output", "reference")}}
        for sample in payload["samples"]
    ]
    compact = {**payload, "samples": samples, "samples_truncated": True}
    if _ipc_size(compact) <= MAX_IPC_RESULT_BYTES:
        return compact
    preview: list[dict[str, Any]] = []
    compact["samples"] = preview
    remaining = MAX_IPC_RESULT_BYTES - _ipc_size(compact)
    for sample in samples:
        sample = {**sample, "rule_scores": []}
        size = _ipc_size(sample, remaining) + bool(preview)
        if size > remaining:
            break
        preview.append(sample)
        remaining -= size
    return compact


def _fit_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {"results": results}
    if _ipc_size(payload) <= MAX_IPC_RESULT_BYTES:
        return payload
    summaries = []
    summary_sizes = []
    remaining = MAX_IPC_RESULT_BYTES - _ipc_size({"results": []})
    for result in results:
        summary = {**result, "samples": [], "samples_truncated": True} if result["samples"] else result
        size = _ipc_size(summary, remaining)
        if size + bool(summaries) > remaining:
            break
        remaining -= size + bool(summaries)
        summaries.append(summary)
        summary_sizes.append(size)
    for index, (result, size) in enumerate(zip(results, summary_sizes)):
        if result is summaries[index]:
            continue
        extra = _ipc_size(result, remaining + size) - size
        if extra <= remaining:
            summaries[index] = result
            remaining -= extra
    return {"results": summaries}


def _saved_results(
    workspace: Path, run_ids: set[str] | None,
) -> Iterator[tuple[datetime, dict[str, Any]]]:
    directory = workspace / "studio" / "evals"
    remaining_bytes = _MAX_SCAN_BYTES
    try:
        with pin_artifact_directory(directory) as fd, os.scandir(directory if fd is None else fd) as entries:
            for entry in islice(entries, _MAX_SCAN_FILES):
                if not entry.name.endswith(".json"):
                    continue
                if not remaining_bytes:
                    break
                path = directory / entry.name
                try:
                    with _open_anchored_file(path, fd) as source:
                        size = os.fstat(source.fileno()).st_size
                        if not 0 <= size <= _MAX_JSON_BYTES or size + 1 > remaining_bytes:
                            continue
                        remaining_bytes -= size + 1
                        raw = _read_json(source, size)
                    if not isinstance(raw, dict) or raw.get("eval_id") != path.stem:
                        continue
                    if run_ids is not None and raw.get("run_id") not in run_ids:
                        continue
                    if not isinstance(raw.get("samples"), list):
                        continue
                    result = EvalSuiteResult.from_dict(raw)
                    timestamp = datetime.fromisoformat(result.created_at)
                    if timestamp.tzinfo is None:
                        timestamp = timestamp.replace(tzinfo=UTC)
                    yield timestamp, {**_redact_result(result.to_dict()), "artifact_path": str(path)}
                except (OSError, ValueError, TypeError, RecursionError, StudioError):
                    continue
    except FileNotFoundError:
        return
    except (OSError, ValueError):
        raise StudioError("DF618", "Could not safely open evaluation results directory") from None


def eval_diff_runs(
    service: Any, *, run_ids: Sequence[str], metrics: Sequence[str] | None = None,
) -> dict[str, Any]:
    if isinstance(run_ids, (str, bytes)) or len(run_ids) < 2:
        raise StudioError("DF618", "At least two run IDs are required")
    workspace = _workspace(service)
    clean_ids = [_run_id(run_id) for run_id in run_ids]
    records = [_load_run(workspace, run_id)[0] for run_id in clean_ids]
    latest: dict[str, tuple[datetime, str, dict[str, float]]] = {}
    signatures = {}
    for timestamp, result in _saved_results(workspace, set(clean_ids)):
        run_id = result["run_id"]
        existing = latest.get(run_id)
        key = timestamp, result["eval_id"]
        if existing is None or key > existing[:2]:
            latest[run_id] = (*key, {
                "overall_score": result["overall_score"],
                "pass_rate": result["pass_rate"],
                "eval_score": result["overall_score"],
            })
            # Outputs are what the runs compete on. Only the grading inputs must match.
            sample_inputs = [
                (sample["sample_id"], sample["prompt"], sample["reference"], bool(sample.get("reference_missing")))
                for sample in result["samples"]
            ]
            signatures[run_id] = (
                result["rubric_id"],
                result.get("rubric_digest") or "",
                result["sample_count"],
                stable_digest("samples", sample_inputs),
                extract_speech_profiles(result.get("speech_metrics")),
            )
    records = [
        replace(record, events=(*record.events, latest[record.run_id][2]))
        if record.run_id in latest else record
        for record in records
    ]
    return diff_experiment_runs(records, metrics=metrics, eval_signatures=signatures).to_dict()


def eval_run_rubric(
    service: Any,
    *,
    rubric: Mapping[str, Any],
    suite_name: str | None = None,
    run_id: str | None = None,
    adapter_path: str | None = None,
    samples: Sequence[Mapping[str, Any]] | None = None,
    execution_mode: str | None = None,
    runtime_spec: str | None = None,
) -> dict[str, Any]:
    if not isinstance(rubric, Mapping):
        raise StudioError("DF618", "rubric must be an object")
    if not rubric.get("rules") and rubric.get("rubric_id"):
        raise StudioError("DF102", "Saved rubric not found. Supply the rubric rules inline.")
    inline_rubric = dict(rubric)
    if isinstance(rubric.get("rules"), (list, tuple)) and len(rubric["rules"]) > MAX_RULES:
        raise StudioError("DF618", f"rubric must contain at most {MAX_RULES} rules")
    if "rubric_id" not in inline_rubric:
        try:
            rules = rubric.get("rules")
            threshold = rubric.get("pass_threshold", 70.0)
            identity = rules if threshold == 70.0 else {"rules": rules, "pass_threshold": threshold}
            inline_rubric["rubric_id"] = stable_digest("rubric", identity)
        except (TypeError, ValueError, RecursionError):
            raise StudioError("DF618", "Inline rubric rules must contain JSON values") from None
    inline_rubric.setdefault("name", suite_name or inline_rubric["rubric_id"])
    spec = EvalRubricSpec.from_dict(inline_rubric)
    if samples is not None and (
        not isinstance(samples, Sequence) or isinstance(samples, (str, bytes))
        or len(samples) > MAX_SAMPLES or not all(isinstance(sample, Mapping) for sample in samples)
    ):
        raise StudioError("DF618", f"samples must be an array of at most {MAX_SAMPLES} objects")
    workspace = _workspace(service)
    clean_id = _run_id(run_id) if run_id is not None else None
    record, raw = _load_run(workspace, clean_id) if clean_id is not None else (None, {})
    rows = tuple(dict(sample) for sample in samples or ())
    resolved_adapter = None
    try:
        if not rows and record is not None:
            rows = _saved_run_outputs(workspace, record, raw)
        named_adapter = adapter_path
        if named_adapter is None and not rows and record is not None:
            named_adapter = (
                record.artifacts.get("adapter_dir") or record.artifacts.get("local_adapter_dir")
                or record.artifacts.get("adapter_zip") or record.artifacts.get("adapter_zip_path")
            )
        if named_adapter is not None:
            resolved_adapter = _artifact_path(workspace, named_adapter)
            try:
                saved_rows = _adapter_outputs(resolved_adapter, load=not rows)
            except FileNotFoundError:
                if adapter_path is not None:
                    raise StudioError("DF102", "Evaluation adapter not found") from None
                resolved_adapter = None
            else:
                rows = rows or saved_rows
    except StudioError:
        raise
    except (OSError, ValueError, TypeError, BadZipFile, RuntimeError, zlib.error):
        raise StudioError("DF618", "Could not safely load saved evaluation outputs or adapter") from None
    if not rows:
        raise StudioError("DF618", _NO_OUTPUTS)
    request = EvalSuiteRequest(
        suite_name=suite_name if suite_name is not None else spec.name,
        rubric=spec,
        run_id=clean_id,
        adapter_path=str(resolved_adapter) if resolved_adapter is not None else None,
        samples=rows,
        execution_mode=execution_mode,
        runtime_spec=runtime_spec,
    )
    result = grade_rubric_suite(request, include_provenance=True)
    payload = _persist_result(workspace, replace(result, created_at=datetime.now(UTC).isoformat()))
    return _fit_result(payload)


def eval_results_list(
    service: Any, *, limit: int = 20, run_id: str | None = None,
) -> dict[str, Any]:
    if type(limit) is not int or not 1 <= limit <= 200:
        raise StudioError("DF618", "limit must be an integer between 1 and 200")
    run_ids = {_run_id(run_id)} if run_id is not None else None
    results = nlargest(
        limit, _saved_results(_workspace(service), run_ids),
        key=lambda item: (item[0], item[1]["eval_id"]),
    )
    return _fit_results([raw for _, raw in results])
