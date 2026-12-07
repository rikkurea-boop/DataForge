from __future__ import annotations

import json
import os
import site
import sys
from pathlib import Path
from typing import Any, BinaryIO

_MAX_REQUEST_BYTES = 64 * 1024


def run(input_stream: BinaryIO, output_stream: BinaryIO) -> int:
    response_sent = False
    try:
        request = _read_request(input_stream)
        operation = request["operation"]
        workspace = _absolute_path(request["workspace"])
        state_db = _absolute_path(request["state_db"])
        artifact_root = _absolute_path(request["artifact_root"])
        from dataforge_workbench.multiworker.service import MultiworkerService

        with MultiworkerService(
            workspace, state_db=state_db, artifact_root=artifact_root
        ) as service:
            if operation == "submit":
                profile = request["profile"]
                _activate_capability(profile)
                materialization_id = request["materialization_id"]
                materialization = service.repository.get_source_materialization(
                    materialization_id
                )
                from dataforge_workbench.desktop.capabilities import CapabilityRegistry

                capability = next(
                    (
                        item
                        for item in CapabilityRegistry().profiles(
                            str(materialization.metadata.get("logical_suffix", ""))
                        )
                        if item["id"] == profile
                    ),
                    None,
                )
                if capability is None or capability["available"] is not True:
                    _write_response(output_stream, {"ok": False, "code": "DF103"})
                    response_sent = True
                    return 1
                submitted = service.submit_source_profiles(
                    [materialization_id],
                    profile=profile,
                    runtime_options=CapabilityRegistry().runtime_options(profile),
                )
                status = service.status(submitted["job_id"])
                _write_response(
                    output_stream,
                    {
                        "ok": True,
                        "job_id": submitted["job_id"],
                        "reused": submitted["reused"],
                        "state": status["state"],
                        "expected_task_count": status["expected_task_count"],
                    },
                )
                response_sent = True
                _discard_stdout()
                command = input_stream.readline(16)
                if command == b"RUN\n":
                    service.run_available(submitted["job_id"], max_tasks=1000)
                elif command != b"NOOP\n":
                    return 2
                return 0

            job_id = request["job_id"]
            profile = _job_profile(service, job_id)
            if profile in {"document", "media"}:
                _activate_capability(profile)
            service.run_available(job_id, max_tasks=1000)
            return 0
    except Exception as exc:  # noqa: BLE001 - child failures stay inside the worker boundary.
        if not response_sent:
            code = getattr(exc, "diagnostic_code", None)
            if code not in {"DF026", "DF027", "DF103"}:
                code = "DF027"
            try:
                _write_response(output_stream, {"ok": False, "code": code})
            except OSError:
                pass
        return 1


def _read_request(stream: BinaryIO) -> dict[str, Any]:
    raw = stream.readline(_MAX_REQUEST_BYTES + 1)
    if not raw or len(raw) > _MAX_REQUEST_BYTES or not raw.endswith(b"\n"):
        raise ValueError("worker request is invalid")
    value = json.loads(raw[:-1].decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise TypeError("worker request is invalid")
    operation = value.get("operation")
    fields = (
        {"operation", "workspace", "state_db", "artifact_root", "profile", "materialization_id"}
        if operation == "submit"
        else {"operation", "workspace", "state_db", "artifact_root", "job_id"}
        if operation == "run"
        else set()
    )
    if not fields or set(value) != fields:
        raise ValueError("worker request fields are invalid")
    if operation == "submit":
        if value["profile"] not in {"document", "media"}:
            raise ValueError("worker profile is invalid")
        _bounded_text(value["materialization_id"], 256)
    else:
        _bounded_text(value["job_id"], 256)
    for name in ("workspace", "state_db", "artifact_root"):
        _absolute_path(value[name])
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("worker request contains a duplicate key")
        result[key] = value
    return result


def _bounded_text(value: Any, limit: int) -> str:
    if not isinstance(value, str) or not value or len(value) > limit or "\x00" in value:
        raise ValueError("worker request text is invalid")
    return value


def _absolute_path(value: Any) -> Path:
    text = _bounded_text(value, 4096)
    path = Path(text)
    if not path.is_absolute():
        raise ValueError("worker request path is not absolute")
    return path


def _job_profile(service, job_id: str) -> str | None:
    rows = service.repository.list_tasks_page(job_id, limit=1)
    if not rows:
        return None
    task = service.repository.get_task(job_id, rows[0]["task_id"])
    if task["task_kind"] != "SOURCE_PROFILE":
        return None
    artifact = service.repository.get_artifact(task["work_spec_artifact_id"])
    from dataforge_workbench.multiworker.work_spec import read_work_spec

    spec = read_work_spec(
        service.store, artifact, expected_artifact_id=task["work_spec_artifact_id"]
    )
    profile = spec["profile_projection"].get("profile_id")
    return profile if isinstance(profile, str) else None


def _activate_capability(profile: str) -> None:
    from dataforge_workbench.desktop.capabilities import CapabilityRegistry

    registry = CapabilityRegistry()
    _activate_site_packages(registry.worker_site_packages(profile))


def _activate_site_packages(package_paths: list[str]) -> None:
    for package_path in package_paths:
        path = Path(package_path)
        if path.is_symlink() or not path.is_dir():
            raise ValueError("capability environment is unavailable")
        site.addsitedir(str(path))
        sys.path.remove(str(path))
        sys.path.insert(0, str(path))


def _write_response(stream: BinaryIO, value: dict[str, Any]) -> None:
    stream.write(json.dumps(value, separators=(",", ":")).encode("utf-8") + b"\n")
    stream.flush()


def _discard_stdout() -> None:
    sys.stdout.flush()
    descriptor = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(descriptor, sys.stdout.fileno())
    finally:
        os.close(descriptor)
