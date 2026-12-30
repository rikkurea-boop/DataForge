"""Unified ``DATAFORGE_EVENT`` structured telemetry and artifact target extraction."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from .models import require_text

DATAFORGE_EVENT_PREFIX = "DATAFORGE_EVENT:"
MAX_LIVE_TELEMETRY_EVENTS = 50
EXPORT_DIRECT_DOWNLOAD_CAP_BYTES = 512 * 1024 * 1024
EXPORT_STREAM_DOWNLOAD_CAP_BYTES = 4 * 1024 * 1024 * 1024
LARGE_ARTIFACT_GUIDANCE_THRESHOLD_BYTES = 1024 * 1024 * 1024
_RESULT_EVENT_STAGES = (
    "first_restored_step", "training_completed", "steering_extracted", "model_exported", "weights_baked",
    "comparison_completed", "adapter_comparison_completed",
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def append_telemetry_event(events: list[dict[str, Any]], event: Mapping[str, Any]) -> None:
    """Keep recent progress and the latest result of each computation separately."""
    stage = event.get("stage")
    if stage in _RESULT_EVENT_STAGES:
        events[:] = [item for item in events if item.get("stage") != stage]
    events.append(dict(event))
    progress = [i for i, item in enumerate(events) if item.get("stage") not in _RESULT_EVENT_STAGES]
    if len(progress) > MAX_LIVE_TELEMETRY_EVENTS:
        del events[progress[0]]


def bounded_telemetry_events(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for event in events:
        append_telemetry_event(history, event)
    return history


def format_dataforge_event(stage: str, **fields: Any) -> str:
    """Format a structured ``DATAFORGE_EVENT:{...}`` stdout telemetry line."""
    clean_stage = require_text(stage, "stage", max_chars=128)
    payload: dict[str, Any] = {"stage": clean_stage, **fields}
    return f"{DATAFORGE_EVENT_PREFIX}{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"


def iter_physical_jsonl_lines(text: str) -> Iterator[str]:
    """Yield non-empty lines split strictly on physical ``\\n`` (stripping trailing ``\\r``).

    Unlike ``str.splitlines()``, Unicode line/paragraph separators (``U+2028``,
    ``U+2029``), vertical tabs, form feeds, and standalone ``\\r`` inside JSON
    string payloads are preserved intact.
    """
    for raw_line in text.split("\n"):
        line = raw_line.removesuffix("\r")
        if line.strip():
            yield line


def parse_dataforge_events(text: str) -> list[dict[str, Any]]:
    """Parse structured DATAFORGE_EVENT:{...} telemetry lines from runner output."""
    events: list[dict[str, Any]] = []
    for raw_line in iter_physical_jsonl_lines(text):
        line = raw_line.strip()
        if not line.startswith(DATAFORGE_EVENT_PREFIX):
            continue
        payload = line.removeprefix(DATAFORGE_EVENT_PREFIX).strip()
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    return events


def consume_dataforge_event_lines(
    buffer: str,
    chunk: str,
    *,
    flush: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Append a stdout chunk to ``buffer`` and return ``(remainder, parsed_events)``."""
    combined = buffer + chunk
    if flush:
        return "", parse_dataforge_events(combined)
    complete, separator, remainder = combined.rpartition("\n")
    if not separator:
        return combined, []
    return remainder, parse_dataforge_events(complete)


def to_jupyter_contents_path(remote_path: str, *, in_colab: bool) -> str:
    """Normalize a remote artifact path for Jupyter Contents API requests."""
    clean = remote_path.lstrip("/")
    if in_colab:
        return clean if clean.startswith("content/") else f"content/{clean}"
    return clean.removeprefix("content/")


def colab_launcher_path(remote_path: str, *, in_colab: bool) -> str:
    """Translate a Jupyter Contents path to a path relative to the runtime root."""
    parts = list(PurePosixPath(remote_path.lstrip("/")).parts)
    while parts and parts[0] == "content":
        parts.pop(0)
    if ".." in parts or "\x00" in remote_path:
        raise ValueError("Invalid launcher path")
    return str(PurePosixPath("/content" if in_colab else ".", *parts))


def render_colab_launcher_guard(remote_path: str, *, in_colab: bool) -> str:
    """Prepend to remote launcher code before Popen so missing uploads fail synchronously."""
    path = colab_launcher_path(remote_path, in_colab=in_colab)
    return (
        "from pathlib import Path\n"
        f"src = Path({path!r})\n"
        "if not src.is_file():\n"
        "    raise FileNotFoundError(f'Missing launcher script: {src}')\n"
    )


def _normalize_optional_sha256(raw: Any) -> str | None:
    """Return lowercase 64-char SHA-256 hex digest when valid, else ``None``."""
    if not isinstance(raw, str):
        return None
    clean = raw.strip().lower()
    if clean.startswith("sha256:"):
        clean = clean.removeprefix("sha256:").strip()
    return clean if _SHA256_HEX_RE.fullmatch(clean) else None


def build_large_artifact_guidance(
    remote_path: str,
    *,
    size_bytes: int | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Return Google Drive & Hugging Face Hub staging instructions for large Colab exports."""
    clean_remote = str(remote_path or "").strip()
    quoted_remote = shlex.quote(clean_remote or "<artifact_path>")
    drive_snippet = (
        "from google.colab import drive\n"
        "import shutil\n"
        "drive.mount('/content/drive')\n"
        f"shutil.copy2({clean_remote!r}, '/content/drive/MyDrive/')"
    )
    hf_hint = (
        "Use Studio Hugging Face Hub Push (Part 2E) or run in Colab: "
        f"huggingface-cli upload <repo_id> {quoted_remote}"
    )
    return {
        "remote_artifact_path": clean_remote,
        "size_bytes": size_bytes if isinstance(size_bytes, int) and not isinstance(size_bytes, bool) else None,
        "reason": reason,
        "recommended_channels": ["google_drive", "huggingface_hub"],
        "google_drive_snippet": drive_snippet,
        "huggingface_hub_hint": hf_hint,
    }


def extract_emitted_artifact_targets(
    events: Sequence[Mapping[str, Any]],
    *,
    max_direct_bytes: int | None = None,
    max_stream_bytes: int | None = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Collect emitted artifact ``(local_key, remote_path)`` pairs from telemetry events."""
    targets: list[tuple[str, str]] = []
    artifact_metadata: dict[str, dict[str, Any]] = {}
    completed_ev = next(
        (ev for ev in reversed(events) if isinstance(ev, Mapping) and ev.get("stage") == "training_completed"),
        {},
    )
    for local_key, remote_key in (
        ("adapter_zip_path", "adapter_zip_path"),
        ("training_summary_path", "summary_path"),
    ):
        val = completed_ev.get(remote_key)
        if isinstance(val, str) and val.strip():
            targets.append((local_key, val))

    ckpt_ev = next(
        (
            ev for ev in reversed(events)
            if isinstance(ev, Mapping)
            and ev.get("stage") in {"checkpoint_flushed", "checkpoint"}
            and isinstance(ev.get("checkpoint_zip_path"), str)
            and str(ev.get("checkpoint_zip_path") or "").strip()
        ),
        {},
    )
    if ckpt_ev:
        ckpt_zip = str(ckpt_ev["checkpoint_zip_path"]).strip()
        targets.append(("checkpoint_zip_path", ckpt_zip))
        ckpt_meta: dict[str, Any] = {}
        ckpt_size = ckpt_ev.get("checkpoint_zip_bytes")
        if type(ckpt_size) is int and ckpt_size >= 0:
            ckpt_meta["size_bytes"] = ckpt_size
        ckpt_sha = _normalize_optional_sha256(ckpt_ev.get("checkpoint_zip_sha256"))
        if ckpt_sha is not None:
            ckpt_meta["sha256"] = ckpt_sha
        if ckpt_meta:
            artifact_metadata["checkpoint_zip_path"] = ckpt_meta

    adapter_size = completed_ev.get("adapter_zip_bytes")
    if type(adapter_size) is int and adapter_size >= 0:
        artifact_metadata["adapter_zip_path"] = {"size_bytes": adapter_size}
    adapter_sha = _normalize_optional_sha256(completed_ev.get("adapter_zip_sha256"))
    if adapter_sha is not None:
        artifact_metadata.setdefault("adapter_zip_path", {})["sha256"] = adapter_sha

    extracted_ev = next(
        (ev for ev in reversed(events) if isinstance(ev, Mapping) and ev.get("stage") == "steering_extracted"),
        {},
    )
    vec_p = extracted_ev.get("vector_json_path")
    if isinstance(vec_p, str) and vec_p.strip():
        targets.append(("vector_json_path", vec_p))

    exported_ev = next(
        (ev for ev in reversed(events) if isinstance(ev, Mapping) and ev.get("stage") == "model_exported"),
        {},
    )
    modelfile_p = exported_ev.get("modelfile_path")
    if isinstance(modelfile_p, str) and modelfile_p.strip():
        targets.append(("modelfile_path", modelfile_p))
        mf_sha = _normalize_optional_sha256(exported_ev.get("modelfile_sha256"))
        if mf_sha is not None:
            artifact_metadata["modelfile_path"] = {"sha256": mf_sha}

    meta: dict[str, Any] = {
        "has_training_completed": bool(completed_ev),
        "has_model_exported": bool(exported_ev),
        "artifact_metadata": artifact_metadata,
    }
    export_p = exported_ev.get("artifact_path")
    raw_size = exported_ev.get("size_bytes")
    export_size = raw_size if isinstance(raw_size, int) and not isinstance(raw_size, bool) else None
    export_sha = _normalize_optional_sha256(exported_ev.get("sha256"))
    if isinstance(export_p, str) and export_p.strip():
        exp_meta: dict[str, Any] = {}
        if export_size is not None:
            exp_meta["size_bytes"] = export_size
        if export_sha is not None:
            exp_meta["sha256"] = export_sha
        if exp_meta:
            artifact_metadata["exported_model_path"] = exp_meta

        if max_direct_bytes is not None and export_size is not None and export_size > max_direct_bytes:
            meta["download_skipped_reason"] = "artifact_exceeds_512mib_direct_download_cap"
            meta["remote_artifact_path"] = export_p
            meta["large_artifact_guidance"] = build_large_artifact_guidance(
                export_p,
                size_bytes=export_size,
                reason="artifact_exceeds_512mib_direct_download_cap",
            )
        elif max_stream_bytes is not None and export_size is not None and export_size > max_stream_bytes:
            meta["download_skipped_reason"] = "artifact_exceeds_stream_download_cap"
            meta["remote_artifact_path"] = export_p
            meta["large_artifact_guidance"] = build_large_artifact_guidance(
                export_p,
                size_bytes=export_size,
                reason="artifact_exceeds_stream_download_cap",
            )
        else:
            targets.append(("exported_model_path", export_p))
            if export_size is not None and export_size >= LARGE_ARTIFACT_GUIDANCE_THRESHOLD_BYTES:
                meta["large_artifact_guidance"] = build_large_artifact_guidance(
                    export_p,
                    size_bytes=export_size,
                    reason="large_checkpoint_advisory",
                )
    return targets, meta
