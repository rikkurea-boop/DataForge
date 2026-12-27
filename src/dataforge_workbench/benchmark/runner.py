"""Every attempt counts. Timing separates model load, first request, and subsequent requests.

Cold/warm phase labels reflect scheduled loop order only, never verified model load or cache state.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, fields
from http.client import HTTPConnection
from statistics import median

from ..impact.eval_contract import redact_provenance
from ..studio.runtime_telemetry import (
    EffectiveRuntime,
    build_runtime_attestation,
    normalize_memory_telemetry,
)
from .report import hardware_matrix
from .schema import BenchmarkSpec, endpoint_target

_METRICS = ("latency_ms", "ttft_ms", "prefill_tok_per_s", "decode_tok_per_s")
_MAX_RESPONSE_BYTES = 4_194_304
_OBSERVATIONS = {
    "runtime_version", "machine_profile", "disk_bytes", "backend_actual",
    "kv_cache_dtype_actual", "gpu_layers_actual", "context_actual", "chat_template_source",
    "adapter_digest", "fallback_reason", "peak_rss_mb", "peak_vram_mb", "memory_source",
    "query_failed", "free_vram_mb", "total_vram_mb",
}


def _observations(data):
    return {key: data[key] for key in _OBSERVATIONS.intersection(data) if data[key] is not None}


def _text(value):
    return redact_provenance(value.strip()) if isinstance(value, str) and value.strip() else None


def _sanitize_api_key(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or any(ch in value for ch in ("\r", "\n", "\0")):
        raise ValueError("Invalid api_key")
    stripped = value.strip()
    return stripped or None


def _nonnegative_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _extract_content_text(data: dict) -> tuple[bool, str | None]:
    if "content" in data:
        val = data.get("content")
        return True, val if isinstance(val, str) else None
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict) and "content" in msg:
            val = msg.get("content")
            return True, val if isinstance(val, str) else None
    return False, None


def _parse_json_response(raw: bytes) -> dict:
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("error"):
        raise ValueError("Completion failed")
    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise TypeError("Invalid completion")
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return {
        "ok": True,
        **_observations(data),
        "content": content,
        "served_model_id": data.get("model"),
        "model_sha256": data.get("model_sha256"),
        "prefill_tok_per_s": timings.get("prompt_per_second"),
        "decode_tok_per_s": timings.get("predicted_per_second"),
        "ttft_ms": data.get("ttft_ms"),
        "prompt_tokens": _nonnegative_int(usage.get("prompt_tokens")),
        "completion_tokens": _nonnegative_int(usage.get("completion_tokens")),
    }


def _parse_sse_response(response, first_line: bytes, start_ns: int) -> dict:
    total_bytes = len(first_line)
    content_parts: list[str] = []
    ttft_ms: float | None = None
    served_model_id = None
    model_sha256 = None
    prefill_tok_per_s = None
    decode_tok_per_s = None
    prompt_tokens = None
    completion_tokens = None
    observations = {}
    data_buffer: list[str] = []

    def consume_payload(payload_text: str) -> bool:
        nonlocal ttft_ms, served_model_id, model_sha256
        nonlocal prefill_tok_per_s, decode_tok_per_s
        nonlocal prompt_tokens, completion_tokens
        stripped = payload_text.strip()
        if not stripped:
            return False
        if stripped == "[DONE]":
            return True
        chunk = json.loads(stripped)
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise ValueError("Completion failed")
        observations.update(_observations(chunk))
        if isinstance(chunk.get("model"), str):
            served_model_id = chunk["model"]
        if isinstance(chunk.get("model_sha256"), str):
            model_sha256 = chunk["model_sha256"]
        timings = chunk.get("timings")
        if isinstance(timings, dict):
            if timings.get("prompt_per_second") is not None:
                prefill_tok_per_s = timings["prompt_per_second"]
            if timings.get("predicted_per_second") is not None:
                decode_tok_per_s = timings["predicted_per_second"]
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            pt = _nonnegative_int(usage.get("prompt_tokens"))
            ct = _nonnegative_int(usage.get("completion_tokens"))
            if pt is not None:
                prompt_tokens = pt
            if ct is not None:
                completion_tokens = ct
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            delta = choice.get("delta")
            msg = choice.get("message")
            piece = None
            if isinstance(delta, dict) and "content" in delta:
                piece = delta.get("content")
            elif isinstance(msg, dict) and "content" in msg:
                piece = msg.get("content")
            if isinstance(piece, str) and piece != "":
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter_ns() - start_ns) / 1e6
                content_parts.append(piece)
        if ttft_ms is None and chunk.get("ttft_ms") is not None:
            ttft_ms = chunk.get("ttft_ms")
        return False

    current_line = first_line
    while current_line:
        text_line = current_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if text_line == "":
            if data_buffer:
                done = consume_payload("\n".join(data_buffer))
                data_buffer.clear()
                if done:
                    break
        elif text_line.startswith("data:"):
            payload = text_line[5:].lstrip()
            if payload == "[DONE]":
                if data_buffer:
                    consume_payload("\n".join(data_buffer))
                    data_buffer.clear()
                break
            data_buffer.append(payload)
            if len(data_buffer) == 1:
                try:
                    done = consume_payload(payload)
                except json.JSONDecodeError:
                    pass
                else:
                    data_buffer.clear()
                    if done:
                        break
        remaining = _MAX_RESPONSE_BYTES - total_bytes
        if remaining <= 0:
            if response.read(1):
                raise ValueError("Oversized completion")
            break
        current_line = response.readline(remaining + 1)
        total_bytes += len(current_line)
        if total_bytes > _MAX_RESPONSE_BYTES:
            raise ValueError("Oversized completion")

    if data_buffer:
        consume_payload("\n".join(data_buffer))

    return {
        "ok": True,
        **observations,
        "content": "".join(content_parts),
        "served_model_id": served_model_id,
        "model_sha256": model_sha256,
        "prefill_tok_per_s": prefill_tok_per_s,
        "decode_tok_per_s": decode_tok_per_s,
        "ttft_ms": ttft_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def _http(endpoint, request, *, api_key: str | None = None):
    # Direct numeric connection: no proxy settings, DNS or redirect following.
    host, port, path = endpoint_target(endpoint)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    connection = HTTPConnection(host, port, timeout=120)
    try:
        start_ns = time.perf_counter_ns()
        connection.request("POST", path, json.dumps(request), headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("Endpoint error")
        content_type = (response.getheader("Content-Type") or "").lower()
        first_line = response.readline(_MAX_RESPONSE_BYTES + 1)
        if len(first_line) > _MAX_RESPONSE_BYTES:
            raise ValueError("Oversized completion")
        is_sse = "text/event-stream" in content_type or first_line.lstrip().startswith(
            (b"data:", b"event:", b"id:", b"retry:", b":")
        )
        if is_sse:
            return _parse_sse_response(response, first_line, start_ns)
        rest = response.read(_MAX_RESPONSE_BYTES - len(first_line) + 1)
        raw = first_line + rest
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ValueError("Oversized completion")
        return _parse_json_response(raw)
    finally:
        connection.close()


def _number(value):
    return value if type(value) in (int, float) and 0 <= value < math.inf else None


def _trial(spec, request, transport, *, api_key: str | None = None):
    start = time.perf_counter_ns()
    try:
        data = (
            transport(request)
            if transport is not None
            else _http(spec.endpoint, request, api_key=api_key)
        )
        if not isinstance(data, dict):
            raise TypeError("Invalid trial response")
    except Exception as exc:  # noqa: BLE001 - each transport failure is a trial
        # Never serialize exception messages containing local paths or credentials.
        data = {"error": type(exc).__name__}
    elapsed = (time.perf_counter_ns() - start) / 1e6
    metrics = {key: _number(data.get(key)) for key in _METRICS}
    error = None
    if (
        not data
        or data.get("error")
        or data.get("ok", True) is not True
        or data.get("success", True) is not True
        or data.get("completed", True) is not True
    ):
        error = "transport_error"
    if metrics["latency_ms"] is None:
        if "latency_ms" in data:
            error = "invalid_latency"
        metrics["latency_ms"] = elapsed
    has_content, content_text = _extract_content_text(data)
    if error is None and has_content and (not isinstance(content_text, str) or not content_text.strip()):
        error = "empty_completion"
    observed = data.get("model_sha256")
    if not isinstance(observed, str) or not re.fullmatch("[0-9a-f]{64}", observed):
        observed = None
    if spec.model_sha256 is not None and observed != spec.model_sha256:
        error = "unverified_model_digest"
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_tokens = _nonnegative_int(data.get("prompt_tokens"))
    if prompt_tokens is None:
        prompt_tokens = _nonnegative_int(usage.get("prompt_tokens"))
    completion_tokens = _nonnegative_int(data.get("completion_tokens"))
    if completion_tokens is None:
        completion_tokens = _nonnegative_int(usage.get("completion_tokens"))
    memory = normalize_memory_telemetry(
        peak_rss_mb=data.get("peak_rss_mb"),
        peak_vram_mb=data.get("peak_vram_mb"),
        source=data.get("memory_source"),
        free_vram_mb=data.get("free_vram_mb"),
        total_vram_mb=data.get("total_vram_mb"),
        query_failed=data.get("query_failed") is True,
    )
    served = data.get("served_model_id")
    effective = EffectiveRuntime(
        served if isinstance(served, str) and served else "unknown",
        observed,
        backend_actual=data.get("backend_actual"),
        kv_cache_dtype_actual=data.get("kv_cache_dtype_actual"),
        gpu_layers_actual=_nonnegative_int(data.get("gpu_layers_actual")),
        context_actual=_nonnegative_int(data.get("context_actual")),
        chat_template_source=_text(data.get("chat_template_source")),
        adapter_digest=_text(data.get("adapter_digest")),
        fallback_reason=_text(data.get("fallback_reason")),
    )
    return {
        **metrics,
        "disk_bytes": _nonnegative_int(data.get("disk_bytes")),
        "runtime_version": _text(data.get("runtime_version")) or "unknown",
        "machine_profile": _text(data.get("machine_profile")) or "unknown",
        "kv_cache_requested": spec.requested_runtime.kv_cache_dtype_requested,
        "kv_cache_effective": effective.kv_cache_dtype_actual,
        "error": error,
        "completed": error is None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "peak_rss_mb": memory.peak_rss_mb,
        "peak_vram_mb": memory.peak_vram_mb,
        "memory_status": memory.status,
        "runtime_attestation": build_runtime_attestation(
            spec.requested_runtime, effective, memory
        ),
    }


def _stats(runs):
    def values(field):
        return [row[field] for row in runs if row[field] is not None]

    completed = sum(row["completed"] for row in runs)
    stats = {
        "completed_count": completed,
        "error_count": len(runs) - completed,
        "p95_latency_ms": sorted(values("latency_ms"))[math.ceil(0.95 * len(runs)) - 1],
    }
    for key in _METRICS:
        measured = values(key)
        stats["median_" + key] = median(measured) if measured else None
    for key in ("peak_rss_mb", "peak_vram_mb"):
        stats[key] = max(values(key), default=None)
    return stats


def _phase_summary(runs):
    completed_runs = [row for row in runs if row["completed"]]
    failed_count = len(runs) - len(completed_runs)

    def values(rows, field):
        return [row[field] for row in rows if row.get(field) is not None]

    latencies = sorted(values(completed_runs, "latency_ms"))
    summary = {
        "total_count": len(runs),
        "completed_count": len(completed_runs),
        "failed_count": failed_count,
        "p95_latency_ms": (
            latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None
        ),
    }
    for key in _METRICS:
        measured = values(completed_runs, key)
        summary["median_" + key] = median(measured) if measured else None
    for key in ("prompt_tokens", "completion_tokens"):
        measured = values(completed_runs, key)
        summary["median_" + key] = median(measured) if measured else None
    for key in ("peak_rss_mb", "peak_vram_mb"):
        summary[key] = max(values(runs, key), default=None)
    return summary


def _validated_load_time_ms(value: object) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("Invalid load_time_ms")
    return float(value)


def run_benchmark(
    spec: BenchmarkSpec,
    transport=None,
    api_key: str | None = None,
    *,
    load_time_ms: float | None = None,
) -> dict:
    """Inject transport(request_dict) returning metrics in ms, tokens/s and MB.

    An optional baseline label identifies this engine's bundle for paired comparison.
    Use the same spec with another endpoint and label for the second engine.
    Pass load_time_ms only when model load duration was explicitly measured;
    leave it None when the server was already loaded or load duration is unknown.
    """
    if callable(spec.endpoint):
        if transport is not None:
            raise ValueError("Provide only one transport")
        transport = spec.endpoint
    resolved_load_time_ms = _validated_load_time_ms(load_time_ms)
    raw_key = api_key if api_key is not None else getattr(spec, "api_key", None)
    if raw_key is None:
        raw_key = os.environ.get("DATAFORGE_API_KEY")
    resolved_key = _sanitize_api_key(raw_key)
    params = {"temperature": 0, "seed": 0, "max_tokens": 128, "stream": True}
    runs = []
    request_order = 0
    for phase, count in (("cold", spec.cold_runs), ("warm", spec.warm_runs)):
        for repeat in range(count):
            for index, prompt in enumerate(spec.prompts):
                request = {
                    **params,
                    "model": spec.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                }
                result = _trial(spec, request, transport, api_key=resolved_key)
                runs.append(
                    {
                        "phase": phase,
                        "request_order": request_order,
                        "request_stage": (
                            "first_request"
                            if request_order == 0
                            else "subsequent_request"
                        ),
                        "repeat": repeat,
                        "prompt_index": index,
                        **result,
                    }
                )
                request_order += 1
    first_run = runs[0] if runs else None
    subsequent_runs = runs[1:]
    completed_subsequent = [r for r in subsequent_runs if r["completed"]]
    subsequent_latencies = [
        r["latency_ms"] for r in completed_subsequent if r["latency_ms"] is not None
    ]
    first_request_ms = (
        first_run["latency_ms"]
        if first_run is not None and first_run["completed"]
        else None
    )
    cold_summary = {
        **_phase_summary([r for r in runs if r["phase"] == "cold"]),
        "phase_semantics": "order_only",
        "includes_model_load": False,
    }
    warm_summary = {
        **_phase_summary([r for r in runs if r["phase"] == "warm"]),
        "phase_semantics": "order_only",
        "includes_model_load": False,
    }
    timing_breakdown = {
        "load_time_ms": resolved_load_time_ms,
        "load_time_status": (
            "measured" if resolved_load_time_ms is not None else "unmeasured"
        ),
        "first_request_ms": first_request_ms,
        "first_request_status": (
            "measured"
            if first_request_ms is not None
            else ("failed" if first_run is not None else "unmeasured")
        ),
        "subsequent_request_ms": (
            median(subsequent_latencies) if subsequent_latencies else None
        ),
        "subsequent_request_latencies_ms": subsequent_latencies,
        "subsequent_request_count": len(subsequent_runs),
        "subsequent_completed_count": len(completed_subsequent),
        "subsequent_summary": _phase_summary(subsequent_runs),
        "phase_labels_are_order_only": True,
    }
    workload = {
        f.name: getattr(spec, f.name)
        for f in fields(spec)
        if f.name != "api_key"
    }
    workload["requested_runtime"] = asdict(spec.requested_runtime)
    if transport is not None:
        workload["endpoint"] = "injected"
    workload["prompts"] = list(spec.prompts)
    return {
        "schema": "dataforge.benchmark.bundle.v1",
        "spec": workload,
        "params": params,
        "all_runs": runs,
        "hardware_matrix": hardware_matrix(runs),
        "stats": _stats(runs),
        "timing_breakdown": timing_breakdown,
        "cold_summary": cold_summary,
        "warm_summary": warm_summary,
        "failed_count": sum(1 for r in runs if not r["completed"]),
    }
