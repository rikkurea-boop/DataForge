"""Subprocess and file adapter for the lm-evaluation-harness CLI."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

from dataforge_workbench.impact.eval_contract import (
    MAX_SAMPLES,
    _digest,
    _finite_score,
    _summarize,
    redact_provenance,
    validate_eval_run_payload,
)

_UNSAFE_ARG = re.compile(r"[\x00-\x1f\x7f;&|<>`$(){}\[\]\\*?!'\"#~]")
_UNSAFE_PATH_ARG = re.compile(r"[\x00-\x1f\x7f;&|<>`$(){}\[\]*?!'\"#~]")
_DEFAULT_MAX_BYTES = 32 * 1024 * 1024
_DEFAULT_METRICS = ("exact_match", "acc", "acc_norm", "score", "passed")
_DATE_SUFFIX = re.compile(r"_(\d{4}-\d{2}-\d{2}T[\d.-]+)$")


def detect_lm_eval_binary() -> list[str] | None:
    binary = shutil.which("lm_eval") or shutil.which("lm-eval")
    return [binary] if binary else None


def _argument(value, name: str, *, empty: bool = False, allow_backslash: bool = False) -> str:
    pattern = _UNSAFE_PATH_ARG if allow_backslash else _UNSAFE_ARG
    if not isinstance(value, str) or pattern.search(value) or value.lstrip().startswith("-"):
        raise ValueError(f"Unsafe {name} argument")
    if not empty and not value.strip():
        raise ValueError(f"Empty {name} argument")
    return value


def build_lm_eval_command(
    *, model, model_args, tasks, output_path, limit=None, batch_size="auto", log_samples=True,
    trust_remote_code=False,
) -> list[str]:
    """Build an argv list with no shell interpretation or remote-code opt-in."""
    if trust_remote_code is not False:
        raise ValueError("trust_remote_code must be False")
    if isinstance(model_args, Mapping):
        model_args = ",".join(f"{key}={value}" for key, value in model_args.items())
    model_args = _argument(model_args, "model_args", empty=True, allow_backslash=True)
    for arg in model_args.split(","):
        key, separator, value = arg.partition("=")
        if key.strip().lower() == "trust_remote_code" and (not separator or value.strip().lower() != "false"):
            raise ValueError("trust_remote_code must be False")

    if not isinstance(tasks, (str, list, tuple)):
        raise TypeError("tasks must be a comma-separated string or a sequence of task names")
    if not isinstance(output_path, (str, Path)) or type(batch_size) not in (int, str):
        raise ValueError("Invalid output_path or batch_size type")
    task_args = tasks.split(",") if isinstance(tasks, str) else tasks
    tasks_value = ",".join(_argument(task, "tasks") for task in task_args)
    args = [
        "--model", _argument(model, "model"),
        "--model_args", model_args,
        "--tasks", _argument(tasks_value, "tasks"),
        "--output_path", _argument(str(output_path), "output_path", allow_backslash=True),
        "--batch_size", _argument(str(batch_size), "batch_size"),
    ]
    if limit is not None:
        if _finite_score(limit, "limit") <= 0:
            raise ValueError("limit must be positive")
        args.extend(("--limit", str(limit)))
    if log_samples:
        args.append("--log_samples")
    return (detect_lm_eval_binary() or ["lm_eval"]) + args


def _bad_json_constant(_: str) -> None:
    raise ValueError("Non-finite number in report")


def _decode_json(text: str):
    return json.loads(text, parse_constant=_bad_json_constant, parse_float=lambda value: _finite_score(float(value)))


def _read_report(path: Path, max_bytes: int) -> str:
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    if not path.is_file():
        raise ValueError("Expected a report file")
    if path.stat().st_size > max_bytes:
        raise ValueError("Report file exceeds max_bytes")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Report file exceeds max_bytes")
    return data.decode("utf-8-sig")


def _jsonl_rows(text: str):
    for line in text.split("\n"):
        if line.strip():
            yield _decode_json(line)


def _result_paths(path: Path, *, include_generated: bool = False) -> list[Path]:
    if path.is_dir():
        paths = [*path.rglob("results_*.json"), *path.rglob("results.json")]
    elif path.suffix.lower() == ".jsonl":
        paths = [*path.parent.glob("results_*.json"), path.with_name("results.json")]
    elif path.suffix.lower() == ".json" and (include_generated or not path.is_file()):
        paths = [path, *path.parent.glob(f"{path.stem}_*.json")]
    else:
        paths = [path]
    return [item for item in paths if item.is_file()]


def _result_suffix(result: Path) -> str:
    dated = _DATE_SUFFIX.search(result.stem)
    if dated:
        return dated[1]
    return result.stem[8:] if result.stem.startswith("results_") else ""


def _pair_samples(result: Path, tasks: list[str], allow_undated: bool) -> dict[str, Path]:
    pairs = {}
    suffix = _result_suffix(result)
    for task in tasks:
        expected = []
        if suffix:
            expected.append(f"samples_{task}_{suffix}")
            if len(tasks) == 1:
                expected.append(f"samples_{suffix}")
        if allow_undated:
            expected.append(f"samples_{task}")
            if len(tasks) == 1:
                expected.append("samples")
        for stem in expected:
            # Keep report task names inside the results directory.
            if "/" not in stem and "\\" not in stem and (sample_path := result.with_name(f"{stem}.jsonl")).is_file():
                pairs[task] = sample_path
                break
    return pairs


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _metric(task_results: dict, metric_key: str | None) -> tuple[str | None, str | None]:
    if metric_key and "," in metric_key:
        metric, filter_name = metric_key.split(",", 1)
        return metric, filter_name
    keys = [
        key for key, value in task_results.items()
        if type(value) in (int, float, bool) and key != "sample_len" and "_stderr" not in key
    ]
    names = (metric_key,) if metric_key else (*_DEFAULT_METRICS, *(key.split(",")[0] for key in keys))
    for name in names:
        filters = sorted(key.split(",", 1)[1] for key in keys if key.startswith(f"{name},"))
        if filters:
            return name, "none" if "none" in filters else filters[0]
        if name in keys:
            return name, None
    return metric_key, None


def _harness_sample(row: dict, *, metric: str | None, threshold: float, prefix: str) -> dict:
    doc_id = row.get("doc_id", row.get("sample_id"))
    if type(doc_id) not in (int, str) or not str(doc_id).strip():
        raise ValueError("Harness sample is missing doc_id")
    prompt = row.get("prompt")
    if prompt is None:
        args = row.get("arguments")
        if isinstance(args, dict) and isinstance(args.get("gen_args_0"), dict):
            prompt = args["gen_args_0"].get("arg_0")
        elif isinstance(args, list) and args and isinstance(args[0], (list, tuple)) and args[0]:
            prompt = args[0][0]
        if prompt is None and isinstance(row.get("doc"), dict):
            prompt = row["doc"].get("prompt", row["doc"].get("question"))
    output = row.get("filtered_resps", row.get("output", row.get("resps")))
    while isinstance(output, list) and len(output) == 1:
        output = output[0]
    target = row.get("target", row.get("reference"))
    names = (metric,) if metric else _DEFAULT_METRICS
    name = next((name for name in names if name in row), None)
    if name is not None:
        value = row[name]
        score = float(value) if type(value) is bool else _finite_score(value, "sample metric")
    elif metric in (None, "exact_match") and output is not None and target is not None:
        score = float(_text(output) == _text(target))
    else:
        raise ValueError("Harness sample has no usable value for the selected metric")

    sample = {
        "sample_id": f"{prefix}{doc_id}",
        "score": score,
        "passed": score >= threshold,
        "output": _text(output),
    }
    if prompt is not None:
        sample["prompt"] = _text(prompt)
    if target is not None:
        sample["reference"] = _text(target)
    if isinstance(row.get("doc_hash"), str) and row["doc_hash"]:
        sample["sample_digest"] = row["doc_hash"]
    elif row.get("doc") is not None:
        sample["sample_digest"] = _digest(row["doc"])
    return sample


def _parse_lm_eval_result(
    path: Path, result_path: Path, *, task, metric_key, pass_threshold, split, max_bytes, read_samples,
) -> dict:
    threshold = _finite_score(pass_threshold, "pass_threshold")
    report = _decode_json(_read_report(result_path, max_bytes))
    results = report.get("results") if isinstance(report, dict) else None
    if not isinstance(results, dict) or not results or any(not isinstance(value, dict) for value in results.values()):
        raise ValueError("Expected lm_eval results by task")
    if task is not None and task not in results:
        raise ValueError("Requested task is missing from lm_eval results")
    siblings = _result_paths(result_path.with_name("samples.jsonl"))
    allow_undated = not _DATE_SUFFIX.search(result_path.stem) and len(set(siblings) | {result_path}) == 1
    pairs = _pair_samples(result_path, list(results), allow_undated) if read_samples else {}
    tasks = [task] if task is not None else sorted(results)
    if path.suffix.lower() == ".jsonl":
        tasks = [name for name in tasks if pairs.get(name) == path]
        if not tasks:
            raise ValueError("No matching lm_eval results for the sample file")

    samples = []
    metrics = {}
    sample_paths = []
    for name in tasks:
        metric, filter_name = _metric(results[name], metric_key)
        metrics[name] = {"metric": metric, "filter": filter_name}
        if name not in pairs:
            if read_samples:
                raise ValueError("Missing paired lm_eval sample file")
            continue
        sample_paths.append(str(pairs[name]))
        previous_count = len(samples)
        for row in _jsonl_rows(_read_report(pairs[name], max_bytes)):
            if not isinstance(row, dict) or not row.keys() & {"doc_id", "sample_id"}:
                raise ValueError("Expected a harness sample object with a doc_id")
            if filter_name is not None and row.get("filter", filter_name) != filter_name:
                continue
            if len(samples) == MAX_SAMPLES:
                raise ValueError(f"Report exceeds {MAX_SAMPLES} samples")
            samples.append(_harness_sample(
                row, metric=metric, threshold=threshold, prefix=f"{name}:" if len(tasks) > 1 else "",
            ))
        if len(samples) == previous_count:
            raise ValueError("No samples for the selected lm_eval metric filter")

    suite = {"harness": "lm_eval", "tasks": metrics, "pass_threshold": threshold}
    config = report.get("config", {})
    params = {"metrics": metrics, "pass_threshold": threshold, "harness_config": redact_provenance(config)}
    return validate_eval_run_payload({
        "eval_id": f"lm-eval-{_digest([report, samples])[:24]}",
        "suite_name": ",".join(tasks),
        "suite": suite,
        "eval_params": params,
        "split": split,
        "samples": samples,
        "summary": {**_summarize(samples), "harness_results": redact_provenance({name: results[name] for name in tasks})},
        "source_kind": "lm_eval_harness",
        "verification_tier": "VERIFIED_HARNESS",
        "contamination_status": "CONTAMINATION_UNKNOWN",
        "provenance": {
            "results_path": str(result_path), "sample_paths": sample_paths,
            "config": config, "report_format": "lm_eval",
        },
    })


def _parse_lm_eval_output(
    path: Path, *, task=None, metric_key=None, pass_threshold=0.5, split="held_out", max_bytes=_DEFAULT_MAX_BYTES,
    result_paths=None, read_samples=True,
) -> dict:
    paths = _result_paths(path) if result_paths is None else result_paths
    if not paths:
        raise ValueError("No lm_eval results JSON found")
    ordered = sorted(paths, key=lambda item: (item.stat().st_mtime_ns, item.as_posix()), reverse=True)
    if path.suffix.lower() == ".jsonl" and len(ordered) > 1:
        ordered = [item for item in ordered if (suffix := _result_suffix(item)) and path.stem.endswith(f"_{suffix}")]
        if not ordered:
            raise ValueError("No matching lm_eval results for the sample file")
    return _parse_lm_eval_result(
        path, ordered[0], task=task, metric_key=metric_key, pass_threshold=pass_threshold, split=split,
        max_bytes=max_bytes, read_samples=read_samples,
    )


def parse_lm_eval_output(path, *, task=None, metric_key=None, pass_threshold=0.5, split="held_out") -> dict:
    return _parse_lm_eval_output(Path(path), task=task, metric_key=metric_key, pass_threshold=pass_threshold, split=split)


def _file_stamp(path: Path) -> tuple[int, int, int]:
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def run_lm_eval_harness(
    *, model, model_args, tasks, output_path, limit=None, batch_size="auto", log_samples=True,
    trust_remote_code=False, task=None, metric_key=None, pass_threshold=0.5, split="held_out", runner=None,
) -> dict:
    """Run an evaluation and parse results newly written by the runner."""
    command = build_lm_eval_command(
        model=model, model_args=model_args, tasks=tasks, output_path=output_path, limit=limit,
        batch_size=batch_size, log_samples=log_samples, trust_remote_code=trust_remote_code,
    )
    path = Path(output_path)
    prior = {item: _file_stamp(item) for item in _result_paths(path, include_generated=True)}
    completed = subprocess.run(command, check=False) if runner is None else runner(command)
    returncode = completed if type(completed) is int else getattr(completed, "returncode", 0)
    if returncode:
        raise RuntimeError(f"lm_eval failed with exit code {returncode}")
    results = [item for item in _result_paths(path, include_generated=True) if prior.get(item) != _file_stamp(item)]
    return _parse_lm_eval_output(
        path, task=task, metric_key=metric_key, pass_threshold=pass_threshold, split=split,
        result_paths=results, read_samples=log_samples,
    )
