"""Eval Lab data contracts for rubric suites and experiment comparisons."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from pathlib import PurePosixPath, PureWindowsPath
from re import _constants as sre
from re import _parser as sre_parser
from sys import float_info
from typing import Any, Literal, Self

from .eval_provenance import compute_eval_provenance, compute_rubric_digest
from .models import (
    VALID_EXECUTION_MODES,
    StudioError,
    StudioRunRecord,
    has_parent_traversal,
    require_text,
    stable_digest,
    utc_now_iso,
)
from .schema_budget import SchemaWorkBudget
from .speech_metrics import (
    _MAX_TEXT_CHARS,
    _MAX_WORDS,
    _error_rate,
    _SpeechMetric,
    _SpeechResult,
    _SpeechWork,
    _summarize_speech_metrics,
)
from .speech_normalization import SPEECH_NORMALIZATION_PROFILES

_SPEECH_RULE_METRICS: dict[str, _SpeechMetric] = {"max_wer": "wer", "max_cer": "cer"}
_SPEECH_MAX_UNITS = {"wer": _MAX_WORDS, "cer": _MAX_TEXT_CHARS}
EVAL_RUBRIC_RULE_KINDS = frozenset({
    "exact_match", "contains", "not_contains", "regex", "json_valid",
    "json_schema", "min_length", "max_length", "token_overlap", "word_count", *_SPEECH_RULE_METRICS,
})
MAX_RULES = 50
MAX_SAMPLES = 500
MAX_SAMPLE_CHARS = 65536
MAX_REGEX_CHARS = 512
_MAX_SUITE_REGEX_WORK = 16_000_000
_MAX_SCHEMA_DEPTH = 16
_REPEAT_OPS = (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT)


def _invalid(field_name: str) -> StudioError:
    return StudioError("DF618", f"Invalid Eval Lab field: {field_name}")


def _text(value: object, name: str, *, optional: bool = False, max_chars: int = MAX_SAMPLE_CHARS) -> None:
    if optional:
        if not isinstance(value, str) or len(value) > max_chars or "\x00" in value:
            raise _invalid(name)
    else:
        require_text(value, name, max_chars=max_chars)
        if isinstance(value, str) and len(value) > max_chars:
            raise _invalid(name)


def _number(value: object, name: str, low: float = -float("inf"), high: float = float("inf")) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not -float_info.max <= value <= float_info.max
        or not low <= value <= high
    ):
        raise _invalid(name)


def _validate_speech_expectations(expectations: object) -> None:
    if not isinstance(expectations, dict) or expectations.keys() - _SPEECH_RULE_METRICS.values():
        raise _invalid("speech_expectations")
    for metric, check in expectations.items():
        name = f"speech_expectations {metric}"
        if not isinstance(check, dict) or check.keys() != {"value", "threshold", "passed"}:
            raise _invalid(name)
        _number(check["value"], f"{name} value", 0, float(_SPEECH_MAX_UNITS[metric]))
        _number(check["threshold"], f"{name} threshold", 0, 2)
        if check["passed"] is not bool(check["value"] <= check["threshold"]):
            raise _invalid(f"{name} passed")


def _validate_speech_report(report: object, *, sample_count: int, grouped: bool = False) -> None:
    if not isinstance(report, dict):
        raise _invalid("speech_metrics report")
    allowed = {"total_samples", "normalization_config"}
    total = report.get("total_samples")
    if type(total) is not int or not 0 <= total <= sample_count:
        raise _invalid("speech_metrics total_samples")
    config = report.get("normalization_config")
    base_config_keys = {"lowercase", "strip_punctuation", "collapse_whitespace", "nfkc", "strip_spaces"}
    if not isinstance(config, dict):
        raise _invalid("speech_metrics normalization_config")
    extra_keys = config.keys() - base_config_keys
    if (
        not base_config_keys.issubset(config.keys())
        or extra_keys - {"profile"}
        or not all(type(config[key]) is bool for key in base_config_keys)
        or (
            "profile" in config
            and (not isinstance(config["profile"], str) or config["profile"] not in SPEECH_NORMALIZATION_PROFILES)
        )
    ):
        raise _invalid("speech_metrics normalization_config")
    if grouped:
        allowed.add("rule_ids")
        rule_ids = report.get("rule_ids")
        if not isinstance(rule_ids, list) or len(rule_ids) > MAX_RULES:
            raise _invalid("speech_metrics rule_ids")
        for rule_id in rule_ids:
            require_text(rule_id, "speech_metrics rule_ids", max_chars=128)

    has_metric = False
    for metric, unit in (("wer", "word"), ("cer", "char")):
        corpus_key, mean_key = f"corpus_{metric}", f"mean_sample_{metric}"
        ref_key, edits_key = f"total_ref_{unit}s", f"total_{unit}_edits"
        keys = (corpus_key, mean_key, ref_key, edits_key)
        if report.keys().isdisjoint(keys):
            continue
        has_metric = True
        allowed.update(keys)
        max_units = _SPEECH_MAX_UNITS[metric]
        max_count = total * max_units
        for key in (ref_key, edits_key):
            count = report.get(key)
            if type(count) is not int or not 0 <= count <= max_count:
                raise _invalid(f"speech_metrics {key}")
        _number(report.get(corpus_key), f"speech_metrics {corpus_key}", 0, float(max_count))
        _number(report.get(mean_key), f"speech_metrics {mean_key}", 0, float(max_units) if total else 0.0)
        edits = report[edits_key]
        ref_count = report[ref_key]
        corpus_rate = report[corpus_key]
        expected_corpus = _error_rate(edits, ref_count)
        corpus_matches = (
            math.isclose(corpus_rate, expected_corpus, rel_tol=1e-9, abs_tol=0.0)
            if edits and ref_count else corpus_rate == expected_corpus
        )
        if not corpus_matches:
            raise _invalid(f"speech_metrics {corpus_key}")
        mean_rate = report[mean_key]
        if edits == 0:
            valid_mean = mean_rate == 0.0
        elif ref_count == 0:
            # A metric may be measured on only a subset of the report's samples.
            valid_mean = any(
                1 <= (nonempty := round(mean_rate * measured)) <= min(measured, edits)
                and math.isclose(mean_rate, nonempty / measured, rel_tol=1e-9, abs_tol=0.0)
                for measured in range(1, total + 1)
            )
        else:
            valid_mean = mean_rate > 0.0
        if not valid_mean:
            raise _invalid(f"speech_metrics {mean_key}")
        if total == 1 and not math.isclose(mean_rate, corpus_rate, rel_tol=1e-9, abs_tol=0.0):
            raise _invalid(f"speech_metrics {mean_key}")
    if not has_metric or report.keys() != allowed:
        raise _invalid("speech_metrics report")


def _validate_speech_metrics(metrics: object, *, sample_count: int) -> None:
    if isinstance(metrics, dict) and "groups" in metrics:
        groups = metrics["groups"]
        if metrics.keys() != {"groups"} or not isinstance(groups, list) or not 1 <= len(groups) <= MAX_RULES + 1:
            raise _invalid("speech_metrics groups")
        for report in groups:
            _validate_speech_report(report, sample_count=sample_count, grouped=True)
    else:
        _validate_speech_report(metrics, sample_count=sample_count)


def _items(
    value: object, name: str, item_type: type, *, minimum: int = 0, maximum: int | None = None,
) -> None:
    if (
        not isinstance(value, tuple) or len(value) < minimum
        or (maximum is not None and len(value) > maximum)
        or not all(isinstance(item, item_type) for item in value)
    ):
        raise _invalid(name)


def validate_eval_adapter_path(value: str) -> None:
    if (
        not isinstance(value, str)
        or "\x00" in value
        or has_parent_traversal(value)
        or not (PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute())
    ):
        raise _invalid("adapter_path")


@dataclass(frozen=True)
class _EvalContract:
    """Convert tuple fields to JSON arrays, restoring nested records on read."""

    def to_dict(self) -> dict[str, Any]:
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def _from_dict(cls, raw: Mapping[str, Any], **tuple_fields: type[_EvalContract] | None) -> Self:
        if not isinstance(raw, Mapping):
            raise _invalid(cls.__name__)
        data = dict(raw)
        for key, model in tuple_fields.items():
            if isinstance(data.get(key), (list, tuple)):
                maximum = {"rules": MAX_RULES, "samples": MAX_SAMPLES}.get(key)
                if maximum is not None and len(data[key]) > maximum:
                    raise _invalid(key)
                data[key] = tuple(
                    item if model is None or isinstance(item, model) else model.from_dict(item)
                    for item in data[key]
                )
        try:
            return cls(**data)
        except TypeError:
            raise _invalid(cls.__name__) from None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Self:
        return cls._from_dict(raw)


@dataclass(frozen=True)
class EvalRubricRule(_EvalContract):
    rule_id: str
    kind: str
    weight: float = 1.0
    target: str | None = None
    schema: dict[str, Any] | None = None
    threshold: float | None = None
    case_sensitive: bool = False
    description: str = ""
    lowercase: bool | None = None
    strip_punctuation: bool | None = None
    normalization_profile: str | None = None

    def __post_init__(self) -> None:
        require_text(self.rule_id, "rule_id", max_chars=128)
        if not isinstance(self.kind, str) or self.kind not in EVAL_RUBRIC_RULE_KINDS:
            raise _invalid("kind")
        _number(self.weight, "weight", low=0)
        if self.target is not None:
            limit = MAX_REGEX_CHARS if self.kind == "regex" else MAX_SAMPLE_CHARS
            _text(self.target, "target", optional=True, max_chars=limit)
        if self.schema is not None and not isinstance(self.schema, dict):
            raise _invalid("schema")
        if self.kind in _SPEECH_RULE_METRICS:
            _number(self.threshold, f"{self.kind} threshold", 0, 2)
        elif self.threshold is not None:
            _number(self.threshold, "threshold", low=0)
        for name in ("lowercase", "strip_punctuation"):
            value = getattr(self, name)
            if value is not None and (self.kind not in _SPEECH_RULE_METRICS or type(value) is not bool):
                raise _invalid(name)
        if self.normalization_profile is not None and (
            self.kind not in _SPEECH_RULE_METRICS
            or not isinstance(self.normalization_profile, str)
            or self.normalization_profile not in SPEECH_NORMALIZATION_PROFILES
        ):
            raise _invalid("normalization_profile")
        if not isinstance(self.case_sensitive, bool):
            raise _invalid("case_sensitive")
        _text(self.description, "description", optional=True)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        for name in ("lowercase", "strip_punctuation", "normalization_profile"):
            if data[name] is None:
                del data[name]
        return data


@dataclass(frozen=True)
class EvalRubricSpec(_EvalContract):
    rubric_id: str
    name: str
    rules: tuple[EvalRubricRule, ...]
    pass_threshold: float = 70.0

    def __post_init__(self) -> None:
        require_text(self.rubric_id, "rubric_id", max_chars=128)
        require_text(self.name, "name", max_chars=256)
        _items(self.rules, "rules", EvalRubricRule, minimum=1, maximum=MAX_RULES)
        if len({rule.rule_id.strip() for rule in self.rules}) != len(self.rules):
            raise _invalid("rules")
        _number(self.pass_threshold, "pass_threshold", 0, 100)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "rules": [rule.to_dict() for rule in self.rules]}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Self:
        return cls._from_dict(raw, rules=EvalRubricRule)


@dataclass(frozen=True)
class EvalSampleScore(_EvalContract):
    sample_id: str
    prompt: str
    output: str
    reference: str = ""
    score: float = 0.0
    passed: bool = False
    rule_scores: tuple[dict[str, Any], ...] = ()
    speech_expectations: dict[str, Any] | None = None
    reference_missing: bool | None = None

    def __post_init__(self) -> None:
        require_text(self.sample_id, "sample_id", max_chars=128)
        _text(self.prompt, "prompt")
        _text(self.output, "output", optional=True)
        _text(self.reference, "reference", optional=True)
        if self.reference_missing is not None and (self.reference_missing is not True or self.reference != ""):
            raise _invalid("reference_missing")
        _number(self.score, "score", 0, 100)
        if not isinstance(self.passed, bool):
            raise _invalid("passed")
        _items(self.rule_scores, "rule_scores", dict, maximum=MAX_RULES)
        for detail in self.rule_scores:
            for key, value in detail.items():
                if key in {"score", "weight"} or isinstance(value, float):
                    _number(value, f"rule_scores {key}")
                if key == "passed" and type(value) is not bool:
                    raise _invalid("rule_scores passed")
                if isinstance(value, (dict, list, tuple)):
                    try:
                        json.dumps(value, allow_nan=False)
                    except (TypeError, ValueError, RecursionError):
                        raise _invalid(f"rule_scores {key}") from None
        if self.speech_expectations is not None:
            _validate_speech_expectations(self.speech_expectations)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        for name in ("speech_expectations", "reference_missing"):
            if data[name] is None:
                del data[name]
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Self:
        return cls._from_dict(raw, rule_scores=None)


@dataclass(frozen=True)
class EvalSuiteRequest(_EvalContract):
    suite_name: str
    rubric: EvalRubricSpec
    run_id: str | None = None
    adapter_path: str | None = None
    samples: tuple[dict[str, Any], ...] = ()
    execution_mode: str | None = None
    runtime_spec: str | None = None

    def __post_init__(self) -> None:
        require_text(self.suite_name, "suite_name", max_chars=256)
        if not isinstance(self.rubric, EvalRubricSpec):
            raise _invalid("rubric")
        if self.run_id is not None:
            require_text(self.run_id, "run_id", max_chars=128)
        if self.adapter_path is not None:
            validate_eval_adapter_path(self.adapter_path)
        _items(self.samples, "samples", dict, maximum=MAX_SAMPLES)
        if not (self.samples or self.run_id or self.adapter_path):
            raise _invalid("samples, run_id or adapter_path")
        if self.execution_mode is not None and self.execution_mode not in VALID_EXECUTION_MODES:
            raise _invalid("execution_mode")
        if self.runtime_spec is not None:
            require_text(self.runtime_spec, "runtime_spec", max_chars=128)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "rubric": self.rubric.to_dict()}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Self:
        if not isinstance(raw, Mapping):
            raise _invalid(cls.__name__)
        rubric = raw.get("rubric")
        if not isinstance(rubric, EvalRubricSpec):
            rubric = EvalRubricSpec.from_dict(rubric)
        return cls._from_dict({**raw, "rubric": rubric}, samples=None)


@dataclass(frozen=True)
class EvalSuiteResult(_EvalContract):
    eval_id: str
    suite_name: str
    rubric_id: str
    run_id: str | None
    adapter_path: str | None
    overall_score: float
    pass_rate: float
    sample_count: int
    passed_count: int
    samples: tuple[EvalSampleScore, ...]
    created_at: str = field(default_factory=utc_now_iso)
    artifact_path: str = ""
    speech_metrics: dict[str, Any] | None = None
    rubric_digest: str | None = None
    provenance: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("eval_id", "suite_name", "rubric_id", "created_at"):
            require_text(getattr(self, name), name, max_chars=256)
        if self.run_id is not None:
            require_text(self.run_id, "run_id", max_chars=128)
        if self.adapter_path is not None:
            validate_eval_adapter_path(self.adapter_path)
        _number(self.overall_score, "overall_score", 0, 100)
        _number(self.pass_rate, "pass_rate", 0, 1)
        _items(self.samples, "samples", EvalSampleScore, maximum=MAX_SAMPLES)
        if (
            type(self.sample_count) is not int
            or type(self.passed_count) is not int
            or self.sample_count != len(self.samples)
            or self.passed_count != sum(sample.passed for sample in self.samples)
        ):
            raise _invalid("sample_count or passed_count")
        _text(self.artifact_path, "artifact_path", optional=True)
        if self.speech_metrics is not None:
            _validate_speech_metrics(self.speech_metrics, sample_count=self.sample_count)
        if self.rubric_digest is not None:
            require_text(self.rubric_digest, "rubric_digest", max_chars=256)
        if self.provenance is not None:
            if not isinstance(self.provenance, dict):
                raise _invalid("provenance")
            try:
                json.dumps(self.provenance, allow_nan=False)
            except (TypeError, ValueError, RecursionError):
                raise _invalid("provenance") from None

    def to_dict(self) -> dict[str, Any]:
        data = {**super().to_dict(), "samples": [sample.to_dict() for sample in self.samples]}
        for optional_key in ("speech_metrics", "rubric_digest", "provenance"):
            if getattr(self, optional_key) is None:
                del data[optional_key]
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Self:
        return cls._from_dict(raw, samples=EvalSampleScore)


@dataclass(frozen=True)
class ExperimentMetricDelta(_EvalContract):
    metric: str
    baseline_value: Any
    candidate_value: Any
    delta: float | None = None
    pct_delta: float | None = None
    direction: Literal["improved", "regressed", "unchanged", "unknown"] = "unknown"

    def __post_init__(self) -> None:
        require_text(self.metric, "metric", max_chars=128)
        for name in ("delta", "pct_delta"):
            if getattr(self, name) is not None:
                _number(getattr(self, name), name)
        if self.direction not in ("improved", "regressed", "unchanged", "unknown"):
            raise _invalid("direction")


@dataclass(frozen=True)
class ExperimentDiffResult(_EvalContract):
    baseline_run_id: str
    run_ids: tuple[str, ...]
    runs: tuple[dict[str, Any], ...]
    deltas: tuple[ExperimentMetricDelta, ...]
    summary: dict[str, Any] = field(default_factory=dict)
    generated_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        require_text(self.baseline_run_id, "baseline_run_id", max_chars=128)
        _items(self.run_ids, "run_ids", str, minimum=2)
        for run_id in self.run_ids:
            require_text(run_id, "run_id", max_chars=128)
        _items(self.runs, "runs", dict)
        _items(self.deltas, "deltas", ExperimentMetricDelta)
        if self.run_ids[0] != self.baseline_run_id or len(self.runs) != len(self.run_ids):
            raise _invalid("baseline_run_id or runs")
        if not isinstance(self.summary, dict):
            raise _invalid("summary")
        require_text(self.generated_at, "generated_at", max_chars=128)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Self:
        return cls._from_dict(raw, run_ids=None, runs=None, deltas=ExperimentMetricDelta)


def _ascii_regex_chars(atom: tuple[Any, Any]) -> set[str]:
    """Conservative character sets for ASCII literals, even with IGNORECASE."""
    op, arg = atom
    chars: set[str] = set()
    for kind, value in arg if op == sre.IN else (atom,):
        if kind == sre.LITERAL and value < 128:
            chars.add(chr(value).lower())
        elif kind == sre.RANGE and value[1] < 128:
            chars.update(chr(code).lower() for code in range(value[0], value[1] + 1))
        else:
            return set()
    return chars


def _regex_work(pattern: Any, length: int, *, repeated: bool = False) -> tuple[int, int]:
    """Bound the choices and work of CPython's backtracking search at one start."""
    choices, work = 1, 0
    for index, (op, arg) in enumerate(pattern):
        paths, cost = 1, 1
        if op in _REPEAT_OPS:
            low, high, body = arg
            width, _ = body.getwidth()
            if repeated or not width:
                raise _invalid("unsafe regex repetition")
            _, body_cost = _regex_work(body, length, repeated=True)
            count = min(high, length // width)
            paths = max(1, count - low + 1) if op != sre.POSSESSIVE_REPEAT else 1
            cost += (count + 1) * body_cost
            if paths > 1 and len(body) == 1 and index + 1 < len(pattern):
                body_chars = _ascii_regex_chars(body[0])
                delimiter_chars = _ascii_regex_chars(pattern[index + 1])
                if body_chars and delimiter_chars and body_chars.isdisjoint(delimiter_chars):
                    # All but one repeat exit fail immediately at the delimiter.
                    cost += paths
                    paths = 1
        elif op == sre.BRANCH:
            branches = arg[1]
            if repeated:
                starts = {
                    chr(branch[0][1]).lower() for branch in branches
                    if branch and branch[0][0] == sre.LITERAL and branch[0][1] < 128
                }
                if len(starts) != len(branches):
                    raise _invalid("unsafe regex alternation inside repetition")
            options = [_regex_work(branch, length, repeated=repeated) for branch in branches]
            paths = 1 if repeated else sum(option[0] for option in options)
            cost += sum(option[1] for option in options)
        elif op == sre.SUBPATTERN:
            paths, cost = _regex_work(arg[-1], length, repeated=repeated)
        elif op in (sre.ASSERT, sre.ASSERT_NOT, sre.ATOMIC_GROUP):
            if repeated:
                raise _invalid("unsafe regex group inside repetition")
            _, cost = _regex_work(arg if op == sre.ATOMIC_GROUP else arg[1], length)
        elif op not in (sre.LITERAL, sre.NOT_LITERAL, sre.IN, sre.ANY, sre.AT, sre.CATEGORY):
            raise _invalid("unsupported regex operation")
        work = min(_MAX_SUITE_REGEX_WORK + 1, work + choices * max(1, cost))
        choices = min(_MAX_SUITE_REGEX_WORK + 1, choices * paths)
    return choices, max(1, work)


def _literal_repeat_search_work(parsed: Any, length: int) -> int | None:
    prefix = []
    for op, arg in parsed:
        if op != sre.LITERAL or arg >= 128:
            break
        prefix.append(chr(arg).lower())
    remaining = parsed[len(prefix):]
    if (
        not prefix or length < len(prefix) or not remaining or remaining[0][0] not in _REPEAT_OPS
        or any(op != sre.LITERAL for op, _ in remaining[1:])
    ):
        return None
    body = remaining[0][1][2]
    if len(body) != 1 or body[0][0] not in (sre.ANY, sre.LITERAL):
        return None
    # Only overlapping copies of the prefix can start closer than its length.
    gap = next(i for i in range(1, len(prefix) + 1) if prefix[i:] == prefix[:-i])
    starts = (length - len(prefix)) // gap + 1
    suffix_lengths = starts * (length - len(prefix) + 1) - gap * starts * (starts - 1) // 2
    tail = [char for _, char in remaining[1:]]
    tail_cost = len(tail)
    if tail and all(char < 128 for char in tail):
        letters = [chr(char).lower() for char in tail]
        if letters[0] not in letters[1:]:
            # Once the first tail letter matches, its later checks cannot overlap.
            tail_cost = min(tail_cost, 2)
    return length * len(prefix) + starts + (1 + tail_cost) * suffix_lengths


def _compile_regex(
    rule: EvalRubricRule, max_length: int, work_limit: int,
) -> tuple[re.Pattern[str], int]:
    if rule.target is None or len(rule.target) > MAX_REGEX_CHARS:
        raise _invalid("regex target")
    flags = 0 if rule.case_sensitive else re.IGNORECASE
    try:
        parsed = sre_parser.parse(rule.target, flags)
        _, work = _regex_work(parsed, max_length)
        anchored = bool(parsed) and (
            parsed[0] == (sre.AT, sre.AT_BEGINNING_STRING)
            or (parsed[0] == (sre.AT, sre.AT_BEGINNING) and not parsed.state.flags & re.MULTILINE)
        )
        width, _ = parsed.getwidth()
        starts = 1 if anchored else max(0, max_length - width + 1)
        total_work = starts * work
        literal_work = _literal_repeat_search_work(parsed, max_length)
        if literal_work is not None:
            total_work = min(total_work, literal_work)
        if len(parsed) == 1 and parsed[0][0] in _REPEAT_OPS:
            low, _, body = parsed[0][1]
            if low <= 1:
                # A single repetition succeeds on the first start that matches its body.
                total_work = work + starts * _regex_work(body, max_length, repeated=True)[1]
        if total_work > work_limit:
            raise _invalid("regex search exceeds the work limit")
        return re.compile(rule.target, flags), total_work
    except (re.error, OverflowError, RecursionError):
        raise _invalid("regex target") from None


def _reject_json_constant(value: str) -> None:
    raise ValueError("Non-JSON constant")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _strict_json(output: str) -> tuple[bool, Any]:
    text = output.strip()
    if text.startswith("```"):
        opening, _, body = text.partition("\n")
        if opening.strip().lower() not in {"```", "```json"} or not body.endswith("\n```"):
            return False, None
        text = body[:-4]
    try:
        return True, json.loads(
            text, parse_constant=_reject_json_constant, parse_int=Decimal, parse_float=Decimal,
            object_pairs_hook=_unique_json_object,
        )
    except (ValueError, ArithmeticError, RecursionError):
        return False, None


_JSON_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
_SIZE_LIMITS = ("minLength", "maxLength", "minItems", "maxItems")
_SCHEMA_KEYWORDS = {
    "type", "required", "properties", "additionalProperties", "enum", *_SIZE_LIMITS,
    "minimum", "maximum", "items",
}


def _check_schema(schema: dict[str, Any] | None) -> None:
    pending = [(schema, 0)]
    nodes = 0
    while pending:
        node, depth = pending.pop()
        nodes += 1
        if not isinstance(node, dict) or depth > _MAX_SCHEMA_DEPTH or nodes > 4096:
            raise _invalid("json_schema size or depth")
        if node.keys() - _SCHEMA_KEYWORDS:
            raise _invalid("json_schema unsupported keyword")
        kind = node.get("type")
        required = node.get("required", [])
        properties = node.get("properties", {})
        if (
            ("type" in node and (not isinstance(kind, str) or kind not in _JSON_TYPES))
            or not isinstance(required, list) or len(required) > 4096
            or not all(isinstance(key, str) for key in required)
            or not isinstance(properties, dict) or not all(isinstance(key, str) for key in properties)
            or ("enum" in node and (not isinstance(node["enum"], list) or not 1 <= len(node["enum"]) <= 4096))
            or ("additionalProperties" in node and type(node["additionalProperties"]) is not bool)
        ):
            raise _invalid("json_schema constraint")
        for key in _SIZE_LIMITS:
            if key in node and (type(node[key]) is not int or node[key] < 0):
                raise _invalid(f"json_schema {key}")
        for key in ("minimum", "maximum"):
            if key in node:
                _number(node[key], f"json_schema {key}")
        if nodes + len(pending) + len(properties) + ("items" in node) > 4096:
            raise _invalid("json_schema size or depth")
        pending.extend((child, depth + 1) for child in properties.values())
        if "items" in node:
            pending.append((node["items"], depth + 1))
        enum = [(item, 1) for item in node.get("enum", ())]
        while enum:
            value, enum_depth = enum.pop()
            nodes += 1
            if nodes > 4096 or enum_depth > _MAX_SCHEMA_DEPTH:
                raise _invalid("json_schema enum size or depth")
            if isinstance(value, float) and not math.isfinite(value):
                raise _invalid("json_schema enum number")
            if not isinstance(value, (int, float, str, list, dict, type(None))):
                raise _invalid("json_schema enum value")
            if isinstance(value, dict) and not all(isinstance(key, str) for key in value):
                raise _invalid("json_schema enum key")
            children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
            if nodes + len(enum) + len(children) > 4096:
                raise _invalid("json_schema enum size or depth")
            enum.extend((child, enum_depth + 1) for child in children)


def _json_equal(value: Any, expected: Any, budget: SchemaWorkBudget | None = None) -> bool:
    if budget is not None:
        budget.charge(1)
    if type(value) in (int, Decimal) and type(expected) in (int, float):
        return value == (Decimal(str(expected)) if type(expected) is float else expected)
    if type(value) is not type(expected):
        return False
    if isinstance(value, dict):
        return value.keys() == expected.keys() and all(_json_equal(value[k], expected[k], budget) for k in value)
    if isinstance(value, list):
        return len(value) == len(expected) and all(_json_equal(a, b, budget) for a, b in zip(value, expected))
    return value == expected


def _matches_schema(value: Any, schema: dict[str, Any], budget: SchemaWorkBudget | None = None) -> bool:
    """The supported JSON Schema constraints are binary and apply by value type."""
    if budget is not None:
        budget.charge(1)
    numeric = type(value) in (int, Decimal)
    kind = schema.get("type")
    matches_type = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "number": numeric,
        "integer": type(value) is int or (isinstance(value, Decimal) and value == value.to_integral_value()),
        "boolean": type(value) is bool,
        "null": value is None,
    }
    if kind is not None and not matches_type[kind]:
        return False
    if "enum" in schema and not any(_json_equal(value, item, budget) for item in schema["enum"]):
        return False
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", ())):
            return False
        if schema.get("additionalProperties") is False and value.keys() - properties.keys():
            return False
        return all(_matches_schema(value[key], child, budget) for key, child in properties.items() if key in value)
    if isinstance(value, str):
        return schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value))
    if isinstance(value, list):
        return (
            schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value))
            and ("items" not in schema or all(_matches_schema(item, schema["items"], budget) for item in value))
        )
    if numeric:
        return (
            ("minimum" not in schema or value >= Decimal(str(schema["minimum"])))
            and ("maximum" not in schema or value <= Decimal(str(schema["maximum"])))
        )
    return True


def _length_threshold(rule: EvalRubricRule) -> float:
    if rule.threshold is not None:
        return rule.threshold
    if rule.target is None:
        raise _invalid(f"{rule.kind} threshold")
    try:
        threshold = float(rule.target)
    except (TypeError, ValueError, OverflowError):
        raise _invalid(f"{rule.kind} threshold") from None
    _number(threshold, f"{rule.kind} threshold", low=0)
    return threshold


def _word_count_range(rule: EvalRubricRule) -> tuple[int, int]:
    """Read an inclusive min..max target, e.g. '20..50'."""
    target = rule.target or ""
    if len(target) > 2 * len(str(MAX_SAMPLE_CHARS)) + 2:
        raise _invalid("word_count target (expected min..max)")
    match = re.fullmatch(r"([0-9]+)\.\.([0-9]+)", target)
    if not match:
        raise _invalid("word_count target (expected min..max)")
    minimum, maximum = map(int, match.groups())
    if not minimum <= maximum <= MAX_SAMPLE_CHARS:
        raise _invalid(f"word_count target (expected 0 <= min <= max <= {MAX_SAMPLE_CHARS})")
    return minimum, maximum


def _grade_rule(
    rule: EvalRubricRule,
    sample: EvalSampleScore,
    operand: re.Pattern[str] | float | tuple[int, int] | None,
    parsed_json: tuple[bool, Any],
    schema_budget: SchemaWorkBudget | None = None,
) -> tuple[float, bool, str]:
    output, target = sample.output, rule.target
    kind = rule.kind
    if kind in {"exact_match", "contains", "not_contains", "token_overlap"}:
        if target is None and kind in {"exact_match", "token_overlap"}:
            if not sample.reference:
                return 0.0, False, "No target or reference supplied"
            target = sample.reference
        if target is None:
            return 0.0, False, "No target supplied"
        if not rule.case_sensitive:
            output, target = output.casefold(), target.casefold()
        if kind == "token_overlap":
            actual, expected = set(output.split()), set(target.split())
            union = actual | expected
            score = len(actual & expected) / len(union) if union else 1.0
            threshold = rule.threshold if rule.threshold is not None else 1.0
            return score, score >= threshold, f"Token Jaccard overlap {score:.4f}, threshold {threshold:g}"
        if kind == "exact_match":
            passed = output.strip() == target.strip()
        else:
            passed = (target in output) == (kind == "contains")
    elif kind == "word_count":
        assert isinstance(operand, tuple)
        minimum, maximum = operand
        count = len(output.split())
        passed = minimum <= count <= maximum
        return float(passed), passed, f"Word count {count}, expected {minimum}..{maximum}"
    elif kind == "regex":
        assert isinstance(operand, re.Pattern)
        passed = operand.search(output) is not None
    elif kind in {"json_valid", "json_schema"}:
        valid, value = parsed_json
        if not valid:
            return 0.0, False, "Output is not strict JSON"
        passed = kind == "json_valid" or (
            rule.schema is not None and _matches_schema(value, rule.schema, schema_budget)
        )
    else:
        assert isinstance(operand, (int, float))
        size = len(output.strip())
        passed = size >= operand if kind == "min_length" else size <= operand
        return float(passed), passed, f"Output has {size} characters, {kind} threshold {operand:g}"
    return float(passed), passed, f"{kind} {'passed' if passed else 'failed'}"


def _sample_from_input(sample: dict[str, Any], index: int, *, speech: bool) -> EvalSampleScore:
    if not isinstance(sample.get("output"), str):
        raise _invalid("sample output")
    fallback = f"sample-{index}"
    prompt = ""
    for field_name in ("prompt", "input"):
        value = sample.get(field_name)
        if isinstance(value, str):
            _text(value, field_name, optional=True)
        if not prompt:
            candidate = str(value or "")
            if candidate.strip():
                prompt = candidate
    reference = sample.get("reference", None if speech else "")
    reference_missing = True if speech and reference is None else None
    return EvalSampleScore(
        sample_id=sample.get("sample_id", fallback),
        prompt=prompt or fallback,
        output=sample["output"],
        reference="" if reference_missing else reference,
        reference_missing=reference_missing,
    )


def _speech_rate(result: _SpeechResult, metric: _SpeechMetric) -> float:
    word, char = result
    if metric == "wer":
        assert word is not None
        return word["wer"]
    assert char is not None
    return char["cer"]


def _speech_suite(
    rows: tuple[dict[str, Any], ...], samples: tuple[EvalSampleScore, ...], rules: tuple[EvalRubricRule, ...],
    rule_metrics: dict[str, _SpeechMetric],
) -> tuple[dict[str, dict[int, _SpeechResult]], dict[int, dict[str, Any]], dict[str, Any] | None]:
    if not rule_metrics:
        return {}, {}, None
    groups: dict[tuple[str | None, bool, bool, str], list[str]] = {}
    for rule in rules:
        if rule.rule_id in rule_metrics:
            lowercase = rule.lowercase if rule.lowercase is not None else not rule.case_sensitive
            profile = rule.normalization_profile or "legacy_v1"
            groups.setdefault((rule.target, lowercase, rule.strip_punctuation is not False, profile), []).append(
                rule.rule_id
            )

    # Optional inline expectations use the sample reference and default normalization.
    expected: dict[int, dict[_SpeechMetric, float]] = {}
    enabled_metrics = tuple(dict.fromkeys(rule_metrics.values()))
    for index, row in enumerate(rows):
        for metric in enabled_metrics:
            name = f"expected_{metric}"
            if name in row:
                _number(row[name], name, 0, 2)
                if samples[index].reference_missing:
                    raise _invalid(f"sample reference for {name}")
                expected.setdefault(index, {})[metric] = row[name]
    default_group = (None, True, True, "legacy_v1")
    if expected:
        groups.setdefault(default_group, [])

    work = _SpeechWork()
    by_rule = {}
    expectation_results = {}
    reports = []
    for group, rule_ids in groups.items():
        target, lowercase, strip_punctuation, profile = group
        group_metrics = {rule_metrics[rule_id] for rule_id in rule_ids}
        report_metrics = group_metrics.copy()
        measured = {}
        for index, sample in enumerate(samples):
            if target is None and sample.reference_missing:
                continue
            reference = sample.reference if target is None else target
            metrics = group_metrics | expected.get(index, {}).keys() if group == default_group else group_metrics
            if not metrics:
                continue
            report_metrics.update(metrics)
            measured[index] = work.evaluate(
                reference,
                sample.output,
                lowercase=lowercase,
                strip_punctuation=strip_punctuation,
                metrics=metrics,
                profile=profile,
            )
        for rule_id in rule_ids:
            by_rule[rule_id] = measured
        if group == default_group:
            for index, limits in expected.items():
                checks = {}
                for metric, threshold in limits.items():
                    value = _speech_rate(measured[index], metric)
                    checks[metric] = {"value": value, "threshold": threshold, "passed": value <= threshold}
                expectation_results[index] = checks
        report = _summarize_speech_metrics(
            measured.values(),
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
            metrics=report_metrics,
            profile=profile,
        )
        reports.append({"rule_ids": rule_ids, **report})

    if len(reports) == 1:
        report = reports[0]
        del report["rule_ids"]
        return by_rule, expectation_results, report
    return by_rule, expectation_results, {"groups": reports}


def grade_rubric_suite(
    request: EvalSuiteRequest,
    *,
    include_provenance: bool = False,
    schema_budget: SchemaWorkBudget | None = None,
) -> EvalSuiteResult:
    """Weight rubric scores and report corpus speech metrics when requested.

    Speech rules share a corpus report when their reference source and settings
    agree. Otherwise each group reports its own corpus and rule IDs. Inline
    expected_wer/expected_cer values for enabled metrics are per-sample maximums
    reported separately from the weighted rubric score.
    """
    rules = request.rubric.rules
    rule_metrics = {rule.rule_id: _SPEECH_RULE_METRICS[rule.kind] for rule in rules if rule.kind in _SPEECH_RULE_METRICS}
    samples = tuple(
        _sample_from_input(sample, index, speech=bool(rule_metrics)) for index, sample in enumerate(request.samples, 1)
    )
    longest_output = max((len(sample.output) for sample in samples), default=0)
    regex_rule_count = sum(rule.kind == "regex" for rule in rules)
    per_eval_cap = max(25_000, _MAX_SUITE_REGEX_WORK // max(1, len(samples) * regex_rule_count))
    remaining_work = _MAX_SUITE_REGEX_WORK
    operands: dict[str, re.Pattern[str] | float | tuple[int, int]] = {}
    for rule in rules:
        if rule.kind == "regex":
            pattern, work = _compile_regex(
                rule, longest_output, min(per_eval_cap, remaining_work // max(1, len(samples))),
            )
            operands[rule.rule_id] = pattern
            remaining_work -= work * len(samples)
        elif rule.kind in {"min_length", "max_length"}:
            operands[rule.rule_id] = _length_threshold(rule)
        elif rule.kind == "word_count":
            operands[rule.rule_id] = _word_count_range(rule)
        elif rule.kind == "json_schema":
            _check_schema(rule.schema)
    try:
        eval_id = stable_digest("eval", request.to_dict())
    except (TypeError, ValueError, RecursionError):
        raise _invalid("request JSON") from None
    speech_scores, expectation_results, speech_metrics = _speech_suite(request.samples, samples, rules, rule_metrics)
    need_json = any(rule.kind in {"json_valid", "json_schema"} for rule in rules)
    active_schema_budget = schema_budget if schema_budget is not None else SchemaWorkBudget()
    scale = max(rule.weight for rule in rules) or 1.0
    weights = [rule.weight / scale for rule in rules]
    total_weight = math.fsum(weights)
    scored = []
    for index, sample in enumerate(samples):
        active_schema_budget.begin_sample()
        parsed_json = _strict_json(sample.output) if need_json else (False, None)
        details = []
        for rule in rules:
            metric = rule_metrics.get(rule.rule_id)
            observed = {}
            if metric is None:
                score, passed, reason = _grade_rule(
                    rule, sample, operands.get(rule.rule_id), parsed_json, active_schema_budget,
                )
            elif index in speech_scores[rule.rule_id]:
                value = _speech_rate(speech_scores[rule.rule_id][index], metric)
                threshold = rule.threshold
                assert threshold is not None
                passed = value <= threshold
                score, reason = float(passed), f"{metric.upper()} {value:.4f}, threshold {threshold:g}"
                observed[metric] = value
            else:
                score, passed, reason = 0.0, False, "No target or reference supplied"
            details.append({
                "rule_id": rule.rule_id, "kind": rule.kind, "passed": passed,
                "score": score, "weight": rule.weight, "reason": reason, **observed,
            })
        weighted_score = math.fsum(item["score"] * weight for item, weight in zip(details, weights))
        score = 100 * (weighted_score / total_weight) if total_weight else 0.0
        scored.append(EvalSampleScore(
            sample_id=sample.sample_id, prompt=sample.prompt, output=sample.output,
            reference=sample.reference, score=score, passed=score >= request.rubric.pass_threshold,
            rule_scores=tuple(details),
            speech_expectations=expectation_results.get(index),
            reference_missing=sample.reference_missing,
        ))
    passed_count = sum(sample.passed for sample in scored)
    rubric_digest_val: str | None = None
    provenance_val: dict[str, Any] | None = None
    if include_provenance:
        provenance_val = compute_eval_provenance(request.rubric.to_dict(), request.samples, speech_metrics)
        rubric_digest_val = compute_rubric_digest(request.rubric.to_dict())
    return EvalSuiteResult(
        eval_id=eval_id,
        suite_name=request.suite_name,
        rubric_id=request.rubric.rubric_id,
        run_id=request.run_id,
        adapter_path=request.adapter_path,
        overall_score=round(math.fsum(sample.score for sample in scored) / len(scored), 2) if scored else 0.0,
        pass_rate=round(passed_count / len(scored), 4) if scored else 0.0,
        sample_count=len(scored),
        passed_count=passed_count,
        samples=tuple(scored),
        speech_metrics=speech_metrics,
        rubric_digest=rubric_digest_val,
        provenance=provenance_val,
    )


_LOSS_METRICS = {"final_loss", "train_loss", "min_loss", "eval_loss"}
_RUBRIC_METRICS = {"overall_score", "pass_rate", "eval_score"}
_LOWER_IS_BETTER = _LOSS_METRICS | {"duration_s"}
_HIGHER_IS_BETTER = _RUBRIC_METRICS | {"tokens_per_s"}
_NUMERIC_METRICS = (
    "train_loss", "final_loss", "min_loss", "eval_loss", "tokens_per_s", "step",
    "gpu_vram_gb", "duration_s", "beta", "epochs", "lora_r", "learning_rate",
    "overall_score", "pass_rate", "eval_score",
)
_CONFIG_METRICS = ("training_objective", "fallback_triggered")


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _run_metrics(record: StudioRunRecord) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "status": record.status, "runtime_spec": record.runtime_spec,
        "kind": record.kind, "base_model": record.base_model, "execution_mode": record.execution_mode,
    }
    observed_min = None
    for entry in (record.config_summary, *record.events):
        for part in (entry, entry.get("metrics"), entry.get("telemetry"), entry.get("runtime"), entry.get("colab_fallback")):
            if not isinstance(part, Mapping):
                continue
            for name in _NUMERIC_METRICS:
                if _is_number(part.get(name)):
                    if name in {"beta", "epochs", "lora_r", "learning_rate"}:
                        metrics.setdefault(name, part[name])
                    else:
                        metrics[name] = part[name]
            if _is_number(part.get("vram_total_gb")) and not _is_number(part.get("gpu_vram_gb")):
                metrics["gpu_vram_gb"] = part["vram_total_gb"]
            train_loss = part.get("train_loss")
            if not _is_number(train_loss) and entry.get("stage") == "train_step":
                train_loss = part.get("loss")
            final_loss = part.get("final_loss")
            if _is_number(train_loss):
                metrics["train_loss"] = train_loss
            if _is_number(final_loss):
                metrics["final_loss"] = final_loss
            elif _is_number(train_loss):
                metrics["final_loss"] = train_loss
            for loss in (train_loss, final_loss):
                if _is_number(loss):
                    observed_min = loss if observed_min is None else min(observed_min, loss)
            if isinstance(part.get("training_objective"), str):
                metrics["training_objective"] = part["training_objective"]
            fallback = part.get("fallback_triggered", part.get("gpu_fallback_used"))
            if type(fallback) is bool:
                metrics["fallback_triggered"] = fallback
    if observed_min is not None:
        metrics.setdefault("min_loss", observed_min)
    try:
        duration = (datetime.fromisoformat(record.updated_at) - datetime.fromisoformat(record.created_at)).total_seconds()
        if duration >= 0:
            metrics.setdefault("duration_s", duration)
    except (TypeError, ValueError):
        pass
    return metrics


def _metric_delta(name: str, base: Any, candidate: Any) -> ExperimentMetricDelta:
    if base is None or candidate is None:
        return ExperimentMetricDelta(name, base, candidate)
    if not (_is_number(base) and _is_number(candidate)):
        direction = "unchanged" if base == candidate else "unknown"
        return ExperimentMetricDelta(name, base, candidate, direction=direction)
    delta = candidate - base
    direction = "unchanged" if delta == 0 else "unknown"
    if delta and name in _LOWER_IS_BETTER | _HIGHER_IS_BETTER:
        direction = "improved" if (delta < 0) == (name in _LOWER_IS_BETTER) else "regressed"
    percent = float(delta) / float(base) * 100 if base and _is_number(delta) else None
    return ExperimentMetricDelta(
        name, base, candidate, delta if _is_number(delta) else None,
        percent if _is_number(percent) else None, direction,
    )


def diff_experiment_runs(
    records: Sequence[StudioRunRecord], *, metrics: Sequence[str] | None = None,
    eval_signatures: Mapping[str, tuple[Any, ...]] | None = None,
) -> ExperimentDiffResult:
    """Compare each candidate to the first run, using the latest available telemetry."""
    if len(records) < 2:
        raise _invalid("run_ids")
    if isinstance(metrics, (str, bytes)):
        raise _invalid("metrics")
    selected_metrics = [require_text(metric, "metric", max_chars=128) for metric in metrics or ()]
    run_metrics = [_run_metrics(record) for record in records]
    metric_order = (*_NUMERIC_METRICS, *_CONFIG_METRICS, "status", "runtime_spec", "kind", "base_model", "execution_mode")
    names = (
        tuple(dict.fromkeys(metric.casefold() for metric in selected_metrics)) if selected_metrics
        else tuple(name for name in metric_order if any(name in values for values in run_metrics))
    )
    baseline, *candidates = run_metrics
    signatures = eval_signatures or {}
    baseline_eval = signatures.get(records[0].run_id)
    baseline_obj = baseline.get("training_objective")
    deltas = []
    comparisons = []
    for record, values in zip(records[1:], candidates):
        flags = {}
        candidate_obj = values.get("training_objective")
        if baseline_obj is not None and candidate_obj is not None and baseline_obj != candidate_obj:
            flags["objective_mismatch"] = True
        candidate_eval = signatures.get(record.run_id)
        if baseline_eval is not None and candidate_eval is not None:
            flags["eval_comparable"] = baseline_eval == candidate_eval
        comparison = []
        for name in names:
            delta = _metric_delta(name, baseline.get(name), values.get(name))
            if (name in _LOSS_METRICS and flags.get("objective_mismatch")) or (
                name in _RUBRIC_METRICS and flags.get("eval_comparable") is False
            ):
                delta = replace(delta, pct_delta=None, direction="unknown")
            comparison.append(delta)
        comparisons.append({"candidate_run_id": record.run_id, "deltas": [d.to_dict() for d in comparison], **flags})
        deltas.extend(comparison)
    summary = {"metrics": selected_metrics, "comparisons": comparisons}
    if any(item.get("objective_mismatch") for item in comparisons):
        summary["objective_mismatch"] = True
    comparable = [item.get("eval_comparable") for item in comparisons]
    if False in comparable or all(comparable):
        summary["eval_comparable"] = all(comparable)
    return ExperimentDiffResult(
        baseline_run_id=records[0].run_id,
        run_ids=tuple(record.run_id for record in records),
        runs=tuple({"run_id": record.run_id, **values} for record, values in zip(records, run_metrics)),
        deltas=tuple(deltas),
        summary=summary,
    )
