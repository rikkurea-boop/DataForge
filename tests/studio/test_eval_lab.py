import json
import os
import struct
import zlib
from pathlib import Path
from zipfile import ZIP_BZIP2, ZIP_DEFLATED, ZIP_LZMA, ZipFile

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import encode_frame, parse_request
from dataforge_workbench.studio import eval_lab, service_eval
from dataforge_workbench.studio.eval_lab import (
    EvalRubricRule,
    EvalRubricSpec,
    EvalSampleScore,
    EvalSuiteRequest,
    EvalSuiteResult,
    ExperimentDiffResult,
    diff_experiment_runs,
    grade_rubric_suite,
)
from dataforge_workbench.studio.models import StudioError, StudioRunRecord
from dataforge_workbench.studio.service import StudioService


def _grade(rules, *samples, threshold=70):
    rubric = EvalRubricSpec("rubric", "Rubric", tuple(rules), pass_threshold=threshold)
    return grade_rubric_suite(EvalSuiteRequest("Suite", rubric, samples=samples))


@pytest.mark.parametrize(
    "kind,options,good,bad",
    [
        ("exact_match", {}, "  HELLO world  ", "hello"),
        ("contains", {"target": "WORLD"}, "hello world", "hello"),
        ("not_contains", {"target": "WORLD"}, "hello", "hello world"),
        ("regex", {"target": r"\bworld\b"}, "hello WORLD", "worldly"),
        ("json_valid", {}, '```json\n{"a":true}\n```', 'prefix ```json\n{"a":true}\n```'),
        ("json_schema", {"schema": {"type": "boolean"}}, "true", "1"),
        ("min_length", {"target": "5"}, "  hello  ", " hi "),
        ("max_length", {"threshold": 5}, "  hello  ", " hello! "),
        ("word_count", {"target": "2..4"}, "one two", "one"),
        ("token_overlap", {"threshold": 0.5}, "WORLD HELLO again", "hello again"),
    ],
)
def test_all_rubric_rule_kinds(kind, options, good, bad):
    result = _grade(
        [EvalRubricRule("test", kind, **options)],
        {"output": good, "reference": "hello world"},
        {"output": bad, "reference": "hello world"},
        threshold=50,
    )
    first, second = result.samples
    assert first.prompt == "sample-1"
    assert first.rule_scores[0]["passed"] is True
    assert second.rule_scores[0]["passed"] is False
    assert first.passed and not second.passed
    assert result.passed_count == 1
    assert result.pass_rate == 0.5
    assert first.rule_scores[0]["reason"]
    assert EvalSuiteResult.from_dict(result.to_dict()) == result


def test_word_count_uses_inclusive_bounds_and_whitespace_separated_words():
    rule = EvalRubricRule.from_dict({"rule_id": "length", "kind": "word_count", "target": "2..4"})
    outputs = ["", "one", " one\t one ", "two\nmore\u00a0words", "one two three four!", "a b c d e"]
    result = _grade([rule], *({"output": output} for output in outputs))
    assert [sample.score for sample in result.samples] == [0, 0, 100, 100, 100, 0]
    assert result.samples[-1].rule_scores[0]["reason"] == "Word count 5, expected 2..4"

    empty = EvalRubricRule("empty", "word_count", target="0..0")
    assert _grade([empty], {"output": " \n\t"}).passed_count == 1


def test_word_count_vietnamese_whitespace_and_preserves_text():
    rule = EvalRubricRule.from_dict({"rule_id": "length_vi", "kind": "word_count", "target": "2..4"})
    outputs = [
        "học sinh chăm chỉ",
        "  học   sinh  giỏi  ",
        "học sinh lớp chín đang ôn thi",
    ]
    result = _grade([rule], *({"output": output} for output in outputs))
    assert [sample.score for sample in result.samples] == [100, 100, 0]
    assert [sample.output for sample in result.samples] == outputs
    assert result.samples[0].rule_scores[0]["reason"] == "Word count 4, expected 2..4"
    assert result.samples[1].rule_scores[0]["reason"] == "Word count 3, expected 2..4"
    assert result.samples[2].rule_scores[0]["reason"] == "Word count 7, expected 2..4"


@pytest.mark.parametrize("target", [
    None, "", "2", "1..", "..4", "4..2", "-1..4", "1.5..4", "0..65537", "9" * 100 + "..9",
])
def test_word_count_rejects_invalid_ranges(target):
    with pytest.raises(StudioError) as error:
        _grade([EvalRubricRule("words", "word_count", target=target)], {"output": "one two"})
    assert error.value.code == "DF618"
    assert "word_count" in str(error.value)


def test_weighted_scores_and_threshold_boundary():
    result = _grade(
        [
            EvalRubricRule("case", "exact_match", target="Hello", case_sensitive=True, weight=3),
            EvalRubricRule("word", "contains", target="hello"),
            EvalRubricRule("ignored", "contains", target="missing", weight=0),
        ],
        {"prompt": " ", "input": "A prompt", "output": " Hello "},
        {"prompt": "", "output": "hELLo"},
        {"output": "bye"},
        threshold=25,
    )
    assert [sample.prompt for sample in result.samples] == ["A prompt", "sample-2", "sample-3"]
    assert [sample.score for sample in result.samples] == [100, 25, 0]
    assert [sample.passed for sample in result.samples] == [True, True, False]
    assert result.overall_score == 41.67
    assert result.pass_rate == 0.6667
    assert result.samples[1].rule_scores[0] == {
        "rule_id": "case", "kind": "exact_match", "passed": False,
        "score": 0.0, "weight": 3, "reason": "exact_match failed",
    }


def test_token_overlap_retains_fractional_score():
    result = _grade(
        [EvalRubricRule("words", "token_overlap", target="one two", threshold=0.3)],
        {"output": "two TWO three"},
    )
    assert result.samples[0].rule_scores[0]["passed"] is True
    assert result.samples[0].rule_scores[0]["score"] == pytest.approx(1 / 3)
    assert result.overall_score == 33.33
    assert not result.samples[0].passed


@pytest.mark.parametrize("kind", ["exact_match", "token_overlap"])
def test_missing_target_and_reference_never_award_credit(kind):
    rule = EvalRubricRule("match", kind)
    result = _grade([rule], {"output": ""}, {"output": "", "reference": ""})
    for sample in result.samples:
        assert sample.score == 0
        assert sample.passed is False
        assert sample.rule_scores[0]["passed"] is False
        assert sample.rule_scores[0]["reason"] == "No target or reference supplied"
    assert _grade([EvalRubricRule("match", kind, target="")], {"output": ""}).overall_score == 100


@pytest.mark.parametrize("sample", [{"prompt": "Only a prompt"}, {"output": None}, {"output": False}])
def test_inline_output_must_be_present_and_text(sample):
    with pytest.raises(StudioError, match="sample output"):
        _grade([EvalRubricRule("match", "exact_match", target="")], sample)


@pytest.mark.parametrize("key,value", [
    ("score", True), ("weight", False), ("score", float("nan")),
    ("weight", float("inf")), ("weight", float("-inf")), ("passed", 1),
    ("metadata", {"details": [float("nan")]}),
])
def test_rule_scores_require_finite_numbers_and_boolean_passed(key, value):
    with pytest.raises(StudioError, match=f"rule_scores {key}"):
        EvalSampleScore.from_dict({
            "sample_id": "sample", "prompt": "prompt", "output": "",
            "rule_scores": [{"score": 1.0, "weight": 1.0, "passed": True, key: value}],
        })


@pytest.mark.parametrize("pattern", [
    "(a+)+", "(a*)*", "([a-z]+)*", "(a|aa)+", r"(a+)\1", "x" * 513,
])
def test_unsafe_or_oversized_regex_rejected(pattern):
    with pytest.raises(StudioError) as error:
        _grade([EvalRubricRule("regex", "regex", target=pattern)], {"output": "sample"})
    assert error.value.code == "DF618"


def test_regex_allows_disjoint_alternatives_and_honors_case_flag():
    rule = EvalRubricRule("regex", "regex", target="^(cat|dog)+$", case_sensitive=True)
    result = _grade([rule], {"output": "catdogcat"}, {"output": "catDOG"})
    assert [sample.score for sample in result.samples] == [100, 0]


@pytest.mark.parametrize("pattern,positive,negative", [
    (r"[a-z]+@[a-z]+\.[a-z]+", "hello@" + "x" * 89 + ".test", "x" * 100),
    (r"hello.*world", "hello" + "x" * 4990 + "world", "hello" * 1000),
])
def test_regex_accepts_bounded_email_and_literal_wildcard_search(pattern, positive, negative):
    rule = EvalRubricRule("regex", "regex", target=pattern)
    result = _grade([rule], {"output": positive}, {"output": negative})
    assert [sample.score for sample in result.samples] == [100, 0]


@pytest.mark.parametrize("pattern", [r"a+a+a+z", r"[a-z]+[a-z]+\.[a-z]+$", r"hello.*world"])
def test_regex_rejects_excessive_superlinear_search(pattern):
    with pytest.raises(StudioError, match="regex search exceeds the work limit"):
        _grade([EvalRubricRule("regex", "regex", target=pattern)], {"output": "!" * 20_000})


@pytest.mark.parametrize("pattern", [r"hello.*world", r"^[a-z]+x$"])
def test_suite_regex_work_is_bounded_before_grading(monkeypatch, pattern):
    output = {"output": "!" * 5000}
    assert _grade([EvalRubricRule("single", "regex", target=pattern)], output).overall_score == 0
    if pattern.startswith("^"):
        # Each match is below the per-evaluation floor, so the suite cap must also apply.
        output = {"output": "!" * 400}

    def unexpected_grade(*args, **kwargs):
        pytest.fail("Regex suite began grading before checking its total work")

    monkeypatch.setattr(eval_lab, "_grade_rule", unexpected_grade)
    rules = [EvalRubricRule(f"rule-{i}", "regex", target=pattern) for i in range(50)]
    with pytest.raises(StudioError, match="regex search exceeds the work limit"):
        _grade(rules, *([output] * 500))


@pytest.mark.parametrize("output", ['NaN', '{"x": Infinity}', '{"x": 1, "x": 2}', '```json\n{}\n``` after'])
def test_strict_json_rejects_nonstandard_or_extra_content(output):
    result = _grade([EvalRubricRule("json", "json_valid")], {"output": output})
    assert result.overall_score == 0


def test_nested_schema_constraints():
    schema = {
        "type": "object", "required": ["nested"],
        "additionalProperties": False,
        "properties": {
            "nested": {
                "type": "object", "required": ["name", "count", "items", "flag", "optional", "quantity"],
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 3, "enum": ["yes", "no"]},
                    "count": {"type": "integer", "minimum": 0, "maximum": 5},
                    "items": {"type": "array", "minItems": 1, "maxItems": 2, "items": {
                        "type": "integer", "minimum": 1,
                    }},
                    "flag": {"type": "boolean", "enum": [False]},
                    "optional": {"type": "null"},
                    "quantity": {"type": "number", "minimum": 0.1, "maximum": 0.5},
                },
            },
        },
    }
    nested = {"name": "yes", "count": 4.0, "items": [1], "flag": False, "optional": None, "quantity": 0.1}
    outputs = [{"nested": nested}, {"nested": nested, "extra": 1}, {}, *(
        {"nested": {**nested, key: value}} for key, value in (
            ("name", "long"), ("name", ""), ("name", "ok"), ("count", True),
            ("count", -1), ("count", 6), ("items", []), ("items", [1, 2, 3]),
            ("items", [1, "2"]), ("items", [0]), ("items", [True]),
            ("flag", 0), ("flag", True), ("optional", "null"), ("quantity", 0.6),
        )
    )]
    result = _grade(
        [EvalRubricRule("schema", "json_schema", schema=schema)],
        *({"output": json.dumps(value)} for value in outputs),
    )
    assert [item.score for item in result.samples] == [100] + [0] * (len(outputs) - 1)


def test_schema_depth_checked_even_when_field_is_absent():
    schema = {"type": "string"}
    for _ in range(17):
        schema = {"type": "object", "properties": {"nested": schema}}
    with pytest.raises(StudioError, match="depth"):
        _grade([EvalRubricRule("schema", "json_schema", schema=schema)], {"output": "{}"})


@pytest.mark.parametrize("keyword", ["allOf", "anyOf", "patternProperties", "$ref", "maxLenght"])
def test_unknown_schema_keywords_fail_upfront_even_in_unused_items(keyword):
    schema = {"properties": {"missing": {"items": {keyword: []}}}}
    with pytest.raises(StudioError, match="json_schema unsupported keyword"):
        _grade([EvalRubricRule("schema", "json_schema", schema=schema)], {"output": "{}"})


def test_schema_items_requires_a_schema_and_counts_toward_limits():
    deep = {}
    for _ in range(17):
        deep = {"items": deep}
    wide = {"items": {}, "properties": {str(i): {} for i in range(4095)}}
    for schema in (deep, wide, {"items": True}, {"items": [{}]}):
        with pytest.raises(StudioError, match="json_schema size or depth"):
            _grade([EvalRubricRule("schema", "json_schema", schema=schema)], {"output": "[]"})


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_schema_enum_rejects_nested_non_finite_numbers(number):
    schema = {"items": {"enum": [1, {"nested": [number]}]}}
    with pytest.raises(StudioError, match="json_schema enum number"):
        _grade([EvalRubricRule("schema", "json_schema", schema=schema)], {"output": "[]"})


def test_suite_and_sample_bounds():
    rule = EvalRubricRule("hello", "contains", target="hello")
    with pytest.raises(StudioError, match="rules"):
        _grade([EvalRubricRule(str(i), "json_valid") for i in range(51)], {"output": "{}"})
    with pytest.raises(StudioError, match="samples"):
        _grade([rule], *({"output": ""} for _ in range(501)))
    with pytest.raises(StudioError, match="prompt"):
        _grade([rule], {"prompt": " " * 65537, "output": ""})
    with pytest.raises(StudioError, match="output"):
        _grade([rule], {"output": "a" * 65537})
    assert _grade([rule], {"output": "a" * 65536}).sample_count == 1
    regex = EvalRubricRule("word", "regex", target=r"\w+")
    assert _grade([regex], {"output": "a" * 65536}).overall_score == 100


def _run(run_id, *, loss=0.75, tps=100, seconds=20, config=None, events=None, artifacts=None):
    return StudioRunRecord(
        run_id, "finetune", "completed", "local", "test/model", "local_cpu",
        "2026-12-06T00:00:00Z", f"2026-12-06T00:00:{seconds:02d}Z",
        config or {"epochs": 1, "lora_r": 16, "learning_rate": 0.0002, "training_objective": "sft"},
        artifacts or {},
        tuple(events) if events is not None else (
            {"stage": "train_step", "loss": loss - 0.02, "step": 1},
            {"stage": "training_completed", "train_loss": loss, "eval_loss": loss + 0.1,
             "tokens_per_s": tps, "step": 8, "telemetry": {"gpu_vram_gb": 12}},
        ),
    )


def test_two_run_experiment_diff():
    baseline = _run("base")
    candidate = _run("next", loss=0.5, tps=150, seconds=10, config={
        "epochs": 2, "lora_r": 32, "learning_rate": 0.0001,
        "training_objective": "dpo", "beta": 0.1, "colab_fallback": {"fallback_triggered": True},
    })
    report = diff_experiment_runs([baseline, candidate])
    deltas = {delta.metric: delta for delta in report.deltas}
    assert deltas["final_loss"].delta == -0.25
    for metric in ("final_loss", "train_loss", "min_loss", "eval_loss"):
        assert deltas[metric].pct_delta is None
        assert deltas[metric].direction == "unknown"
    for metric in ("tokens_per_s", "duration_s"):
        assert deltas[metric].direction == "improved"
    assert report.summary["objective_mismatch"] is True
    assert report.summary["comparisons"][0]["objective_mismatch"] is True
    assert deltas["duration_s"].delta == -10
    assert deltas["tokens_per_s"].pct_delta == 50
    assert deltas["epochs"].delta == 1
    assert deltas["lora_r"].delta == 16
    assert deltas["learning_rate"].candidate_value == 0.0001
    assert deltas["training_objective"].direction == "unknown"
    assert deltas["status"].direction == "unchanged"
    assert deltas["beta"].baseline_value is None
    assert report.runs[1]["fallback_triggered"] is True
    assert report.runs[1]["gpu_vram_gb"] == 12
    assert report.runs[1]["step"] == 8
    assert ExperimentDiffResult.from_dict(report.to_dict()) == report


def test_three_run_diff_groups_candidates_and_filters_metrics():
    report = diff_experiment_runs(
        [_run("base"), _run("better", loss=0.5, tps=200), _run("worse", loss=1, tps=50)],
        metrics=["FINAL_LOSS", "tokens_per_s"],
    )
    assert [item.metric for item in report.deltas] == ["final_loss", "tokens_per_s"] * 2
    assert [item.direction for item in report.deltas] == ["improved"] * 2 + ["regressed"] * 2
    assert report.deltas[0].pct_delta == pytest.approx(-100 / 3)
    assert [item["candidate_run_id"] for item in report.summary["comparisons"]] == ["better", "worse"]


def test_diff_preserves_explicit_final_loss_and_configured_learning_rate():
    candidate = _run("next", events=[{
        "stage": "training_completed", "train_loss": 0.4, "final_loss": 0.3, "learning_rate": 0,
        "telemetry": {"duration_s": 3.5},
    }])
    report = diff_experiment_runs([_run("base", config={"duration_s": 7}), candidate])
    assert report.runs[0]["duration_s"] == 7
    assert report.runs[1]["duration_s"] == 3.5
    assert report.runs[1]["train_loss"] == 0.4
    assert report.runs[1]["final_loss"] == 0.3
    assert report.runs[1]["learning_rate"] == 0.0002


@pytest.fixture
def service(tmp_path):
    return StudioService(tmp_path)


@pytest.fixture
def rubric():
    return {"rules": [{"rule_id": "word", "kind": "contains", "target": "hello"}]}


def _save_run(service, run, **extra):
    service.runs_dir.mkdir(parents=True, exist_ok=True)
    path = service.runs_dir / f"{run.run_id}.json"
    path.write_text(json.dumps({**run.to_dict(), **extra}), encoding="utf-8")
    return path


def test_persistence_redacts_and_lists_newest_result(service, rubric):
    for run_id in ("base", "next"):
        _save_run(service, _run(run_id))
    earliest = service.eval_run_rubric(rubric=rubric, run_id="base", samples=[{"output": "bye"}])
    test_secret = "hf_" + "example" * 3
    inputs = {"prompt": f"Bearer {test_secret}", "reference": "api_key=sample-api-secret"}
    newest = service.eval_run_rubric(
        rubric=rubric, run_id="base", samples=[{**inputs, "output": 'hello {"client_secret":"sample-private-value"}'}],
    )
    other = service.eval_run_rubric(rubric=rubric, run_id="next", samples=[{**inputs, "output": "bye"}])
    path = Path(newest["artifact_path"])
    assert path.parent == service.workspace.resolve() / "studio" / "evals"
    assert path.name == f'{newest["eval_id"]}.json'
    persisted = path.read_text(encoding="utf-8")
    for secret in (test_secret, "sample-private-value", "sample-api-secret"):
        assert secret not in persisted
    assert json.loads(persisted) == newest
    assert newest["overall_score"] == 100
    assert not list(path.parent.glob("*.tmp"))
    (path.parent / "malformed.json").write_text("{", encoding="utf-8")
    assert service.eval_results_list(limit=1) == {"results": [other]}
    assert service.eval_results_list(run_id="base") == {"results": [newest, earliest]}
    diff = service.eval_diff_runs(run_ids=["base", "next"], metrics=["overall_score", "pass_rate"])
    assert [item["direction"] for item in diff["deltas"]] == ["regressed", "regressed"]
    assert [item["baseline_value"] for item in diff["deltas"]] == [100, 1]
    assert diff["summary"]["eval_comparable"] is True
    assert diff["summary"]["comparisons"][0]["eval_comparable"] is True


@pytest.mark.parametrize("change", ["rubric", "rules", "threshold", "count", "prompt", "reference"])
def test_diff_withholds_ranking_for_incompatible_latest_evals(service, rubric, change):
    for run_id in ("base", "next"):
        _save_run(service, _run(run_id))
    inputs = {"prompt": "Question", "reference": "Answer"}
    service.eval_run_rubric(rubric=rubric, run_id="base", samples=[{**inputs, "output": "hello"}])
    service.eval_run_rubric(rubric=rubric, run_id="next", samples=[{**inputs, "output": "hello"}])
    candidate_rubric = dict(rubric)
    rows = [{**inputs, "output": "bye"}]
    if change == "rubric":
        candidate_rubric["rubric_id"] = "another"
    elif change == "rules":
        candidate_rubric["rules"] = [{**rubric["rules"][0], "target": "another"}]
    elif change == "threshold":
        candidate_rubric["pass_threshold"] = 80
    elif change == "count":
        rows.append(dict(rows[0]))
    else:
        rows[0][change] = "Different"
    service.eval_run_rubric(rubric=candidate_rubric, run_id="next", samples=rows)
    report = service.eval_diff_runs(
        run_ids=["base", "next"], metrics=["overall_score", "pass_rate", "eval_score"],
    )
    assert report["summary"]["eval_comparable"] is False
    assert report["summary"]["comparisons"][0]["eval_comparable"] is False
    assert report["summary"]["comparisons"][0]["deltas"] == report["deltas"]
    for metric in report["deltas"]:
        assert metric["baseline_value"] > metric["candidate_value"]
        assert metric["direction"] == "unknown"
        assert metric["pct_delta"] is None


def test_atomic_failure_leaves_previous_result_and_removes_temp(service, rubric, monkeypatch):
    args = {"rubric": rubric, "samples": [{"output": "hello"}]}
    previous = service.eval_run_rubric(**args)

    def fail_replace(*args, **kwargs):
        raise OSError("test interrupted commit")

    monkeypatch.setattr(service_eval.os, "replace", fail_replace)
    with pytest.raises(StudioError, match="persist"):
        service.eval_run_rubric(**args)
    assert service.eval_results_list() == {"results": [previous]}
    assert list(Path(previous["artifact_path"]).parent.iterdir()) == [Path(previous["artifact_path"])]


@pytest.mark.parametrize("source", ["config", "artifacts", "event", "run", "directory", "zip", "json"])
def test_grades_saved_outputs_without_runtime(service, rubric, source):
    output_rows = [{"input": "Original prompt", "prediction": "hello"}]
    config, artifacts, events, top_level = {"epochs": 1}, {}, [], {}
    if source == "config":
        config["outputs"] = output_rows
        artifacts["adapter_dir"] = "/external/colab/adapter"
    elif source == "artifacts":
        output_path = service.workspace / "predictions.json"
        output_path.write_text(json.dumps({"predictions": output_rows}), encoding="utf-8")
        artifacts["predictions_path"] = output_path.name
    elif source == "event":
        events.append({"batch_results": [{"prompt": "Original prompt", "finetuned_output": "hello"}]})
    elif source == "run":
        top_level["outputs"] = output_rows
    elif source == "directory":
        directory = service.workspace / "adapter"
        directory.mkdir()
        (directory / "outputs.json").write_text(json.dumps(output_rows), encoding="utf-8")
        artifacts["adapter_dir"] = directory.name
    elif source == "zip":
        with ZipFile(service.workspace / "adapter.zip", "w") as archive:
            archive.writestr("checkpoint/predictions.json", json.dumps(output_rows))
        artifacts["adapter_zip_path"] = "adapter.zip"
    else:
        (service.workspace / "predictions.json").write_text(json.dumps(output_rows), encoding="utf-8")
        result = service.eval_run_rubric(rubric=rubric, adapter_path="predictions.json")
        assert result["overall_score"] == 100
        return
    _save_run(service, _run("saved", config=config, events=events, artifacts=artifacts), **top_level)
    result = service.eval_run_rubric(rubric=rubric, run_id="saved")
    assert result["samples"][0]["prompt"] == "Original prompt"
    assert result["overall_score"] == 100


@pytest.mark.parametrize("bad_json", [
    '[{"output":"hello","output":"bad"}]',
    '[{"output":"hello","value":NaN}]',
    '[{"output":"hello","value":Infinity}]',
    '[{"output":"hello","value":1e999}]',
])
def test_rejects_non_strict_saved_json_in_files_and_embedded_run_outputs(service, rubric, bad_json):
    _save_run(service, _run("bad"), outputs_json=bad_json)
    (service.workspace / "outputs.json").write_text(bad_json, encoding="utf-8")
    for source in ({"run_id": "bad"}, {"adapter_path": "outputs.json"}):
        with pytest.raises(StudioError, match="safely load saved evaluation outputs"):
            service.eval_run_rubric(rubric=rubric, **source)


@pytest.mark.parametrize("compression", [ZIP_BZIP2, ZIP_LZMA])
def test_adapter_zip_rejects_unsupported_compression(service, rubric, compression):
    path = service.workspace / "adapter.zip"
    with ZipFile(path, "w", compression=compression) as archive:
        archive.writestr("outputs.json", '[{"output":"hello"}]')
    with pytest.raises(StudioError, match="safely load saved evaluation outputs"):
        service.eval_run_rubric(rubric=rubric, adapter_path=path.name)


def test_adapter_zip_skips_directories_and_recognizes_windows_member_names(service, rubric):
    path = service.workspace / "adapter.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("outputs.json/", "")
        archive.writestr(r"checkpoint\outputs.json", '[{"output":"hello"}]')
    assert service.eval_run_rubric(rubric=rubric, adapter_path=path.name)["overall_score"] == 100


def test_adapter_zip_caps_actual_expansion_even_with_understated_size(service, rubric, monkeypatch):
    path = service.workspace / "adapter.zip"
    prefix = b'[{"output":"hello"}]'
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("outputs.json", prefix + b" " * 200_000)
    encoded = bytearray(path.read_bytes())
    central = encoded.index(b"PK\x01\x02")
    for offset in (14, central + 16):
        struct.pack_into("<I", encoded, offset, zlib.crc32(prefix))
    for offset in (22, central + 24):
        struct.pack_into("<I", encoded, offset, len(prefix))
    path.write_bytes(encoded)
    monkeypatch.setattr(service_eval, "_MAX_JSON_BYTES", 128 * 1024)
    with pytest.raises(ValueError, match="byte limit"):
        service_eval._adapter_outputs(path, load=True)
    with pytest.raises(StudioError, match="safely load saved evaluation outputs"):
        service.eval_run_rubric(rubric=rubric, adapter_path=path.name)


@pytest.mark.parametrize("secret_text,secret", [
    ("-----BEGIN RSA PRIVATE KEY-----\nexample-pem\n-----END RSA PRIVATE KEY-----", "example-pem"),
    ("-----BEGIN OPENSSH PRIVATE KEY-----\nexample-ssh\n-----END OPENSSH PRIVATE KEY-----", "example-ssh"),
    ("Authorization: Basic ZXhhbXBsZTp0ZXN0", "ZXhhbXBsZTp0ZXN0"),
    ('{"password":\n  "example secret with spaces"}', "example secret with spaces"),
    ("refresh_token=example-refresh password=example-password", "example-password"),
    ("hf_exampletoken12345", "hf_exampletoken12345"),
])
def test_redacts_fresh_and_preexisting_saved_result_text(service, rubric, secret_text, secret):
    result = service.eval_run_rubric(rubric=rubric, samples=[{"output": f"hello {secret_text}"}])
    path = Path(result["artifact_path"])
    assert secret not in path.read_text(encoding="utf-8")
    assert service.eval_results_list() == {"results": [result]}
    result["samples"][0]["output"] = f"hello {secret_text}"
    result["samples"][0]["rule_scores"][0]["api_key"] = "old-unredacted-field"
    path.write_text(json.dumps(result), encoding="utf-8")
    readback = service.eval_results_list()["results"][0]
    assert secret not in readback["samples"][0]["output"]
    assert readback["samples"][0]["rule_scores"][0]["api_key"] == "[REDACTED]"


@pytest.mark.parametrize("replacement", [
    '"score":NaN', '"score":Infinity', '"score":1e999', '"score":true', '"score":0,"score":1',
])
def test_list_skips_invalid_saved_results(service, rubric, replacement):
    result = service.eval_run_rubric(rubric=rubric, samples=[{"output": "hello"}])
    path = Path(result["artifact_path"])
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"score":1.0', replacement), encoding="utf-8")
    assert service.eval_results_list() == {"results": []}


def test_history_limits_files_and_total_bytes_per_scan(service, rubric, monkeypatch):
    paths = [
        Path(service.eval_run_rubric(rubric=rubric, samples=[{"output": f"hello {i}"}])["artifact_path"])
        for i in range(3)
    ]
    monkeypatch.setattr(service_eval, "_MAX_SCAN_FILES", 2)
    assert len(service.eval_results_list()["results"]) == 2
    monkeypatch.setattr(service_eval, "_MAX_SCAN_FILES", 3)
    monkeypatch.setattr(service_eval, "_MAX_SCAN_BYTES", max(path.stat().st_size for path in paths) + 1)
    assert len(service.eval_results_list()["results"]) == 1


def test_missing_saved_outputs_explains_runtime_requirement(service, rubric):
    _save_run(service, _run("empty"))
    with pytest.raises(StudioError, match="Supply evaluation samples or run outputs") as error:
        service.eval_run_rubric(rubric=rubric, run_id="empty")
    assert error.value.code == "DF618"


@pytest.mark.parametrize("run_id", ["../outside", "some/../outside", r"..\outside", "."])
def test_run_path_traversal_rejected(service, rubric, run_id):
    with pytest.raises(StudioError, match="Invalid run_id"):
        service.eval_run_rubric(rubric=rubric, run_id=run_id, samples=[{"output": "hello"}])
    with pytest.raises(StudioError, match="Invalid run_id"):
        service.eval_diff_runs(run_ids=["base", run_id])
    with pytest.raises(StudioError, match="Invalid run_id"):
        service.eval_results_list(run_id=run_id)


@pytest.mark.parametrize("path", ["../adapter", "nested/../adapter", r"nested\..\adapter", "/outside/adapter"])
def test_adapter_path_traversal_rejected(service, rubric, path):
    with pytest.raises(StudioError) as error:
        service.eval_run_rubric(rubric=rubric, adapter_path=path, samples=[{"output": "hello"}])
    assert error.value.code == "DF618"


def _link(path, target, *, directory=False):
    try:
        path.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation unavailable")


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory descriptor test")
def test_adapter_reads_from_pinned_parent_after_rename(service, rubric, monkeypatch):
    parent = service.workspace / "adapters"
    moved = service.workspace / "moved"
    parent.mkdir()
    (parent / "outputs.json").write_text('[{"output":"hello"}]', encoding="utf-8")
    real_stat = os.stat

    def swap_parent(path, *args, **kwargs):
        metadata = real_stat(path, *args, **kwargs)
        if path == "outputs.json" and kwargs.get("dir_fd") is not None:
            parent.rename(moved)
            parent.mkdir()
            (parent / "outputs.json").write_text('[{"output":"replacement"}]', encoding="utf-8")
        return metadata

    monkeypatch.setattr(service_eval.os, "stat", swap_parent)
    result = service.eval_run_rubric(rubric=rubric, adapter_path="adapters/outputs.json")
    assert result["samples"][0]["output"] == "hello"
    assert result["overall_score"] == 100


def test_symlinked_runs_and_adapter_outputs_are_rejected(service, rubric):
    path = _save_run(service, _run("linked"))
    saved = service.workspace / "run.json"
    path.rename(saved)
    _link(path, saved)
    with pytest.raises(StudioError, match="safely load Studio run"):
        service.eval_run_rubric(rubric=rubric, run_id="linked", samples=[{"output": "hello"}])
    with pytest.raises(StudioError, match="safely load Studio run"):
        service.eval_diff_runs(run_ids=["linked", "linked"])

    saved.write_text('[{"output": "hello"}]', encoding="utf-8")
    directory = service.workspace / "adapter"
    directory.mkdir()
    _link(directory / "outputs.json", saved)
    _link(service.workspace / "linked-adapter", directory, directory=True)
    for name in ("adapter", "linked-adapter"):
        with pytest.raises(StudioError, match="safely load saved evaluation outputs"):
            service.eval_run_rubric(rubric=rubric, adapter_path=name)


def test_symlinked_evals_directory_rejected_for_listing_and_writing(service, rubric):
    target = service.workspace / "target"
    target.mkdir()
    service.studio_dir.mkdir()
    _link(service.studio_dir / "evals", target, directory=True)
    with pytest.raises(StudioError, match="safely persist"):
        service.eval_run_rubric(rubric=rubric, samples=[{"output": "hello"}])
    with pytest.raises(StudioError, match="safely open"):
        service.eval_results_list()
    assert list(target.iterdir()) == []


def test_symlinked_result_is_skipped_and_cannot_be_replaced(service, rubric):
    args = {"rubric": rubric, "samples": [{"output": "hello"}]}
    result = service.eval_run_rubric(**args)
    path = Path(result["artifact_path"])
    target = service.workspace / "target.json"
    path.rename(target)
    _link(path, target)
    assert service.eval_results_list() == {"results": []}
    with pytest.raises(StudioError, match="safely persist"):
        service.eval_run_rubric(**args)
    assert path.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8")) == result


@pytest.fixture
def send_ipc(service):
    init_workspace(service.workspace)
    adapter = DesktopAdapter(start_workers=False)

    def send(method, **payload):
        request = parse_request(json.dumps({
            "protocol": "dataforge.desktop.v1", "type": "request",
            "id": "00000000-0000-4000-8000-000000000123",
            "method": method, "payload": {"workspace": str(service.workspace), **payload},
        }).encode())
        return adapter.dispatch(request)

    try:
        yield send
    finally:
        adapter.close()


def test_completed_eval_through_desktop_ipc(service, rubric, send_ipc):
    _save_run(service, _run("base"))
    _save_run(service, _run("next"), predictions=[{"input": "Hi", "output": "hello"}])
    result = send_ipc("studio.eval.run_rubric", rubric=json.dumps(rubric), run_id="next")
    assert result["samples"][0]["rule_scores"][0]["passed"] is True
    assert Path(result["artifact_path"]).is_file()
    assert send_ipc("studio.eval.results.list", run_id="next") == {"results": [result]}
    diff = send_ipc("studio.eval.diff_runs", run_ids='["base","next"]')
    assert {delta["metric"] for delta in diff["deltas"]} >= {"overall_score", "final_loss"}
    assert "eval_comparable" not in diff["summary"]
    with pytest.raises(ProtocolFault, match="DF618"):
        send_ipc("studio.eval.run_rubric", rubric=json.dumps(rubric), run_id="base")


def _compact_bytes(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def test_large_rubric_result_fits_ipc_and_preserves_full_artifact(service, send_ipc):
    text = "長" * 800
    row = {"prompt": text, "output": "hello " + text, "reference": text}
    rules = [{"rule_id": f"rule-{i}", "kind": "contains", "target": "hello"} for i in range(50)]
    _save_run(service, _run("large"), predictions=[row] * 500)
    result = send_ipc("studio.eval.run_rubric", rubric=json.dumps({"rules": rules}), run_id="large")
    encoded = _compact_bytes(result)
    assert len(encoded) <= 768 * 1024
    assert encode_frame(encoded)[4:] == encoded
    assert result["samples_truncated"] is True
    assert result["sample_count"] == result["passed_count"] == 500
    assert result["overall_score"] == 100
    assert result["pass_rate"] == 1
    assert result["samples"]
    assert all(len(sample["output"]) <= 256 and not sample["rule_scores"] for sample in result["samples"])
    path = Path(result["artifact_path"])
    assert path.stat().st_size > 768 * 1024
    full = json.loads(path.read_bytes())
    assert "samples_truncated" not in full
    assert len(full["samples"]) == 500
    for sample in full["samples"]:
        assert {key: sample[key] for key in row} == row
        assert len(sample["rule_scores"]) == 50
    assert {key: value for key, value in result.items() if key not in {"samples", "samples_truncated"}} == {
        key: value for key, value in full.items() if key != "samples"
    }


def test_large_eval_history_fits_ipc_and_keeps_newest_metadata(service, rubric, send_ipc):
    output = "hello " + "長" * 700
    rows = [{"output": output}] * 100
    _save_run(service, _run("history"))
    expected = [
        service.eval_run_rubric(rubric=rubric, run_id="history", suite_name=f"Suite {i}", samples=rows)
        for i in range(20)
    ][::-1]
    assert len(_compact_bytes({"results": expected})) > 768 * 1024
    history = send_ipc("studio.eval.results.list", run_id="history", limit="20")
    encoded = _compact_bytes(history)
    assert len(encoded) <= 768 * 1024
    assert encode_frame(encoded)[4:] == encoded
    assert len(history["results"]) == 20
    assert [item["eval_id"] for item in history["results"]] == [item["eval_id"] for item in expected]
    assert any(item.get("samples_truncated") is True for item in history["results"])
    for saved, original in zip(history["results"], expected):
        if saved.get("samples_truncated"):
            assert saved == {**original, "samples": [], "samples_truncated": True}
        else:
            assert saved == original
        full = json.loads(Path(saved["artifact_path"]).read_bytes())
        assert full == original
        assert len(full["samples"]) == 100
        assert full["samples"][-1]["output"] == output
