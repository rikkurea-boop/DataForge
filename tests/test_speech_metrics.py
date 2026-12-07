import json
from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.studio import speech_metrics
from dataforge_workbench.studio.eval_lab import (
    EvalRubricRule,
    EvalSampleScore,
    EvalSuiteRequest,
    EvalSuiteResult,
    grade_rubric_suite,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.service_eval import MAX_IPC_RESULT_BYTES, _fit_result
from dataforge_workbench.studio.speech_metrics import (
    compute_corpus_speech_metrics,
    compute_sample_cer,
    compute_sample_wer,
    normalize_stt_text,
)


@pytest.mark.parametrize(
    "reference,hypothesis,substitutions,deletions,insertions,wer",
    [
        ("a b", "a b", 0, 0, 0, 0.0),
        ("a b", "x y", 2, 0, 0, 1.0),
        ("a b", "a x", 1, 0, 0, 0.5),
        ("a b", "a", 0, 1, 0, 0.5),
        ("a b", "a x y b", 0, 0, 2, 1.0),
        ("a", "a x y", 0, 0, 2, 2.0),
        ("a b", "b a", 2, 0, 0, 1.0),
        ("", "", 0, 0, 0, 0.0),
        ("", "a b", 0, 0, 2, 1.0),
        ("a b", "", 0, 2, 0, 1.0),
    ],
)
def test_wer_counts(reference, hypothesis, substitutions, deletions, insertions, wer):
    assert compute_sample_wer(reference, hypothesis) == {
        "edits": substitutions + deletions + insertions,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "ref_words": len(reference.split()),
        "hyp_words": len(hypothesis.split()),
        "wer": wer,
    }


@pytest.mark.parametrize(
    "reference,hypothesis,edits,cer",
    [
        ("abc", "abc", 0, 0.0),
        ("abc", "xyz", 3, 1.0),
        ("abc", "axc", 1, 1 / 3),
        ("abc", "ac", 1, 1 / 3),
        ("abc", "axbc", 1, 1 / 3),
        ("", "", 0, 0.0),
        ("", "ab", 2, 1.0),
        ("abc", "", 3, 1.0),
    ],
)
def test_cer_counts(reference, hypothesis, edits, cer):
    assert compute_sample_cer(reference, hypothesis) == {
        "edits": edits, "ref_chars": len(reference), "hyp_chars": len(hypothesis), "cer": cer,
    }


def test_normalization_and_cer_whitespace_options():
    text = "\t ＨÉLLO，\u3000 Don’t！\n"
    assert normalize_stt_text(text) == "héllo dont"
    assert normalize_stt_text(text, lowercase=False) == "HÉLLO Dont"
    assert normalize_stt_text(text, strip_punctuation=False) == "héllo, don’t!"
    assert normalize_stt_text(text, nfkc=False) == "ｈéllo dont"
    assert normalize_stt_text(text, collapse_whitespace=False) == "\t héllo  dont\n"
    assert normalize_stt_text("Vie\u0323̂t ★") == "việt ★"
    assert compute_sample_wer(text, "héllo dont")["wer"] == 0
    assert compute_sample_wer(text, "héllo dont", lowercase=False)["wer"] == 1
    assert compute_sample_cer(" a\t\n b ", "ab")["cer"] == 1 / 3
    assert compute_sample_cer(" a\t\n b ", "ab", strip_spaces=True)["cer"] == 0


@pytest.mark.parametrize("reference,hypothesis", [
    ("a-\u0301", "á"),
    ("tiê-\u0301ng Việt", "tiếng Việt"),
    ("-\u0301", "\u0301"),
])
def test_punctuation_removal_recomposes_accents(reference, hypothesis):
    assert normalize_stt_text(reference) == hypothesis.lower()
    assert compute_sample_cer(reference, hypothesis)["cer"] == 0.0


def test_cer_trims_shared_ends_before_charging_dp_work(monkeypatch):
    monkeypatch.setattr(speech_metrics, "_MAX_CHAR_DISTANCE_WORK", 2)
    prefix = "alpha " * 129
    suffix = " bravo" * 130
    ref, hyp = f"{prefix}c{suffix}", f"{prefix}de{suffix}"
    assert compute_sample_cer(ref, hyp) == {
        "edits": 2, "ref_chars": len(ref), "hyp_chars": len(hyp), "cer": 2 / len(ref),
    }
    assert compute_sample_cer(hyp, ref)["edits"] == 2
    assert compute_sample_cer(ref, prefix + suffix.lstrip())["edits"] == 2


def test_cer_handles_untrimmed_260_word_transcripts():
    ref = " ".join(["alpha"] * 260)
    hyp = " ".join(["bravo"] * 260)
    result = compute_sample_cer(ref, hyp)
    assert result["ref_chars"] == result["hyp_chars"] == 1559
    assert result["edits"] == 1300


def test_corpus_weights_reference_lengths_and_counts_empty_reference_insertions():
    pairs = [("a", "b"), ("c d e f", "c d e f"), ("", "g")]
    result = compute_corpus_speech_metrics(pairs)
    assert result == {
        "total_samples": 3,
        "corpus_wer": 2 / 5,
        "mean_sample_wer": 2 / 3,
        "corpus_cer": 2 / 8,
        "mean_sample_cer": 2 / 3,
        "total_ref_words": 5,
        "total_word_edits": 2,
        "total_ref_chars": 8,
        "total_char_edits": 2,
        "normalization_config": {
            "lowercase": True, "strip_punctuation": True, "collapse_whitespace": True,
            "nfkc": True, "strip_spaces": False,
        },
    }
    for empty_pairs, expected in (([], 0.0), ([("", "b"), ("", "")], 1.0)):
        empty_result = compute_corpus_speech_metrics(empty_pairs)
        assert empty_result["corpus_wer"] == empty_result["corpus_cer"] == expected


@pytest.mark.parametrize(
    "metric,ref,hyp,limit",
    [
        (compute_sample_wer, "", "!" * 20_001, "character limit"),
        (compute_sample_wer, "a " * 5_001, "", "word limit"),
        (compute_sample_wer, "a " * 1_500, "b " * 1_500, "work limit"),
        (compute_sample_cer, "a" * 2_500, "b" * 2_500, "work limit"),
        (compute_sample_cer, "㍿" * 5_001, "", "Normalized speech transcript"),
    ],
)
def test_speech_rejects_oversized_comparisons(metric, ref, hyp, limit):
    with pytest.raises(StudioError, match=limit) as error:
        metric(ref, hyp)
    assert error.value.code == "DF618"


def _grade(rules, *samples):
    request = EvalSuiteRequest.from_dict({
        "suite_name": "Speech suite",
        "rubric": {"rubric_id": "speech", "name": "Speech", "rules": rules},
        "samples": samples,
    })
    return grade_rubric_suite(request)


def test_work_limit_is_shared_by_corpus_and_eval_groups(monkeypatch):
    monkeypatch.setattr(speech_metrics, "_MAX_CORPUS_WORK", 45)
    with pytest.raises(StudioError, match="corpus exceeds the work limit"):
        compute_corpus_speech_metrics([("abc", "xyz")] * 2)
    rules = [
        {"rule_id": "word", "kind": "max_wer", "threshold": 1},
        {"rule_id": "char", "kind": "max_cer", "threshold": 1},
    ]
    assert _grade(rules, {"reference": "abc", "output": "xyz"}).overall_score == 100
    with pytest.raises(StudioError, match="corpus exceeds the work limit"):
        _grade([rules[0], {**rules[1], "strip_punctuation": False}], {"reference": "abc", "output": "xyz"})


def test_eval_speech_rules_score_at_threshold_and_persist_corpus(tmp_path):
    init_workspace(tmp_path)
    service = StudioService(tmp_path)
    rules = [
        {"rule_id": "words", "kind": "max_wer", "threshold": 0.5},
        {"rule_id": "chars", "kind": "max_cer", "threshold": 0.2},
    ]
    rows = [
        {"reference": "Hi OK", "output": "HI oh!"},
        {"reference": "Hi", "output": "No"},
        {"reference": "", "output": ""},
        {"output": ""},
    ]
    payload = service.eval_run_rubric(rubric={"rules": rules}, samples=rows)
    good, bad, empty, missing = payload["samples"]
    assert [row["passed"] for row in (good, bad, empty, missing)] == [True, False, True, False]
    assert empty["reference"] == ""
    assert "reference_missing" not in empty
    assert missing["reference"] == ""
    assert missing["reference_missing"] is True
    assert good["rule_scores"][0]["wer"] == 0.5
    assert good["rule_scores"][1]["cer"] == 0.2
    assert bad["rule_scores"][0]["wer"] == bad["rule_scores"][1]["cer"] == 1
    assert missing["rule_scores"][0]["reason"] == "No target or reference supplied"
    assert payload["speech_metrics"] == compute_corpus_speech_metrics([
        (row["reference"], row["output"]) for row in rows if "reference" in row
    ])
    assert EvalSuiteResult.from_dict(payload).to_dict() == payload
    assert json.loads(Path(payload["artifact_path"]).read_text(encoding="utf-8")) == payload
    assert service.eval_results_list() == {"results": [payload]}


@pytest.mark.parametrize("kind", ["max_wer", "max_cer"])
def test_eval_missing_null_and_blank_references_have_consistent_scores_and_ids(kind):
    rules = [{"rule_id": "transcript", "kind": kind, "threshold": 0}]
    omitted = _grade(rules, {"output": ""})
    null = _grade(rules, {"output": "", "reference": None})
    blank = _grade(rules, {"output": "", "reference": ""})
    assert len({omitted.eval_id, null.eval_id, blank.eval_id}) == 3
    assert omitted.samples == null.samples
    assert omitted.overall_score == null.overall_score == 0
    assert blank.overall_score == 100
    assert omitted.speech_metrics["total_samples"] == 0
    assert blank.speech_metrics["total_samples"] == 1
    for result in (omitted, null, blank):
        payload = json.loads(json.dumps(result.to_dict()))
        sample = payload["samples"][0]
        assert sample["reference"] == ""
        if result is blank:
            assert "reference_missing" not in sample
        else:
            assert sample["reference_missing"] is True
        assert EvalSuiteResult.from_dict(payload) == result
    explicit_target = _grade([{**rules[0], "target": ""}], {"output": "", "reference": None})
    assert explicit_target.overall_score == 100
    assert explicit_target.to_dict()["samples"][0]["reference"] == ""
    assert explicit_target.to_dict()["samples"][0]["reference_missing"] is True


def test_eval_fit_result_compacts_large_speech_report_with_missing_references():
    rules = [{"rule_id": "transcript", "kind": "max_wer", "threshold": 0}]
    row = {"output": "x" * 20_000}
    payload = _grade(rules, row, {**row, "reference": None}, *([row] * 38)).to_dict()
    assert len(json.dumps(payload).encode("utf-8")) > MAX_IPC_RESULT_BYTES

    fitted = _fit_result(payload)

    assert fitted["samples_truncated"] is True
    assert len(json.dumps(fitted).encode("utf-8")) <= MAX_IPC_RESULT_BYTES
    assert len(fitted["samples"]) == payload["sample_count"] == 40
    assert all(sample["reference"] == "" and sample["reference_missing"] is True for sample in fitted["samples"])
    assert all(sample["output"] == "x" * 256 for sample in fitted["samples"])


@pytest.mark.parametrize("metric,skipped", [("wer", "cer"), ("cer", "wer")])
def test_eval_single_metric_skips_the_other_metric(metric, skipped, monkeypatch):
    def unexpected_metric(*args):
        pytest.fail(f"The suite computed unrequested {skipped}")

    monkeypatch.setattr(speech_metrics, {"cer": "_char_errors", "wer": "_word_errors"}[skipped], unexpected_metric)
    prefix = "alpha " * 259
    result = _grade(
        [{"rule_id": "transcript", "kind": f"max_{metric}", "threshold": 0.01}],
        {"reference": prefix + "bravo", "output": prefix + "brave", f"expected_{skipped}": "unused metadata"},
    )
    assert result.overall_score == 100
    assert result.samples[0].rule_scores[0][metric] > 0
    assert f"corpus_{metric}" in result.speech_metrics
    assert f"corpus_{skipped}" not in result.speech_metrics
    assert result.samples[0].speech_expectations is None
    assert EvalSuiteResult.from_dict(result.to_dict()) == result


def test_eval_uses_rule_specific_reference_and_normalization():
    result = _grade([
        {"rule_id": "case", "kind": "max_wer", "threshold": 0, "case_sensitive": True},
        {"rule_id": "punct", "kind": "max_cer", "threshold": 0, "target": "hi", "strip_punctuation": False},
        {"rule_id": "fold", "kind": "max_wer", "threshold": 0, "case_sensitive": True, "lowercase": True},
    ], {"reference": "hi", "output": "HI!"})
    assert [rule["passed"] for rule in result.samples[0].rule_scores] == [False, False, True]
    case, punct, fold = result.speech_metrics["groups"]
    assert [group["rule_ids"] for group in (case, punct, fold)] == [["case"], ["punct"], ["fold"]]
    assert case["corpus_wer"] == 1
    assert punct["corpus_cer"] == 0.5
    assert fold["corpus_wer"] == 0
    assert EvalSuiteResult.from_dict(result.to_dict()) == result


def test_eval_sample_score_legacy_reference_default_and_serialization():
    required = {"sample_id": "s", "prompt": "p", "output": "o"}
    expected = {**required, "reference": "", "score": 0.0, "passed": False, "rule_scores": []}
    for sample in (EvalSampleScore(**required), EvalSampleScore.from_dict(required)):
        assert sample.reference == ""
        assert sample.to_dict() == expected


@pytest.mark.parametrize("marker", [False, 0, 1, "true"])
def test_eval_deserialization_rejects_invalid_reference_missing_marker(marker):
    with pytest.raises(StudioError, match="reference_missing") as error:
        EvalSampleScore.from_dict({"sample_id": "s", "prompt": "p", "output": "o", "reference_missing": marker})
    assert error.value.code == "DF618"


@pytest.mark.parametrize("head_eval_id,head_metadata_id,reason,kind", [
    ("eval-c7e0080c68af81de", "eval-da7b71324ef483e2", "exact_match passed", "exact_match"),
    (
        "eval-614be59c916463ac", "eval-c9eef6f866a13760",
        "Token Jaccard overlap 1.0000, threshold 1", "token_overlap",
    ),
])
def test_eval_legacy_rules_ignore_speech_expectation_metadata(head_eval_id, head_metadata_id, reason, kind):
    rules = [{"rule_id": "legacy", "kind": kind}]
    row = {"reference": "x", "output": "x"}
    metadata_row = {**row, "expected_wer": "baseline metric metadata", "expected_cer": {"source": "legacy"}}
    for sample, eval_id in ((row, head_eval_id), (metadata_row, head_metadata_id)):
        result = _grade(rules, sample)
        # HEAD 736d399 output with the generated timestamp supplied by this run.
        expected = {
            "eval_id": eval_id,
            "suite_name": "Speech suite",
            "rubric_id": "speech",
            "run_id": None,
            "adapter_path": None,
            "overall_score": 100.0,
            "pass_rate": 1.0,
            "sample_count": 1,
            "passed_count": 1,
            "samples": [{
                "sample_id": "sample-1",
                "prompt": "sample-1",
                "output": "x",
                "reference": "x",
                "score": 100.0,
                "passed": True,
                "rule_scores": [{
                    "rule_id": "legacy", "kind": kind, "passed": True, "score": 1.0, "weight": 1.0, "reason": reason,
                }],
            }],
            "created_at": result.created_at,
            "artifact_path": "",
        }
        assert json.dumps(result.to_dict()).encode("utf-8") == json.dumps(expected).encode("utf-8")
    assert "lowercase" not in EvalRubricRule.from_dict(rules[0]).to_dict()


@pytest.mark.parametrize("head_omitted_id,kind", [
    ("eval-b72f6ba07e3125eb", "exact_match"),
    ("eval-889a4bc3565e12b8", "token_overlap"),
])
def test_eval_legacy_reference_defaults_only_when_omitted(head_omitted_id, kind):
    rules = [{"rule_id": "legacy", "kind": kind}]
    omitted = _grade(rules, {"output": ""})
    assert omitted.eval_id == head_omitted_id
    assert omitted.to_dict()["samples"][0]["reference"] == ""
    assert "reference_missing" not in omitted.to_dict()["samples"][0]
    with pytest.raises(StudioError, match="Invalid Eval Lab field: reference") as error:
        _grade(rules, {"output": "", "reference": None})
    assert error.value.code == "DF618"


@pytest.mark.parametrize("metric,unit,max_units", [
    ("wer", "word", speech_metrics._MAX_WORDS),
    ("cer", "char", speech_metrics._MAX_TEXT_CHARS),
])
def test_eval_accepts_high_speech_rates_and_round_trips(metric, unit, max_units):
    output = " ".join(["b"] * max_units) if metric == "wer" else "b" * max_units
    rules = [{"rule_id": "transcript", "kind": f"max_{metric}", "threshold": 2}]
    blank = {"reference": "", "output": output}
    blank_count = 21 if metric == "wer" else 6
    result = _grade(rules, {"reference": "a", "output": "a"}, *([blank] * blank_count))
    corpus_rate = result.speech_metrics[f"corpus_{metric}"]
    assert corpus_rate == float(blank_count * max_units)
    assert corpus_rate > 100_000.0
    assert result.speech_metrics[f"total_{unit}_edits"] == blank_count * max_units
    assert result.speech_metrics[f"mean_sample_{metric}"] == blank_count / (blank_count + 1)
    assert EvalSuiteResult.from_dict(result.to_dict()) == result

    single = _grade(rules, {"reference": "a", "output": output, f"expected_{metric}": 2})
    assert single.samples[0].speech_expectations[metric] == {
        "value": float(max_units), "threshold": 2, "passed": False,
    }
    assert single.speech_metrics[f"mean_sample_{metric}"] == float(max_units)
    payload = single.to_dict()
    assert EvalSuiteResult.from_dict(payload) == single
    payload["samples"][0]["speech_expectations"][metric]["value"] = max_units + 1
    with pytest.raises(StudioError, match=f"speech_expectations {metric} value") as error:
        EvalSuiteResult.from_dict(payload)
    assert error.value.code == "DF618"


def test_eval_inline_speech_expectations_use_the_sample_reference():
    rules = [
        {"rule_id": "word", "kind": "max_wer", "threshold": 0, "target": "x"},
        {"rule_id": "char", "kind": "max_cer", "threshold": 0, "target": "x"},
    ]
    result = _grade(
        rules, {"reference": "a", "output": "x", "expected_wer": 1, "expected_cer": 0.5},
        {"reference": "a", "output": "a"},
    )
    assert [group["total_samples"] for group in result.speech_metrics["groups"]] == [2, 1]
    assert result.samples[0].speech_expectations == {
        "wer": {"value": 1.0, "threshold": 1, "passed": True},
        "cer": {"value": 1.0, "threshold": 0.5, "passed": False},
    }
    assert result.samples[0].passed
    assert result.samples[1].speech_expectations is None
    assert EvalSuiteResult.from_dict(result.to_dict()) == result
    with pytest.raises(StudioError, match="sample reference for expected_wer") as error:
        _grade(rules, {"reference": None, "output": "x", "expected_wer": 0})
    assert error.value.code == "DF618"


def test_eval_round_trips_empty_reference_wer_measured_on_a_sample_subset():
    rules = [
        {"rule_id": "char", "kind": "max_cer", "threshold": 0},
        {"rule_id": "word", "kind": "max_wer", "threshold": 0, "strip_punctuation": False},
    ]
    result = _grade(
        rules,
        {"reference": "", "output": "b", "expected_wer": 0},
        {"reference": "", "output": "", "expected_wer": 0},
        {"reference": "", "output": ""},
    )
    char_report = result.speech_metrics["groups"][0]
    assert char_report["total_samples"] == 3
    assert char_report["mean_sample_wer"] == 0.5
    assert EvalSuiteResult.from_dict(result.to_dict()) == result


@pytest.mark.parametrize("field,value", [
    ("value", -0.1), ("value", True), ("value", float("inf")), ("value", 100_001),
    ("threshold", "0.5"), ("threshold", -1), ("threshold", 3),
    ("passed", 1), ("passed", "true"), ("passed", False),
])
def test_eval_deserialization_rejects_invalid_speech_expectations(field, value):
    rules = [{"rule_id": "word", "kind": "max_wer", "threshold": 1}]
    result = _grade(rules, {"reference": "a", "output": "a", "expected_wer": 0}).to_dict()
    result["samples"][0]["speech_expectations"]["wer"][field] = value
    with pytest.raises(StudioError, match=f"speech_expectations wer {field}") as error:
        EvalSuiteResult.from_dict(result)
    assert error.value.code == "DF618"


def test_eval_deserialization_rejects_passing_expectation_above_threshold():
    rules = [{"rule_id": "word", "kind": "max_wer", "threshold": 1}]
    payload = _grade(rules, {"reference": "a", "output": "b", "expected_wer": 0}).to_dict()
    payload["samples"][0]["speech_expectations"]["wer"]["passed"] = True
    with pytest.raises(StudioError, match="speech_expectations wer passed") as error:
        EvalSuiteResult.from_dict(payload)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("field,value", [
    ("total_samples", -1), ("total_samples", 1.0), ("total_samples", True), ("total_samples", 2),
    ("total_word_edits", -1), ("total_word_edits", False), ("total_ref_words", "1"),
    ("total_word_edits", 5001), ("total_ref_words", 5001),
    ("total_word_edits", 10**50), ("total_ref_words", 10**50),
    ("corpus_wer", -0.1), ("corpus_wer", float("nan")), ("corpus_wer", 100_001),
    ("mean_sample_wer", True), ("mean_sample_wer", 100_001),
    ("normalization_config", {"lowercase": "yes"}),
])
@pytest.mark.parametrize("grouped", [False, True])
def test_eval_deserialization_rejects_invalid_speech_metrics(field, value, grouped):
    rules = [{"rule_id": "word", "kind": "max_wer", "threshold": 1}]
    if grouped:
        rules.append({"rule_id": "char", "kind": "max_cer", "threshold": 1, "target": "b"})
    payload = _grade(rules, {"reference": "a", "output": "b"}).to_dict()
    metrics = payload["speech_metrics"]
    report = metrics["groups"][0] if grouped else metrics
    report[field] = value
    with pytest.raises(StudioError, match=f"speech_metrics {field}") as error:
        EvalSuiteResult.from_dict(payload)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("reference,output,sample_count,field,value", [
    ("a", "a", 1, "corpus_wer", 0.5),
    ("a", "a", 2, "corpus_wer", 5e-10),
    ("a", "a", 2, "mean_sample_wer", 0.5),
    ("a", "b", 2, "mean_sample_wer", 0.0),
    ("a", "b", 1, "mean_sample_wer", 0.5),
    ("", "b", 2, "mean_sample_wer", 2.0),
    ("", "b c", 2, "mean_sample_wer", 0.75),
])
def test_eval_deserialization_rejects_rates_inconsistent_with_edits(reference, output, sample_count, field, value):
    rules = [{"rule_id": "word", "kind": "max_wer", "threshold": 1}]
    matching = {"reference": reference, "output": reference}
    payload = _grade(rules, {"reference": reference, "output": output}, *([matching] * (sample_count - 1))).to_dict()
    payload["speech_metrics"][field] = value
    with pytest.raises(StudioError, match=f"speech_metrics {field}") as error:
        EvalSuiteResult.from_dict(payload)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("field,value", [
    ("total_ref_chars", 20_001), ("total_char_edits", 20_001),
    ("corpus_cer", 100_001), ("mean_sample_cer", 100_001),
])
@pytest.mark.parametrize("empty", [False, True])
def test_eval_deserialization_rejects_out_of_range_speech_character_totals(field, value, empty):
    rules = [{"rule_id": "char", "kind": "max_cer", "threshold": 1}]
    row = {"output": "x"} if empty else {"reference": "a", "output": "x"}
    payload = _grade(rules, row).to_dict()
    payload["speech_metrics"][field] = 1 if empty else value
    with pytest.raises(StudioError, match=f"speech_metrics {field}") as error:
        EvalSuiteResult.from_dict(payload)
    assert error.value.code == "DF618"


def test_eval_deserialization_checks_group_metadata_and_accepts_rates_above_two():
    rules = [
        {"rule_id": "word", "kind": "max_wer", "threshold": 2},
        {"rule_id": "char", "kind": "max_cer", "threshold": 2, "strip_punctuation": False},
    ]
    result = _grade(rules, {"reference": "a", "output": "a b c d", "expected_wer": 2})
    payload = result.to_dict()
    word, char = payload["speech_metrics"]["groups"]
    assert word["corpus_wer"] == 3
    assert char["corpus_cer"] == 6
    assert EvalSuiteResult.from_dict(payload) == result
    word["normalization_config"]["nfkc"] = 1
    with pytest.raises(StudioError, match="speech_metrics normalization_config") as error:
        EvalSuiteResult.from_dict(payload)
    assert error.value.code == "DF618"
    word["normalization_config"]["nfkc"] = True
    char["rule_ids"] = [False]
    with pytest.raises(StudioError, match="speech_metrics rule_ids") as error:
        EvalSuiteResult.from_dict(payload)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("threshold", [None, True, -0.1, 2.1, float("nan")])
def test_eval_rejects_invalid_speech_thresholds(threshold):
    with pytest.raises(StudioError, match="threshold") as error:
        EvalRubricRule("words", "max_wer", threshold=threshold)
    assert error.value.code == "DF618"
