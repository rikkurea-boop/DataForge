"""Targeted verification tests for v0.6.1 audit remediation (DF4-S01, provenance, schema budget, pair quality)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataforge_workbench.studio.eval_lab import (
    EvalRubricRule,
    EvalRubricSpec,
    EvalSuiteRequest,
    EvalSuiteResult,
    grade_rubric_suite,
)
from dataforge_workbench.studio.models import StudioError, StudioRunRecord
from dataforge_workbench.studio.pairs import export_preference_from_dataset_rows
from dataforge_workbench.studio.schema_budget import SchemaWorkBudget
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.speech_metrics import (
    compute_corpus_speech_metrics,
    compute_sample_cer,
    compute_sample_wer,
    normalize_stt_text,
)


def test_speech_normalization_legacy_v1_preserves_v060_behavior() -> None:
    assert normalize_stt_text("Hà Nội,Việt Nam") == "hà nộiviệt nam"
    report = compute_corpus_speech_metrics([("Hà Nội,Việt Nam", "Hà Nội Việt Nam")])
    assert "profile" not in report["normalization_config"]
    assert report["normalization_config"]["nfkc"] is True


def test_speech_normalization_strict_unicode_boundaries_decimals_lists_and_hyphens() -> None:
    assert compute_sample_wer("Hà Nội,Việt Nam", "Hà Nội Việt Nam", profile="strict_unicode_v1")["wer"] == 0.0
    assert compute_sample_wer("3,14", "314", profile="strict_unicode_v1")["wer"] == 1.0
    assert compute_sample_wer("1,2,3", "1 2 3", profile="strict_unicode_v1")["wer"] == 0.0
    assert normalize_stt_text("COVID-19 e-learning!", profile="strict_unicode_v1") == "covid-19 e-learning"


@pytest.mark.parametrize(
    "old_form,new_form",
    [
        ("hòa", "hoà"),
        ("tòa", "toà"),
        ("hóa", "hoá"),
        ("thủy", "thuỷ"),
        ("hủy", "huỷ"),
        ("tụy", "tuỵ"),
        ("lũy", "luỹ"),
        ("khỏe", "khoẻ"),
        ("quý", "quý"),
    ],
)
def test_speech_normalization_vi_asr_v1_unifies_old_and_new_tone_placement(old_form: str, new_form: str) -> None:
    assert compute_sample_wer(old_form, new_form, profile="vi_asr_v1")["wer"] == 0.0
    assert compute_sample_cer(old_form, new_form, profile="vi_asr_v1")["cer"] == 0.0


def test_speech_normalization_invalid_profile_fails_closed() -> None:
    with pytest.raises(StudioError, match="Unsupported speech normalization profile"):
        normalize_stt_text("xin chào", profile="unknown_v9")
    with pytest.raises(StudioError, match="normalization_profile"):
        EvalRubricRule("w", "max_wer", threshold=0.2, normalization_profile="unknown_v9")


def test_eval_run_rubric_persists_vi_asr_profile_and_detects_rubric_digest_mismatch(tmp_path: Path) -> None:
    svc = StudioService(tmp_path)
    svc.runs_dir.mkdir(parents=True, exist_ok=True)
    for run_id in ("base", "cand"):
        rec = StudioRunRecord(
            run_id, "finetune", "completed", "local", "test/model", "local_cpu",
            "2026-12-07T00:00:00Z", "2026-12-07T00:00:20Z",
            {"epochs": 1}, {}, (),
        )
        (svc.runs_dir / f"{run_id}.json").write_text(json.dumps(rec.to_dict()), encoding="utf-8")
    same_id = "shared-rubric-id"

    r1 = svc.eval_run_rubric(
        run_id="base",
        rubric={
            "rubric_id": same_id,
            "name": "Speech Rubric",
            "pass_threshold": 70.0,
            "rules": [{"rule_id": "wer", "kind": "max_wer", "threshold": 0.25, "normalization_profile": "vi_asr_v1"}],
        },
        samples=[{"sample_id": "s1", "prompt": "p", "reference": "hòa bình", "output": "hoà bình"}],
    )
    assert r1["overall_score"] == 100.0
    assert r1["speech_metrics"]["normalization_config"]["profile"] == "vi_asr_v1"
    assert r1["rubric_digest"].startswith("rubric_content-")
    assert r1["provenance"]["normalization_profiles"] == ["vi_asr_v1"]
    assert EvalSuiteResult.from_dict(r1).to_dict() == r1

    # Different threshold / profile under the SAME rubric_id must be marked incomparable.
    svc.eval_run_rubric(
        run_id="cand",
        rubric={
            "rubric_id": same_id,
            "name": "Speech Rubric",
            "pass_threshold": 70.0,
            "rules": [{"rule_id": "wer", "kind": "max_wer", "threshold": 0.50, "normalization_profile": "legacy_v1"}],
        },
        samples=[{"sample_id": "s1", "prompt": "p", "reference": "hòa bình", "output": "hoà bình"}],
    )
    diff = svc.eval_diff_runs(run_ids=["base", "cand"])
    assert diff["summary"]["eval_comparable"] is False


def test_schema_work_budget_prevents_suite_wide_json_schema_blowup() -> None:
    rule = EvalRubricRule(
        rule_id="arr",
        kind="json_schema",
        schema={"type": "array", "items": {"type": "integer"}},
    )
    rubric = EvalRubricSpec(rubric_id="r", name="R", rules=(rule,))
    payload = json.dumps(list(range(100)))
    req = EvalSuiteRequest(
        suite_name="budget",
        rubric=rubric,
        samples=tuple({"sample_id": f"s-{i}", "prompt": "p", "output": payload} for i in range(10)),
    )
    with pytest.raises(StudioError, match="work limit"):
        grade_rubric_suite(req, schema_budget=SchemaWorkBudget(max_suite_ops=250, max_sample_ops=500))


def test_pair_quality_gate_catches_unicode_identical_reversed_conflict_and_split_leakage(tmp_path: Path) -> None:
    rows = [
        {
            "prompt": "Giải thích đệ quy",
            "chosen": "Đệ quy là hàm tự gọi lại chính nó.",
            "rejected": "Không biết.",
            "split": "train",
        },
        # Unicode NFD vs NFC + trailing whitespace equivalence -> IDENTICAL_RESPONSES
        {
            "prompt": "Unicode check",
            "chosen": "Caf\u00e9",
            "rejected": "Cafe\u0301   ",
            "split": "train",
        },
        # Exact reversed preference on the same normalized prompt -> REVERSED_PAIR_CONFLICT
        {
            "prompt": "  GIẢI THÍCH ĐỆ QUY  ",
            "chosen": "Không biết.",
            "rejected": "Đệ quy là hàm tự gọi lại chính nó.",
            "split": "train",
        },
        # Valid non-conflicting response for the same normalized prompt in a DIFFERENT split -> SPLIT_LEAKAGE
        {
            "prompt": "Giải thích đệ quy",
            "chosen": "Ví dụ: tính giai thừa bằng đệ quy.",
            "rejected": "Câu trả lời sai.",
            "split": "eval",
        },
    ]
    report = export_preference_from_dataset_rows(tmp_path, rows)
    assert report["valid_count"] == 2
    assert report["dropped_count"] == 2
    qa = report["qa"]
    assert qa["identical_response_count"] == 1
    assert qa["reversed_pair_count"] == 1
    assert qa["split_leakage_count"] == 1
    codes = {w["code"]: w["count"] for w in qa["warnings"]}
    assert codes["IDENTICAL_RESPONSES"] == 1
    assert codes["REVERSED_PAIR_CONFLICT"] == 1
    assert codes["SPLIT_LEAKAGE"] == 1

    exported = [json.loads(line) for line in Path(report["path"]).read_text(encoding="utf-8").splitlines()]
    assert len(exported) == 2
    assert all(item["chosen"] != "Không biết." for item in exported)
