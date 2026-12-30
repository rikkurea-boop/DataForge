"""Regression tests for DF-099 Behavior Lab replay truth & rubric isolation."""

import json

import pytest

from dataforge_workbench.behavior import BehaviorStore, replay_cases
from dataforge_workbench.cli import main
from dataforge_workbench.cli.single_node import init_workspace


def _seed_three_json_cases(store: BehaviorStore):
    cases = [
        store.capture(
            f"Return JSON {i}",
            f"Not JSON response {i}",
            expected_rule={"kind": "json_valid"},
        )
        for i in range(3)
    ]
    edited = {}
    for i, case in enumerate(cases):
        answer = f'{{"ok": {i}}}'
        store.approve(case.case_id, answer)
        edited[case.case_id] = answer
    return cases, edited


def test_df099_three_human_edited_json_answers_unchanged_config_never_claim_ai_fix(tmp_path):
    with BehaviorStore(tmp_path) as store:
        cases, edited = _seed_three_json_cases(store)
        result = replay_cases(store, edited)

    assert result["replay_mode"] == "saved_answer_diff"
    assert result["config_diagnosis"]["config_diff"] == {}
    assert result["verified_ai_fixed_count"] == 0
    assert result["summary"]["verified_ai_fixed_count"] == 0
    assert result["summary"]["saved_answer_fixed_count"] == 3
    assert result["summary"]["not_scored"] == 0
    assert result["model_verification"]["same_model_verified"] is False
    assert result["recommendation"]["action"] == "saved_diff_only"
    assert result["recommendation"]["action"] != "config_fix_sufficient"
    assert result["recommendation"]["recommend_keep_config"] is False
    assert result["recommendation"]["suggest_training"] is False
    assert result["recommendation"]["verified_ai_fixed_count"] == 0
    assert [row["case_id"] for row in result["cases"]] == [c.case_id for c in cases]
    assert all(row["ai_improvement_verified"] is False for row in result["cases"])
    assert all(row["matches_saved_correction"] is True for row in result["cases"])


def test_df099_saved_data_cli_replay_unchanged_config_never_recommends_config_fix(tmp_path, capsys):
    init_workspace(tmp_path, persist_identity=False)
    with BehaviorStore(tmp_path) as store:
        _, edited = _seed_three_json_cases(store)

    outputs_path = tmp_path / "edited_outputs.json"
    outputs_path.write_text(json.dumps(edited), encoding="utf-8")

    code = main([
        "behavior",
        "replay",
        str(outputs_path),
        "--workspace",
        str(tmp_path),
        "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["replay_mode"] == "saved_answer_diff"
    assert payload["config_diagnosis"]["config_diff"] == {}
    assert payload["verified_ai_fixed_count"] == 0
    assert payload["recommendation"]["action"] == "saved_diff_only"
    assert payload["recommendation"]["recommend_keep_config"] is False


def test_df099_cannot_spoof_model_rerun_without_adapter(tmp_path):
    with BehaviorStore(tmp_path) as store:
        _, edited = _seed_three_json_cases(store)
        with pytest.raises(ValueError, match="adapter"):
            replay_cases(store, edited, replay_mode="model_rerun")
        with pytest.raises(ValueError, match="replay_mode"):
            replay_cases(store, edited, replay_mode="unknown")


def test_df099_group_fallback_rubric_never_overrides_or_scores_missing_rule(tmp_path):
    with BehaviorStore(tmp_path) as store:
        cases, edited = _seed_three_json_cases(store)
        missing = store.capture("Return JSON 3", "Still not JSON", expected_rule=None)
        outputs = {**edited, missing.case_id: "Still not JSON"}

        with_fallback = replay_cases(
            store,
            outputs,
            rubric={"kind": "min_length", "threshold": 1},
        )
        without_rubric = replay_cases(store, outputs)
        with_nontrivial_group = replay_cases(store, outputs, rubric={"kind": "json_valid"})

    for res in (with_fallback, without_rubric, with_nontrivial_group):
        rows_by_id = {row["case_id"]: row for row in res["cases"]}
        for case in cases:
            row = rows_by_id[case.case_id]
            assert row["rubric_source"] == "case"
            assert row["baseline"]["passed"] is False
            assert row["candidate"]["passed"] is True
            assert row["outcome"] == "fixed"
        missing_row = rows_by_id[missing.case_id]
        assert missing_row["outcome"] == "not_scored"
        assert missing_row["rubric_source"] == "missing"
        assert missing_row["baseline"]["passed"] is None
        assert missing_row["baseline"]["status"] == "not_scored"
        assert missing_row["candidate"]["passed"] is None
        assert missing_row["candidate"]["status"] == "not_scored"
        assert res["summary"]["total"] == 4
        assert res["summary"]["scored_total"] == 3
        assert res["summary"]["not_scored"] == 1
        assert res["summary"]["fixed"] == 3
        assert res["summary"]["baseline_pass_rate"] == 0.0
        assert res["summary"]["candidate_pass_rate"] == 1.0
        assert res["verified_ai_fixed_count"] == 0

    assert "ignored_group_rubric_override" in with_fallback["warnings"]
    assert "ignored_trivial_fallback_rubric" in with_fallback["warnings"]
    assert "ignored_group_rubric_in_mixed_batch" in with_nontrivial_group["warnings"]


def test_df099_all_missing_rules_with_min_length_fallback_stay_not_scored(tmp_path):
    with BehaviorStore(tmp_path) as store:
        case = store.capture("Return JSON", "not json", expected_rule=None)
        res = replay_cases(
            store,
            {case.case_id: "still not json"},
            rubric={"kind": "min_length", "threshold": 1},
        )

    assert res["cases"][0]["outcome"] == "not_scored"
    assert res["summary"]["scored_total"] == 0
    assert res["summary"]["not_scored"] == 1
    assert res["summary"]["baseline_pass_rate"] is None
    assert res["summary"]["candidate_pass_rate"] is None
    assert "ignored_trivial_fallback_rubric" in res["warnings"]


def test_df099_holdout_kept_separate_including_not_scored(tmp_path):
    with BehaviorStore(tmp_path) as store:
        dev_case = store.capture("Dev JSON", "bad", expected_rule={"kind": "json_valid"})
        hold_scored = store.capture(
            "Holdout JSON", "bad", split="holdout", expected_rule={"kind": "json_valid"}
        )
        hold_missing = store.capture(
            "Holdout missing rule", "bad", split="holdout", expected_rule=None
        )
        res = replay_cases(
            store,
            {
                dev_case.case_id: '{"ok": true}',
                hold_scored.case_id: "still bad",
                hold_missing.case_id: "still bad",
            },
            include_holdout=True,
        )

    assert res["summary"] == res["dev_summary"]
    assert res["dev_summary"]["total"] == 1
    assert res["dev_summary"]["fixed"] == 1
    assert res["dev_summary"]["not_scored"] == 0
    assert res["holdout_summary"]["total"] == 2
    assert res["holdout_summary"]["scored_total"] == 1
    assert res["holdout_summary"]["still_failing"] == 1
    assert res["holdout_summary"]["not_scored"] == 1
    assert res["splits"]["dev"] == res["dev_summary"]
    assert res["splits"]["holdout"] == res["holdout_summary"]


def test_df099_model_rerun_positive_and_negative_gates(tmp_path):
    with BehaviorStore(tmp_path) as store:
        for i in range(3):
            store.capture(f"Dev prompt {i}", "bad", expected_rule={"kind": "json_valid"})
        for i in range(3):
            store.capture(f"Holdout prompt {i}", "bad", split="holdout", expected_rule={"kind": "json_valid"})

        def always_good(_prompt, _cfg):
            return '{"ok": true}'

        def config_gated(prompt, cfg):
            if cfg.get("system_prompt") == "JSON only":
                return '{"ok": true}'
            return f"Not JSON for {prompt}"

        def holdout_regresses(prompt, cfg):
            if cfg.get("system_prompt") == "JSON only":
                return "broken" if prompt == "Holdout prompt 0" else '{"ok": true}'
            return "bad"

        # 1. Empty config diff (including phantom None vs "") never recommends config_fix_sufficient.
        empty_diff = replay_cases(
            store,
            adapter=always_good,
            baseline_config={},
            candidate_config={"system_prompt": ""},
            include_holdout=True,
            model_id="qwen-local",
        )
        assert empty_diff["config_diagnosis"]["config_diff"] == {}
        assert empty_diff["recommendation"]["action"] == "insufficient_evidence"
        assert empty_diff["recommendation"]["recommend_keep_config"] is False

        # 2. Missing model_id blocks config_fix_sufficient and verified_ai_fixed_count.
        no_model = replay_cases(
            store,
            adapter=config_gated,
            baseline_config={"system_prompt": "Chat"},
            candidate_config={"system_prompt": "JSON only"},
            include_holdout=True,
        )
        assert no_model["recommendation"]["action"] == "insufficient_evidence"
        assert no_model["verified_ai_fixed_count"] == 0

        # 3. Mismatched model IDs block config_fix_sufficient and verified_ai_fixed_count.
        diff_model = replay_cases(
            store,
            adapter=config_gated,
            baseline_config={"system_prompt": "Chat"},
            candidate_config={"system_prompt": "JSON only"},
            include_holdout=True,
            baseline_model_id="model-a",
            candidate_model_id="model-b",
        )
        assert diff_model["recommendation"]["action"] == "insufficient_evidence"
        assert diff_model["model_verification"]["same_model_verified"] is False
        assert diff_model["verified_ai_fixed_count"] == 0

        # 4. Dev-only rerun (no holdout coverage) blocks config_fix_sufficient.
        no_holdout = replay_cases(
            store,
            adapter=config_gated,
            baseline_config={"system_prompt": "Chat"},
            candidate_config={"system_prompt": "JSON only"},
            model_id="model-a",
        )
        assert no_holdout["recommendation"]["action"] == "insufficient_evidence"

        # 5. Insufficient holdout sample count blocks config_fix_sufficient.
        too_few_holdout = replay_cases(
            store,
            adapter=config_gated,
            baseline_config={"system_prompt": "Chat"},
            candidate_config={"system_prompt": "JSON only"},
            include_holdout=True,
            model_id="model-a",
            min_holdout_cases=4,
        )
        assert too_few_holdout["recommendation"]["action"] == "insufficient_evidence"

        # 6. Holdout failure/regression triggers consider_training.
        regressed = replay_cases(
            store,
            adapter=holdout_regresses,
            baseline_config={"system_prompt": "Chat"},
            candidate_config={"system_prompt": "JSON only"},
            include_holdout=True,
            model_id="model-a",
        )
        assert regressed["holdout_summary"]["still_failing"] == 1
        assert regressed["recommendation"]["action"] == "consider_training"
        assert regressed["recommendation"]["suggest_training"] is True
        assert regressed["recommendation"]["recommend_keep_config"] is False

        # 7. Positive case: non-empty config_diff + real model_rerun + same model_id + >=3 clean holdouts.
        verified = replay_cases(
            store,
            adapter=config_gated,
            baseline_config={"system_prompt": "Chat"},
            candidate_config={"system_prompt": "JSON only"},
            include_holdout=True,
            model_id="model-a",
        )
        assert verified["replay_mode"] == "model_rerun"
        assert verified["model_verification"]["same_model_verified"] is True
        assert verified["verified_ai_fixed_count"] == 3
        assert verified["dev_summary"]["fixed"] == 3
        assert verified["holdout_summary"]["fixed"] == 3
        assert verified["recommendation"]["action"] == "config_fix_sufficient"
        assert verified["recommendation"]["recommend_keep_config"] is True
        assert verified["recommendation"]["suggest_training"] is False

        # 8. Adding an unscored case blocks config_fix_sufficient.
        store.capture("Missing rule case", "bad", expected_rule=None)
        unscored = replay_cases(
            store,
            adapter=config_gated,
            baseline_config={"system_prompt": "Chat"},
            candidate_config={"system_prompt": "JSON only"},
            include_holdout=True,
            model_id="model-a",
        )
        assert unscored["dev_summary"]["not_scored"] == 1
        assert unscored["recommendation"]["action"] == "insufficient_evidence"
        assert unscored["recommendation"]["recommend_keep_config"] is False
