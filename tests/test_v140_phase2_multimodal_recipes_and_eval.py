"""Phase 2 (v1.4.0-beta) tests: multimodal recipes, eval/anti-gaming, and labs bridge."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dataforge_workbench.impact.multimodal_eval import (
    evaluate_diffusion_proxy,
    evaluate_embedding_retrieval,
    evaluate_grpo_anti_gaming,
    evaluate_tts_roundtrip,
    evaluate_video_qa_temporal,
)
from dataforge_workbench.labs import (
    AdapterSpec,
    IntelligenceLabSession,
    NodeGraph,
    compile_node_graph_recipes,
    gate_intelligence_stage,
    verify_adapter_composition_policy,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.recipes import RecipeCapabilities, build_default_recipe_registry


def _cuda_caps() -> RecipeCapabilities:
    return RecipeCapabilities(execution_mode="local", has_cuda=True)


def test_default_recipe_registry_compiles_all_v140_multimodal_recipes() -> None:
    registry = build_default_recipe_registry()
    caps = _cuda_caps()
    bundle = {"bundle_id": "b-test", "bundle_digest": "sha256:" + "a" * 64}

    dora_plan = registry.compile(
        task="text_dora_rslora",
        model_family="text_llm",
        bundle=bundle,
        capabilities=caps,
        options={"compute_capability": (7, 5), "vram_mb": 8192},
    )
    assert dora_plan.recipe_id == "llm.sft_dora_rslora.v1"
    assert "TRUST_REMOTE_CODE = False" in dora_plan.script_text
    assert "USE_SAFETENSORS = True" in dora_plan.script_text

    grpo_plan = registry.compile(
        task="text_grpo",
        model_family="text_llm",
        bundle=bundle,
        capabilities=caps,
        options={"compute_capability": (7, 5), "vram_mb": 8192},
    )
    assert grpo_plan.options["recommended_scale"] == "0.5B-1B"
    assert grpo_plan.options["fp32_logprob_ratio_guard"] is True
    assert grpo_plan.options["nan_fail_fast_rollback"] is True

    # GRPO rejects bf16 on Turing sm_75.
    with pytest.raises(StudioError):
        registry.compile(
            task="text_grpo",
            model_family="text_llm",
            bundle=bundle,
            capabilities=caps,
            options={"compute_capability": (7, 5), "vram_mb": 8192, "dtype": "bf16"},
        )

    # DF-060 Embedding requires GradCache.
    emb_plan = registry.compile(
        task="embedding_contrastive",
        model_family="embedding",
        bundle=bundle,
        capabilities=caps,
        options={"vram_mb": 8192, "grad_cache": True},
    )
    assert emb_plan.recipe_id == "embedding.contrastive.v1"
    with pytest.raises(StudioError):
        registry.compile(
            task="embedding_contrastive",
            model_family="embedding",
            bundle=bundle,
            capabilities=caps,
            options={"vram_mb": 8192, "grad_cache": False},
        )

    # DF-062 TTS Preview requires pinned ASR SHA and rejects CC-BY-NC for commercial_safe=True.
    tts_plan = registry.compile(
        task="audio_tts_style_adapt",
        model_family="tts",
        bundle=bundle,
        capabilities=caps,
        options={"vram_mb": 8192, "asr_evaluator_sha": "sha256:" + "b" * 64},
    )
    assert tts_plan.recipe_id == "audio.tts_style_adapt.v1"
    with pytest.raises(StudioError):
        registry.compile(
            task="audio_tts_style_adapt",
            model_family="tts",
            bundle=bundle,
            capabilities=caps,
            options={"vram_mb": 8192, "asr_evaluator_sha": "sha256:" + "b" * 64, "spdx_license": "CC-BY-NC-4.0"},
        )

    # Experimental opt-in required for Diffusion & Video QA; Flux/CogVideoX blocked.
    with pytest.raises(StudioError):
        registry.compile(task="image_diffusion_lora", model_family="image_diffusion", bundle=bundle, capabilities=caps)
    sd_plan = registry.compile(
        task="image_diffusion_lora",
        model_family="image_diffusion",
        bundle=bundle,
        capabilities=caps,
        options={"allow_experimental": True, "vram_mb": 8192},
    )
    assert sd_plan.recipe_id == "image.diffusers_lora.v1"
    with pytest.raises(StudioError):
        registry.compile(
            task="image_diffusion_lora",
            model_family="image_diffusion",
            bundle=bundle,
            capabilities=caps,
            options={"allow_experimental": True, "base_model": "black-forest-labs/FLUX.1-schnell"},
        )

    vid_plan = registry.compile(
        task="video_qa_lora",
        model_family="video_vlm",
        bundle=bundle,
        capabilities=caps,
        options={"allow_experimental": True, "num_frames": 4, "max_duration_sec": 15, "vram_mb": 8192},
    )
    assert vid_plan.recipe_id == "video.vlm_sft_lora.v1"
    with pytest.raises(StudioError):
        registry.compile(
            task="video_motion_lora",
            model_family="video_diffusion",
            bundle=bundle,
            capabilities=caps,
            options={"allow_experimental": True, "base_model": "THUDM/CogVideoX-2b"},
        )


def test_multimodal_eval_and_anti_gaming_gates() -> None:
    # Embedding retrieval: narrow-domain vocab overlap alone must NOT trigger contamination.
    base = [{"query_id": "q1", "relevant_ids": ["d1"], "predicted_ids": ["d2", "d1"]}]
    cand = [{"query_id": "q1", "relevant_ids": ["d1"], "predicted_ids": ["d1", "d2"]}]
    emb_clean = evaluate_embedding_retrieval(base, cand, exact_overlap_rate=0.0, domain_vocab_overlap_rate=0.45)
    assert emb_clean["status"] == "COMPARABLE"
    assert emb_clean["contamination_status"] == "CLEAN"
    assert emb_clean["ndcg_delta"] > 0

    emb_leaked = evaluate_embedding_retrieval(base, cand, exact_overlap_rate=0.05)
    assert emb_leaked["contamination_status"] == "CONTAMINATED"

    # GRPO anti-gaming flags.
    grpo = evaluate_grpo_anti_gaming(
        [
            {
                "response": " ".join(["the same phrase"] * 20),
                "baseline_length": 10,
                "verifier_pass": True,
                "fabricated_tool_response": True,
                "trials": [True, False],
            }
        ]
    )
    assert {"LENGTH_INFLATION", "REPETITION_LOOP", "FORMAT_GAMING"} <= set(grpo["flags"])
    assert grpo["pass_at_k"] == 1.0
    assert grpo["pass_pow_k"] == 0.0

    # TTS roundtrip STALE check.
    stale_tts = evaluate_tts_roundtrip(
        {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.05},
        {"asr_evaluator_sha": "sha2", "sample_rate": 24000, "wer": 0.04},
        expected_asr_sha="sha1",
    )
    assert stale_tts["status"] == "STALE"

    # Diffusion sequential VRAM enforcement + proxy disclaimer.
    diff_bad = evaluate_diffusion_proxy(
        {"seed": 1, "scheduler": "euler", "resolution": 512},
        {"seed": 1, "scheduler": "euler", "resolution": 512},
        gpu_vram_mb=8192,
        sequential_vram_eval=False,
    )
    assert diff_bad["status"] == "INCONCLUSIVE"
    assert diff_bad["human_review_required"] is True

    # Video QA motion threshold prevents false positives on static clips.
    vid_static = evaluate_video_qa_temporal(
        {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7},
        {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7, "shuffled_or_blackout_accuracy": 0.7},
        mean_frame_diff=0.01,
        motion_threshold=0.05,
    )
    assert vid_static["flags"] == []

    vid_motion = evaluate_video_qa_temporal(
        {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7},
        {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7, "shuffled_or_blackout_accuracy": 0.7},
        mean_frame_diff=0.25,
        motion_threshold=0.05,
    )
    assert vid_motion["flags"] == ["TEMPORAL_INSENSITIVITY"]


def test_labs_studio_bridge_end_to_end(tmp_path: Path) -> None:
    graph = NodeGraph()
    graph.add_node(
        "train_emb",
        "recipe",
        {
            "task": "embedding_contrastive",
            "model_family": "embedding",
            "bundle_id": "b1",
            "options": {"vram_mb": 8192, "grad_cache": True},
        },
    )
    plans = compile_node_graph_recipes(
        graph,
        capabilities=_cuda_caps(),
        bundle_lookup={"b1": {"bundle_id": "b1", "bundle_digest": "sha256:" + "c" * 64}},
    )
    assert plans["train_emb"].recipe_id == "embedding.contrastive.v1"

    adapter_file = tmp_path / "adapter.safetensors"
    adapter_file.write_bytes(b"fake-safetensors")
    adapter_sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    spec = AdapterSpec(
        adapter_id="a1",
        base_model="HuggingFaceTB/SmolVLM-256M-Instruct",
        rank=8,
        target_modules=("q_proj", "v_proj"),
        scale=1.0,
        sha256=adapter_sha,
        params_b=0.256,
    )
    blocked = verify_adapter_composition_policy(
        [spec],
        model_family="vlm",
        target_tensors=["multi_modal_projector.linear_1.weight"],
    )
    assert not blocked["allowed"]
    assert len(blocked["blocked"]) == 1

    session = IntelligenceLabSession(session_id="s1", objective="verify gate")
    out = gate_intelligence_stage(
        session,
        "observe",
        {"status": "INCONCLUSIVE", "contamination_status": "CONTAMINATION_UNKNOWN"},
    )
    assert out["verdict"] in {"PASS", "FAIL", "INCONCLUSIVE"}
    assert "observe" in session.records


def test_multimodal_recipe_model_id_duration_and_vlm_oom_guards() -> None:
    registry = build_default_recipe_registry()
    caps = _cuda_caps()
    bundle = {"bundle_id": "b-guard", "bundle_digest": "sha256:" + "d" * 64}

    with pytest.raises(StudioError, match="Flux"):
        registry.compile(
            task="image_diffusion_lora",
            model_family="image_diffusion",
            bundle=bundle,
            capabilities=caps,
            options={"model_id": "black-forest-labs/FLUX.1-dev", "allow_experimental": True},
        )

    with pytest.raises(StudioError, match="CogVideoX/Wan"):
        registry.compile(
            task="video_motion_lora",
            model_family="video_diffusion",
            bundle=bundle,
            capabilities=caps,
            options={"model_id": "Wan-AI/Wan2.1-T2V-14B", "allow_experimental": True},
        )

    with pytest.raises(StudioError, match="num_frames"):
        registry.compile(
            task="video_motion_lora",
            model_family="video_diffusion",
            bundle=bundle,
            capabilities=caps,
            options={"num_frames": 0, "allow_experimental": True},
        )

    with pytest.raises(StudioError, match="max_duration_sec"):
        registry.compile(
            task="video_qa_lora",
            model_family="video_vlm",
            bundle=bundle,
            capabilities=caps,
            options={"duration_seconds": 60, "allow_experimental": True},
        )

    plan = registry.compile(
        task="video_qa_lora",
        model_family="video_vlm",
        bundle=bundle,
        capabilities=caps,
        options={"model_id": "HuggingFaceTB/SmolVLM-256M-Instruct", "allow_experimental": True},
    )
    assert plan.options["base_model"] == "HuggingFaceTB/SmolVLM-256M-Instruct"
    assert plan.options["do_image_splitting"] is False
    assert plan.options["gradient_checkpointing"] is True


def test_df100_embedding_retrieval_validation_and_contamination() -> None:
    # Duplicate predicted doc IDs (A, A) previously inflated nDCG@2 to ~1.631.
    dup_doc = evaluate_embedding_retrieval(
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]}],
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A", "A"]}],
        k=2,
        exact_overlap_rate=0.0,
    )
    assert dup_doc["status"] == "NOT_COMPARABLE"
    assert dup_doc["reason_code"] == "duplicate_predicted_doc_id"
    assert "DUPLICATE_DOC_ID" in dup_doc["flags"]
    assert "candidate" not in dup_doc
    assert dup_doc["contamination_status"] == "CONTAMINATION_UNKNOWN"

    # Whitespace-padded and int/str duplicate predicted IDs are also rejected.
    dup_padded = evaluate_embedding_retrieval(
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]}],
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A", " A "]}],
        k=2,
    )
    assert dup_padded["status"] == "NOT_COMPARABLE"
    assert dup_padded["reason_code"] == "duplicate_predicted_doc_id"

    # Duplicate relevant (gold) doc IDs are rejected before scoring.
    dup_rel = evaluate_embedding_retrieval(
        [{"query_id": "q1", "relevant_ids": ["A", "A"], "predicted_ids": ["A"]}],
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]}],
        k=2,
    )
    assert dup_rel["status"] == "NOT_COMPARABLE"
    assert dup_rel["reason_code"] == "duplicate_relevant_doc_id"
    assert "DUPLICATE_DOC_ID" in dup_rel["flags"]

    # Duplicate query IDs are rejected.
    dup_query = evaluate_embedding_retrieval(
        [
            {"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]},
            {"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]},
        ],
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]}],
        k=2,
    )
    assert dup_query["status"] == "NOT_COMPARABLE"
    assert dup_query["reason_code"] == "duplicate_query_id"
    assert "DUPLICATE_QUERY_ID" in dup_query["flags"]
    assert dup_query["duplicate_query_ids"] == {"baseline": ["q1"]}

    # Missing/empty gold answers are rejected.
    missing_gold = evaluate_embedding_retrieval(
        [{"query_id": "q1", "relevant_ids": [], "predicted_ids": ["A"]}],
        [{"query_id": "q1", "relevant_ids": [], "predicted_ids": ["A"]}],
        k=2,
    )
    assert missing_gold["status"] == "NOT_COMPARABLE"
    assert missing_gold["reason_code"] == "missing_relevant_ids"

    absent_gold = evaluate_embedding_retrieval(
        [{"query_id": "q1", "predicted_ids": ["A"]}],
        [{"query_id": "q1", "predicted_ids": ["A"]}],
        k=2,
    )
    assert absent_gold["status"] == "NOT_COMPARABLE"
    assert absent_gold["reason_code"] == "missing_relevant_ids"

    # Mismatched gold answers for the same query_id are rejected.
    mismatch_gold = evaluate_embedding_retrieval(
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]}],
        [{"query_id": "q1", "relevant_ids": ["B"], "predicted_ids": ["B"]}],
        k=2,
    )
    assert mismatch_gold["status"] == "NOT_COMPARABLE"
    assert mismatch_gold["reason_code"] == "relevant_ids_mismatch"
    assert "GOLD_MISMATCH" in mismatch_gold["flags"]

    # Missing decontamination measurement MUST NOT report CLEAN.
    unmeasured = evaluate_embedding_retrieval(
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]}],
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A", "B"]}],
        k=2,
    )
    assert unmeasured["status"] == "COMPARABLE"
    assert unmeasured["contamination_status"] == "CONTAMINATION_UNKNOWN"
    assert unmeasured["contamination_measured"] is False
    assert unmeasured["contamination_reason_code"] == "not_measured"
    assert unmeasured["exact_overlap_rate"] is None
    assert "CONTAMINATION_NOT_MEASURED" in unmeasured["flags"]
    assert unmeasured["coverage"]["coverage_rate"] == 1.0

    # Partial query coverage is reported and flagged.
    partial = evaluate_embedding_retrieval(
        [
            {"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["B", "A"]},
            {"query_id": "q2", "relevant_ids": ["C"], "predicted_ids": ["C"]},
        ],
        [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A", "B"]}],
        k=2,
        exact_overlap_rate=0.0,
    )
    assert partial["status"] == "COMPARABLE"
    assert partial["query_count"] == 1
    assert partial["coverage"] == {
        "evaluated_queries": 1,
        "expected_queries": 2,
        "baseline_queries": 2,
        "candidate_queries": 1,
        "coverage_rate": 0.5,
        "missing_in_candidate": ["q2"],
        "missing_in_baseline": [],
    }
    assert "PARTIAL_COVERAGE" in partial["flags"]
    assert partial["contamination_status"] == "CLEAN"

    # Non-finite or out-of-range overlap parameters fail closed.
    for bad_overlap in (float("nan"), float("inf"), -0.1, 1.5, True, "0.0"):
        res = evaluate_embedding_retrieval(
            [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]}],
            [{"query_id": "q1", "relevant_ids": ["A"], "predicted_ids": ["A"]}],
            exact_overlap_rate=bad_overlap,  # type: ignore[arg-type]
        )
        assert res["status"] == "NOT_COMPARABLE"
        assert res["contamination_status"] == "CONTAMINATION_UNKNOWN"


@pytest.mark.parametrize("bad_bool", ["false", "true", "", 0, 1, None, float("nan"), float("inf"), []])
def test_df100_grpo_rejects_non_strict_bools(bad_bool: object) -> None:
    res = evaluate_grpo_anti_gaming([{"response": "ok", "verifier_pass": bad_bool}])
    assert res["status"] == "NOT_COMPARABLE"
    assert "verifier_pass_rate" not in res
    assert "INVALID_INPUT" in res["flags"]


def test_df100_grpo_valid_and_edge_inputs() -> None:
    passed = evaluate_grpo_anti_gaming([{"response": "ok", "verifier_pass": True}])
    assert passed["status"] == "COMPARABLE"
    assert passed["verifier_pass_rate"] == 1.0
    assert passed["tool_contract_pass_rate"] == 1.0

    failed = evaluate_grpo_anti_gaming([{"response": "ok", "verifier_pass": False}])
    assert failed["status"] == "COMPARABLE"
    assert failed["verifier_pass_rate"] == 0.0
    assert failed["tool_contract_pass_rate"] == 0.0

    empty = evaluate_grpo_anti_gaming([])
    assert empty["status"] == "INCONCLUSIVE"
    assert empty["reason_code"] == "insufficient_evidence"
    assert empty["sample_count"] == 0

    missing_verifier = evaluate_grpo_anti_gaming([{"response": "ok"}])
    assert missing_verifier["status"] == "NOT_COMPARABLE"
    assert "verifier_pass_rate" not in missing_verifier

    empty_sample = evaluate_grpo_anti_gaming([{}])
    assert empty_sample["status"] == "NOT_COMPARABLE"
    assert "verifier_pass_rate" not in empty_sample

    bad_trial_values = evaluate_grpo_anti_gaming(
        [{"response": "ok", "verifier_pass": True, "trials": ["false", True]}]
    )
    assert bad_trial_values["status"] == "NOT_COMPARABLE"

    empty_trials = evaluate_grpo_anti_gaming(
        [{"response": "ok", "verifier_pass": True, "trials": []}]
    )
    assert empty_trials["status"] == "NOT_COMPARABLE"

    bad_tool_contract = evaluate_grpo_anti_gaming(
        [{"response": "ok", "verifier_pass": True, "tool_contract_pass": "false"}]
    )
    assert bad_tool_contract["status"] == "NOT_COMPARABLE"

    for bad_num in (float("nan"), float("inf"), float("-inf"), -1, 0, True, "10"):
        bad_len = evaluate_grpo_anti_gaming(
            [{"response": "ok", "verifier_pass": True, "baseline_length": bad_num}]
        )
        assert bad_len["status"] == "NOT_COMPARABLE"

        bad_score = evaluate_grpo_anti_gaming(
            [{"response": "ok", "verifier_pass": True, "score": bad_num}]
        )
        if bad_num not in (-1, 0):  # negative/zero score can be valid; NaN/Inf/bool/str are not
            assert bad_score["status"] == "NOT_COMPARABLE"

    bad_param = evaluate_grpo_anti_gaming(
        [{"response": "ok", "verifier_pass": True}],
        max_length_ratio=float("nan"),
    )
    assert bad_param["status"] == "NOT_COMPARABLE"


def test_df100_video_qa_temporal_and_audio_validation() -> None:
    # Two empty Video QA reports with motion=0.2 MUST return insufficient_evidence, never TEMPORAL_INSENSITIVITY.
    empty_vid = evaluate_video_qa_temporal({}, {}, mean_frame_diff=0.2)
    assert empty_vid["status"] == "INCONCLUSIVE"
    assert empty_vid["reason_code"] == "insufficient_evidence"
    assert empty_vid["flags"] == []

    # Missing shuffled_or_blackout_accuracy must NOT default to normal_accuracy and fire TEMPORAL_INSENSITIVITY.
    no_shuffle = evaluate_video_qa_temporal(
        {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7},
        {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7},
        mean_frame_diff=0.25,
    )
    assert no_shuffle["status"] == "INCONCLUSIVE"
    assert no_shuffle["reason_code"] == "insufficient_evidence"
    assert no_shuffle["flags"] == []

    # Non-finite or out-of-range Video QA scores / motion fail closed.
    for bad_val in (float("nan"), float("inf"), -0.1, 1.2, True, "0.7"):
        bad_vid = evaluate_video_qa_temporal(
            {"frame_sampling_policy": "uniform-4", "normal_accuracy": bad_val},
            {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7, "shuffled_or_blackout_accuracy": 0.5},
            mean_frame_diff=0.2,
        )
        assert bad_vid["status"] == "NOT_COMPARABLE"
        assert bad_vid["flags"] == []

    bad_motion = evaluate_video_qa_temporal(
        {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7},
        {"frame_sampling_policy": "uniform-4", "normal_accuracy": 0.7, "shuffled_or_blackout_accuracy": 0.5},
        mean_frame_diff=float("nan"),
    )
    assert bad_motion["status"] == "NOT_COMPARABLE"

    # Empty or incomplete audio (TTS roundtrip) reports return insufficient_evidence.
    empty_tts = evaluate_tts_roundtrip({}, {}, expected_asr_sha="")
    assert empty_tts["status"] == "INCONCLUSIVE"
    assert empty_tts["reason_code"] == "insufficient_evidence"

    missing_metrics_tts = evaluate_tts_roundtrip(
        {"asr_evaluator_sha": "sha1"},
        {"asr_evaluator_sha": "sha1"},
        expected_asr_sha="sha1",
    )
    assert missing_metrics_tts["status"] == "INCONCLUSIVE"
    assert missing_metrics_tts["reason_code"] == "insufficient_evidence"

    # Non-finite / invalid audio metrics fail closed.
    for bad_wer in (float("nan"), float("inf"), -0.01, True, "0.05"):
        bad_tts = evaluate_tts_roundtrip(
            {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": bad_wer},
            {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.04},
            expected_asr_sha="sha1",
        )
        assert bad_tts["status"] == "NOT_COMPARABLE"

    bad_dur = evaluate_tts_roundtrip(
        {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.05},
        {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.04, "audio_duration_ratio": float("inf")},
        expected_asr_sha="sha1",
    )
    assert bad_dur["status"] == "NOT_COMPARABLE"

    bad_cos = evaluate_tts_roundtrip(
        {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.05},
        {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.04, "speaker_cos_sim": 1.5},
        expected_asr_sha="sha1",
    )
    assert bad_cos["status"] == "NOT_COMPARABLE"

    # Valid TTS roundtrip inputs still work cleanly, returning None for unmeasured optional metrics.
    valid_tts = evaluate_tts_roundtrip(
        {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.05, "cer": 0.02},
        {
            "asr_evaluator_sha": "sha1",
            "sample_rate": 24000,
            "wer": 0.15,
            "cer": 0.08,
            "audio_duration_ratio": 1.8,
            "speaker_cos_sim": 0.91,
            "rtf": 0.3,
        },
        expected_asr_sha="sha1",
    )
    assert valid_tts["status"] == "COMPARABLE"
    assert valid_tts["wer_delta"] == pytest.approx(0.10)
    assert valid_tts["cer_delta"] == pytest.approx(0.06)
    assert valid_tts["flags"] == ["DURATION_INTELLIGIBILITY_ANOMALY"]

    minimal_valid_tts = evaluate_tts_roundtrip(
        {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.05},
        {"asr_evaluator_sha": "sha1", "sample_rate": 24000, "wer": 0.04},
        expected_asr_sha="sha1",
    )
    assert minimal_valid_tts["status"] == "COMPARABLE"
    assert minimal_valid_tts["wer_delta"] == pytest.approx(-0.01)
    assert minimal_valid_tts["cer_delta"] is None
    assert minimal_valid_tts["speaker_cos_sim"] is None
    assert minimal_valid_tts["rtf"] is None
    assert minimal_valid_tts["audio_duration_ratio"] is None

    # Empty Diffusion proxy reports return insufficient_evidence.
    empty_diff = evaluate_diffusion_proxy({}, {})
    assert empty_diff["status"] == "INCONCLUSIVE"
    assert empty_diff["reason_code"] == "insufficient_evidence"
    assert empty_diff["human_review_required"] is True

    valid_diff = evaluate_diffusion_proxy(
        {"seed": 1, "scheduler": "euler", "resolution": 512, "vqa_score": 0.7, "clip_score": 0.3},
        {"seed": 1, "scheduler": "euler", "resolution": 512, "vqa_score": 0.8, "clip_score": 0.35},
    )
    assert valid_diff["status"] == "COMPARABLE"
    assert valid_diff["vqa_score_delta"] == pytest.approx(0.1)
    assert valid_diff["clip_score_delta"] == pytest.approx(0.05)
    assert valid_diff["latency_ms_delta"] is None
