"""Tests for DF-116 Weight Surgery & Merge Stack backend core."""

from __future__ import annotations

import copy
import json

import pytest

from dataforge_workbench.studio.merge_stack import (
    MERGE_STACK_SCHEMA,
    ForgeImpactVerdict,
    MergeMethod,
    MergeStackPlan,
    MergeStackStep,
    apply_merge_stack,
    compute_matrices_digest,
    evaluate_export_gate,
    list_stack_snapshots,
    preview_merge_stack,
    undo_merge_stack,
)
from dataforge_workbench.studio.models import StudioError


def _sample_matrices() -> dict[str, list[list[float]]]:
    return {
        "model.layers.0.self_attn.q_proj.weight": [
            [1.0, 0.2, -0.1, 0.05],
            [0.3, 0.8, 0.15, -0.2],
            [-0.1, 0.25, 0.9, 0.4],
            [0.05, -0.3, 0.1, 1.1],
        ],
        "model.layers.0.mlp.down_proj.weight": [
            [0.5, -0.4, 0.2],
            [0.1, 0.9, -0.3],
            [-0.2, 0.3, 0.7],
        ],
    }


def _sample_task_deltas() -> dict[str, list[list[list[float]]]]:
    return {
        "model.layers.0.self_attn.q_proj.weight": [
            [
                [0.1, -0.02, 0.0, 0.01],
                [0.03, 0.05, -0.01, 0.02],
                [0.0, 0.04, 0.08, -0.03],
                [-0.02, 0.01, 0.02, 0.06],
            ],
            [
                [0.08, 0.03, -0.02, 0.0],
                [-0.01, 0.07, 0.02, -0.01],
                [0.02, -0.03, 0.06, 0.04],
                [0.01, 0.02, -0.01, 0.09],
            ],
        ],
    }


@pytest.mark.parametrize(
    "method",
    [
        MergeMethod.TSV_M,
        MergeMethod.ISO_C,
        MergeMethod.TIES,
        MergeMethod.DARE,
        MergeMethod.LASER,
    ],
)
def test_preview_each_method_and_non_mutation(method: MergeMethod) -> None:
    matrices = _sample_matrices()
    original = copy.deepcopy(matrices)
    step = MergeStackStep(
        step_id=f"step-{method.value}",
        method=method,
        density=0.6,
        drop_rate=0.25,
        seed=7,
        k_per_task=2,
        alpha=0.8,
        keep_ratio=0.75,
        target_rank=2,
        scale=1.0,
    )
    preview = preview_merge_stack([step], matrices, family="llm")

    assert matrices == original, "preview_merge_stack must never mutate input matrices"
    assert preview.schema == MERGE_STACK_SCHEMA
    assert preview.before_digest == compute_matrices_digest(original)
    assert preview.after_digest == compute_matrices_digest(preview.resulting_matrices)
    assert not preview.blocked_tensors
    assert len(preview.steps) == 1
    assert len(preview.cumulative_diffs) == 2
    for diff in preview.cumulative_diffs:
        assert diff.before_frobenius_norm > 0.0
        assert diff.after_frobenius_norm >= 0.0
        assert diff.delta_frobenius_norm >= 0.0
        assert diff.effective_rank_before > 0.0
        assert diff.max_abs_diff >= 0.0


def test_preview_chained_stack_with_task_deltas_and_disabled_step() -> None:
    matrices = _sample_matrices()
    deltas = _sample_task_deltas()
    steps = [
        MergeStackStep(
            step_id="s1-tsv",
            method=MergeMethod.TSV_M,
            target_tensors=("model.layers.0.self_attn.q_proj.weight",),
            k_per_task=2,
            alpha=0.5,
        ),
        MergeStackStep(
            step_id="s2-disabled-dare",
            method=MergeMethod.DARE,
            enabled=False,
            drop_rate=0.5,
        ),
        MergeStackStep(
            step_id="s3-iso",
            method=MergeMethod.ISO_C,
            target_tensors=("model.layers.0.self_attn.q_proj.weight",),
            alpha=0.25,
        ),
        MergeStackStep(
            step_id="s4-laser",
            method=MergeMethod.LASER,
            keep_ratio=0.7,
            target_rank=2,
        ),
    ]
    preview = preview_merge_stack(steps, matrices, task_deltas_by_tensor=deltas)
    assert [s.enabled for s in preview.steps] == [True, False, True, True]
    assert preview.steps[1].applied_tensors == ()
    assert preview.before_digest != preview.after_digest

    # JSON serialization matches schema without leaking full matrices by default
    parsed = json.loads(preview.to_json(indent=2))
    assert parsed["schema"] == MERGE_STACK_SCHEMA
    assert "resulting_matrices" not in parsed
    assert parsed["has_policy_blocks"] is False
    assert len(parsed["steps"]) == 4
    assert len(parsed["cumulative_diffs"]) == 2


def test_preview_zero_matrix_edge_case() -> None:
    matrices = {"model.layers.0.self_attn.v_proj.weight": [[0.0, 0.0], [0.0, 0.0]]}
    steps = [
        MergeStackStep(step_id="iso", method=MergeMethod.ISO_C),
        MergeStackStep(step_id="tsv", method=MergeMethod.TSV_M),
        MergeStackStep(step_id="laser", method=MergeMethod.LASER, keep_ratio=0.5),
    ]
    preview = preview_merge_stack(steps, matrices)
    assert preview.resulting_matrices == matrices
    assert preview.cumulative_diffs[0].effective_rank_before == 0.0
    assert preview.cumulative_diffs[0].effective_rank_after == 0.0


@pytest.mark.parametrize(
    "blocked_tensor,family",
    [
        ("lm_head.weight", "llm"),
        ("model.embed_tokens.weight", "llm"),
        ("model.layers.0.input_layernorm.weight", "llm"),
        ("model.layers.0.self_attn.rotary_emb.inv_freq", "llm"),
        ("model.norm.weight", "llm"),
        ("multi_modal_projector.linear_1.weight", "vlm"),
        ("vae.encoder.weight", "image_diffusion"),
        ("   ", "llm"),
    ],
)
def test_policy_blocks_protected_tensors_without_dropping(blocked_tensor: str, family: str) -> None:
    matrices = {
        blocked_tensor: [[1.0, 0.0], [0.0, 1.0]],
        "model.layers.0.self_attn.q_proj.weight": [[1.0, 0.2], [0.2, 1.0]],
    }
    step = MergeStackStep(step_id="ties-1", method=MergeMethod.TIES, density=0.5)
    preview = preview_merge_stack([step], matrices, family=family)

    assert len(preview.blocked_tensors) == 1
    assert preview.blocked_tensors[0].allowed is False
    assert preview.steps[0].blocked_tensors[0].allowed is False
    assert preview.resulting_matrices[blocked_tensor] == matrices[blocked_tensor]
    assert "model.layers.0.self_attn.q_proj.weight" in preview.steps[0].applied_tensors


def test_apply_rejects_policy_blocked_tensor_before_mutating(tmp_path) -> None:
    matrices = {
        "lm_head.weight": [[1.0, 0.0], [0.0, 1.0]],
        "model.layers.0.self_attn.q_proj.weight": [[1.0, 0.2], [0.2, 1.0]],
    }
    plan = MergeStackPlan(
        stack_id="blocked-stack",
        family="llm",
        steps=(MergeStackStep(step_id="s1", method=MergeMethod.LASER, target_rank=1),),
    )
    with pytest.raises(StudioError) as exc_info:
        apply_merge_stack(tmp_path, "blocked-stack", plan, matrices, actor="tester")
    assert exc_info.value.code == "DF116_POLICY_BLOCKED"
    assert not (tmp_path / ".dataforge").exists()


def test_apply_and_undo_preserve_exact_sha256_parity(tmp_path) -> None:
    matrices = _sample_matrices()
    before_digest = compute_matrices_digest(matrices)
    plan = MergeStackPlan(
        stack_id="main-stack",
        family="llm",
        label="Qwen surgery stack",
        steps=(
            MergeStackStep(step_id="s1", method=MergeMethod.TIES, density=0.6, alpha=0.9),
            MergeStackStep(step_id="s2", method=MergeMethod.LASER, keep_ratio=0.75, target_rank=2),
        ),
    )
    applied = apply_merge_stack(tmp_path, "main-stack", plan, matrices, actor="alice")

    assert applied.snapshot.content_digest == before_digest
    assert applied.snapshot.actor == "alice"
    assert applied.current_digest == applied.preview.after_digest
    assert applied.export_gate.allowed is False
    assert applied.export_gate.impact_verdict == ForgeImpactVerdict.MISSING

    snapshots = list_stack_snapshots(tmp_path, "main-stack")
    assert len(snapshots) == 1
    assert snapshots[0].snapshot_id == applied.snapshot.snapshot_id

    undone = undo_merge_stack(tmp_path, "main-stack", applied.snapshot.snapshot_id)
    assert undone.verified is True
    assert undone.restored_digest == before_digest
    assert undone.restored_matrices == matrices


def test_undo_fails_closed_on_tampered_snapshot(tmp_path) -> None:
    matrices = _sample_matrices()
    plan = MergeStackPlan(
        stack_id="tamper-stack",
        steps=(MergeStackStep(step_id="s1", method=MergeMethod.DARE, drop_rate=0.2, seed=4),),
    )
    applied = apply_merge_stack(tmp_path, "tamper-stack", plan, matrices)

    snap_file = tmp_path / ".dataforge" / "merge_stacks" / "tamper-stack" / "snapshots" / f"{applied.snapshot.snapshot_id}.json"
    data = json.loads(snap_file.read_text(encoding="utf-8"))
    data["matrices_by_tensor"]["model.layers.0.mlp.down_proj.weight"][0][0] = 999.0
    snap_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(StudioError) as exc_info:
        undo_merge_stack(tmp_path, "tamper-stack", applied.snapshot.snapshot_id)
    assert exc_info.value.code == "DF116_DIGEST_MISMATCH"


@pytest.mark.parametrize("bad_id", ["../escape", "a/b", "", ".hidden", "bad id"])
def test_invalid_stack_id_rejected(tmp_path, bad_id: str) -> None:
    with pytest.raises(StudioError) as exc_info:
        MergeStackPlan(stack_id=bad_id)
    assert exc_info.value.code == "DF116_INVALID_ID"
    with pytest.raises(StudioError) as exc_info2:
        undo_merge_stack(tmp_path, "valid-stack", bad_id)
    assert exc_info2.value.code == "DF116_INVALID_ID"


@pytest.mark.parametrize(
    "verdict,current,evaluated,expected_allowed,expected_code",
    [
        (ForgeImpactVerdict.PASS, "abc123", "abc123", True, "EXPORT_ALLOWED"),
        (ForgeImpactVerdict.PASS, "abc123", "different", False, "DIGEST_MISMATCH"),
        (ForgeImpactVerdict.PASS, "abc123", None, False, "EVALUATED_DIGEST_MISSING"),
        (ForgeImpactVerdict.PASS, "   ", "   ", False, "CURRENT_DIGEST_MISSING"),
        (ForgeImpactVerdict.FAIL, "abc123", "abc123", False, "IMPACT_FAIL"),
        (ForgeImpactVerdict.STALE, "abc123", "abc123", False, "IMPACT_STALE"),
        (ForgeImpactVerdict.INCONCLUSIVE, "abc123", "abc123", False, "IMPACT_INCONCLUSIVE"),
        (ForgeImpactVerdict.MISSING, "abc123", "abc123", False, "IMPACT_MISSING"),
        (None, "abc123", "abc123", False, "IMPACT_MISSING"),
        ("UNKNOWN_STATE", "abc123", "abc123", False, "IMPACT_INVALID"),
    ],
)
def test_export_gate_fail_closed_matrix(
    verdict,
    current: str,
    evaluated: str | None,
    expected_allowed: bool,
    expected_code: str,
) -> None:
    decision = evaluate_export_gate(
        "stack-1",
        current,
        impact_verdict=verdict,
        evaluated_digest=evaluated,
    )
    assert decision.allowed is expected_allowed
    assert decision.reason_code == expected_code


def test_step_validation_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError):
        MergeStackStep(step_id="bad", method=MergeMethod.TIES, density=1.5)
    with pytest.raises(ValueError):
        MergeStackStep(step_id="bad", method=MergeMethod.DARE, drop_rate=1.0)
    with pytest.raises(ValueError):
        MergeStackStep(step_id="bad", method=MergeMethod.LASER, keep_ratio=-0.1)
    with pytest.raises(ValueError):
        MergeStackStep(step_id="bad", method=MergeMethod.TSV_M, k_per_task=0)
    with pytest.raises(ValueError):
        MergeStackStep(step_id="bad", method=MergeMethod.ISO_C, alpha=float("nan"))
