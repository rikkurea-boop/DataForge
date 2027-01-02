"""DF-153 tests: method-level compatibility planner for Paper2Exec batches."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dataforge_workbench.research_map import (
    EvidenceRef,
    MethodSpec,
    ProjectConstraints,
    ResourceEstimate,
    RevisionConflictError,
    WeightRegionAccess,
    analyze_method_compatibility,
    get_compatibility_plan,
    ingest_batch_sources,
    save_compatibility_plan,
    update_compatibility_constraints,
)


def _method(
    method_id: str,
    *,
    item_id: str | None = None,
    purpose: str = "Adjust behavior",
    provenance: str = "author_explicit",
    regions: list[WeightRegionAccess] | None = None,
    step: str = "step_1",
    depends_on: list[str] | None = None,
    vram_gb: float | None = 4.0,
    required_components: list[str] | None = None,
    missing_evidence: list[str] | None = None,
    goal_tags: list[str] | None = None,
    source_version: int = 1,
    source_sha256: str = "",
) -> MethodSpec:
    return MethodSpec(
        method_id=method_id,
        item_id=item_id or f"item-{method_id}",
        paper_id=f"paper-{method_id}",
        purpose=purpose,
        provenance=provenance,
        source_version=source_version,
        source_sha256=source_sha256,
        evidence_refs=[EvidenceRef(location="Sec 3.1, p.4", evidence_id=f"ev-{method_id}")],
        weight_regions=regions if regions is not None else [],
        training_step=step,
        depends_on=depends_on or [],
        resource_estimate=ResourceEstimate(
            vram_gb=vram_gb,
            measurement_status="estimated" if vram_gb is not None else "unknown",
        ),
        required_components=required_components or [],
        missing_evidence=missing_evidence or [],
        goal_tags=goal_tags or [],
    )


def _find_group(report: dict, methods: list[str]) -> dict:
    target = sorted(methods)
    for g in report["groups"]:
        if g["methods"] == target:
            return g
    raise AssertionError(f"Group {target} not found in {[g['methods'] for g in report['groups']]}")


def test_pairwise_freeze_vs_update_conflict_and_sequential_order():
    freeze_m = _method(
        "freeze_emb",
        purpose="Freeze embeddings",
        regions=[WeightRegionAccess(region="embeddings", access="freeze", step="step_1")],
    )
    update_same_step = _method(
        "update_emb_s1",
        purpose="Update embeddings step 1",
        regions=[WeightRegionAccess(region="embeddings", access="update", step="step_1")],
    )
    update_later_step = _method(
        "update_emb_s2",
        purpose="Update embeddings step 2",
        step="step_2",
        regions=[WeightRegionAccess(region="embeddings", access="update", step="step_2")],
    )

    report = analyze_method_compatibility([freeze_m, update_same_step, update_later_step])

    conflict = _find_group(report, ["freeze_emb", "update_emb_s1"])
    assert conflict["verdict"] == "incompatible"
    assert conflict["minimal_failing_subset"] == ["freeze_emb", "update_emb_s1"]
    assert conflict["generated_rules"][0]["expr"] == "not (freeze_emb and update_emb_s1)"

    seq = _find_group(report, ["freeze_emb", "update_emb_s2"])
    assert seq["verdict"] == "compatible_sequential"
    assert seq["sequential_hints"][0]["order"] == ["freeze_emb", "update_emb_s2"]

    triple = _find_group(report, ["freeze_emb", "update_emb_s1", "update_emb_s2"])
    assert triple["verdict"] == "incompatible"
    assert triple["minimal_failing_subset"] == ["freeze_emb", "update_emb_s1"]


def test_agent_inferred_and_missing_evidence_stay_uncertain_never_incompatible():
    author_m = _method(
        "author_freeze",
        regions=[WeightRegionAccess(region="embeddings", access="freeze", step="step_1")],
    )
    inferred_m = _method(
        "inferred_update",
        provenance="agent_inferred",
        regions=[
            WeightRegionAccess(
                region="embeddings",
                access="update",
                step="step_1",
                provenance="agent_inferred",
            )
        ],
    )
    incomplete_m = _method(
        "incomplete_method",
        regions=[],
        missing_evidence=["Missing equation for gating weight"],
    )

    report = analyze_method_compatibility([author_m, inferred_m, incomplete_m])
    pair = _find_group(report, ["author_freeze", "inferred_update"])
    assert pair["verdict"] == "uncertain"
    assert any(n["kind"] == "inferred_conflict" for n in pair["uncertain_notes"])

    single_incomplete = _find_group(report, ["incomplete_method"])
    assert single_incomplete["verdict"] == "uncertain"
    assert any(n["kind"] == "missing_evidence" for n in single_incomplete["uncertain_notes"])


def test_three_way_resource_limit_cycle_duplicate_and_architecture_mismatch():
    a = _method(
        "m_a",
        purpose="LoRA A",
        vram_gb=5.0,
        regions=[WeightRegionAccess(region="attn_q", access="write", step="step_1")],
    )
    b = _method(
        "m_b",
        purpose="LoRA B",
        vram_gb=5.0,
        regions=[WeightRegionAccess(region="attn_k", access="write", step="step_1")],
    )
    c = _method(
        "m_c",
        purpose="LoRA C",
        vram_gb=5.0,
        regions=[WeightRegionAccess(region="attn_v", access="write", step="step_1")],
    )
    # Pairwise VRAM = 10 <= 12 (OK), triple VRAM = 15 > 12 (EXCEEDED!)
    res_report = analyze_method_compatibility(
        [a, b, c], ProjectConstraints(vram_budget_gb=12.0)
    )
    assert _find_group(res_report, ["m_a", "m_b"])["verdict"] == "compatible"
    assert _find_group(res_report, ["m_a", "m_c"])["verdict"] == "compatible"
    assert _find_group(res_report, ["m_b", "m_c"])["verdict"] == "compatible"
    triple = _find_group(res_report, ["m_a", "m_b", "m_c"])
    assert triple["verdict"] == "resource_exceeded"
    assert triple["minimal_failing_subset"] == ["m_a", "m_b", "m_c"]

    # Dependency cycle A <-> B
    cyc_a = _method(
        "cyc_a",
        depends_on=["cyc_b"],
        regions=[WeightRegionAccess(region="r1", access="read", step="step_1")],
    )
    cyc_b = _method(
        "cyc_b",
        depends_on=["cyc_a"],
        regions=[WeightRegionAccess(region="r2", access="read", step="step_1")],
    )
    cyc_report = analyze_method_compatibility([cyc_a, cyc_b])
    cyc_group = _find_group(cyc_report, ["cyc_a", "cyc_b"])
    assert cyc_group["verdict"] == "incompatible"
    assert any(r["kind"] == "dependency_cycle" for r in cyc_group["reasons"])
    assert cyc_group["recommended_order"] == []

    # Duplicate methods
    dup1 = _method(
        "dup1",
        purpose="Same sampling",
        regions=[WeightRegionAccess(region="sampler", access="write", step="step_1")],
    )
    dup2 = _method(
        "dup2",
        purpose="same   sampling",
        regions=[WeightRegionAccess(region="sampler", access="write", step="step_1")],
    )
    dup_report = analyze_method_compatibility([dup1, dup2])
    assert _find_group(dup_report, ["dup1", "dup2"])["verdict"] == "duplicate_method"

    # Architecture mismatch
    arch_m = _method(
        "moe_only",
        required_components=["moe_router"],
        regions=[WeightRegionAccess(region="router", access="write", step="step_1")],
    )
    arch_report = analyze_method_compatibility(
        [arch_m], ProjectConstraints(target_architecture_components=["attention", "mlp"])
    )
    arch_group = _find_group(arch_report, ["moe_only"])
    assert arch_group["verdict"] == "not_applicable"
    assert arch_group["reasons"][0]["missing_components"] == ["moe_router"]


def test_bounded_search_and_forbidden_rule_rejection():
    methods = [
        _method(
            f"m{i}",
            goal_tags=["translation"] if i < 2 else [],
            regions=[WeightRegionAccess(region=f"r{i}", access="write", step="step_1")],
        )
        for i in range(5)
    ]
    report = analyze_method_compatibility(
        methods, ProjectConstraints(goal_tags=["translation"], max_groups=5)
    )
    assert report["summary"]["evaluated_groups"] == 5
    assert report["summary"]["not_evaluated_groups"] > 0
    assert len(report["not_evaluated_groups"]) == report["summary"]["not_evaluated_groups"]

    with pytest.raises(ValueError, match="Forbidden constraint expression"):
        ProjectConstraints(user_rules=[{"expr": "__import__('os').system('id')"}])


def test_persistence_constraint_update_and_selective_source_invalidation(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    doc_a = tmp_path / "a.txt"
    doc_b = tmp_path / "b.txt"
    doc_a.write_text("Freeze all embeddings at step 1.\n", encoding="utf-8")
    doc_b.write_text("Adjust sampling temperature.\n", encoding="utf-8")

    batch = ingest_batch_sources(ws, "proj1", [str(doc_a), str(doc_b)])
    by_name = {i["display_name"]: i for i in batch["items"]}
    item_a = by_name["a.txt"]
    item_b = by_name["b.txt"]

    m_a = _method(
        "m_a",
        item_id=item_a["item_id"],
        source_version=item_a["version"],
        source_sha256=item_a["content_sha256"],
        vram_gb=6.0,
        regions=[WeightRegionAccess(region="embeddings", access="freeze", step="step_1")],
    )
    m_b = _method(
        "m_b",
        item_id=item_b["item_id"],
        source_version=item_b["version"],
        source_sha256=item_b["content_sha256"],
        vram_gb=6.0,
        regions=[WeightRegionAccess(region="sampler", access="write", step="step_1")],
    )

    saved = save_compatibility_plan(ws, "proj1", [m_a, m_b], {"vram_budget_gb": 16.0})
    assert saved["revision"] == 1
    assert _find_group(saved, ["m_a", "m_b"])["verdict"] == "compatible"

    # Expected revision CAS blocks stale writes
    with pytest.raises(RevisionConflictError):
        update_compatibility_constraints(ws, "proj1", {"vram_budget_gb": 8.0}, expected_revision=0)

    tightened = update_compatibility_constraints(ws, "proj1", {"vram_budget_gb": 8.0}, expected_revision=1)
    assert tightened["revision"] == 2
    assert _find_group(tightened, ["m_a", "m_b"])["verdict"] == "resource_exceeded"

    # Modify doc_a only -> re-ingest bumps version -> m_a and [m_a, m_b] turn stale, [m_b] stays valid!
    doc_a.write_text("Updated paper A: update embeddings at step 2.\n", encoding="utf-8")
    ingest_batch_sources(ws, "proj1", [str(doc_a)])

    after = get_compatibility_plan(ws, "proj1")
    assert _find_group(after, ["m_a"])["verdict"] == "stale"
    assert _find_group(after, ["m_a", "m_b"])["verdict"] == "stale"
    assert _find_group(after, ["m_b"])["verdict"] == "compatible"
    assert _find_group(after, ["m_b"])["stale"] is False


def test_cli_compat_roundtrip(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    payload = {
        "methods": [
            {
                "method_id": "freeze_x",
                "item_id": "it1",
                "paper_id": "p1",
                "purpose": "Freeze X",
                "weight_regions": [{"region": "x", "access": "freeze", "step": "step_1"}],
                "resource_estimate": {"vram_gb": 4, "measurement_status": "estimated"},
            },
            {
                "method_id": "update_x",
                "item_id": "it2",
                "paper_id": "p2",
                "purpose": "Update X",
                "weight_regions": [{"region": "x", "access": "update", "step": "step_1"}],
                "resource_estimate": {"vram_gb": 4, "measurement_status": "estimated"},
            },
        ],
        "constraints": {"vram_budget_gb": 16},
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dataforge_workbench.cli",
            "research-map",
            "compat-analyze",
            "cli-proj",
            "--workspace",
            str(ws),
            "--payload",
            json.dumps(payload),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["project_id"] == "cli-proj"
    assert _find_group(out, ["freeze_x", "update_x"])["verdict"] == "incompatible"

    proc_get = subprocess.run(
        [
            sys.executable,
            "-m",
            "dataforge_workbench.cli",
            "research-map",
            "compat-get",
            "cli-proj",
            "--workspace",
            str(ws),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    got = json.loads(proc_get.stdout)
    assert got["revision"] == 1
    assert got["summary"]["incompatible"] == 1


def test_same_step_write_write_conflict_timing_and_provenance():
    kv_a = _method(
        "dory2_last_loop_kv",
        purpose="Keep only final-loop KV cache",
        step="inference_step_2",
        regions=[
            WeightRegionAccess(
                region="recurrent_attn_kv_cache",
                access="write",
                step="inference_step_2",
                timing_mandatory=True,
            )
        ],
    )
    kv_b = _method(
        "dory2_self_spec_decode",
        purpose="Self-speculative KV cache rewriting",
        step="inference_step_2",
        regions=[
            WeightRegionAccess(
                region="recurrent_attn_kv_cache",
                access="write",
                step="inference_step_2",
                timing_mandatory=True,
            )
        ],
    )
    report = analyze_method_compatibility([kv_a, kv_b])
    pair = _find_group(report, ["dory2_last_loop_kv", "dory2_self_spec_decode"])
    assert pair["verdict"] == "incompatible"
    assert pair["minimal_failing_subset"] == ["dory2_last_loop_kv", "dory2_self_spec_decode"]
    assert any(r["kind"] == "weight_region_conflict" for r in pair["reasons"])
    assert any(rule["expr"] == "not (dory2_last_loop_kv and dory2_self_spec_decode)" for rule in pair["generated_rules"])

    # Reorderable write/write -> uncertain (never hard incompatible)
    kv_b_flex = _method(
        "dory2_self_spec_decode",
        purpose="Self-speculative KV cache rewriting",
        step="inference_step_2",
        regions=[
            WeightRegionAccess(
                region="recurrent_attn_kv_cache",
                access="write",
                step="inference_step_2",
                timing_mandatory=False,
            )
        ],
    )
    flex_pair = _find_group(
        analyze_method_compatibility([kv_a, kv_b_flex]),
        ["dory2_last_loop_kv", "dory2_self_spec_decode"],
    )
    assert flex_pair["verdict"] == "uncertain"
    assert any(n["kind"] == "concurrent_write_reorderable" for n in flex_pair["uncertain_notes"])

    # Agent-inferred write/write -> uncertain (inferred_conflict)
    kv_b_inf = _method(
        "dory2_self_spec_decode",
        purpose="Self-speculative KV cache rewriting",
        provenance="agent_inferred",
        step="inference_step_2",
        regions=[
            WeightRegionAccess(
                region="recurrent_attn_kv_cache",
                access="write",
                step="inference_step_2",
                timing_mandatory=True,
                provenance="agent_inferred",
            )
        ],
    )
    inf_pair = _find_group(
        analyze_method_compatibility([kv_a, kv_b_inf]),
        ["dory2_last_loop_kv", "dory2_self_spec_decode"],
    )
    assert inf_pair["verdict"] == "uncertain"
    assert any(n["kind"] == "inferred_conflict" for n in inf_pair["uncertain_notes"])

    # Different steps -> compatible_sequential
    kv_b_later = _method(
        "dory2_self_spec_decode",
        purpose="Self-speculative KV cache rewriting",
        step="inference_step_3",
        regions=[
            WeightRegionAccess(
                region="recurrent_attn_kv_cache",
                access="write",
                step="inference_step_3",
                timing_mandatory=True,
            )
        ],
    )
    seq_pair = _find_group(
        analyze_method_compatibility([kv_a, kv_b_later]),
        ["dory2_last_loop_kv", "dory2_self_spec_decode"],
    )
    assert seq_pair["verdict"] == "compatible_sequential"

