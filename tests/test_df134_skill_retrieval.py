from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.research_map.skill_bundle import build_paper2skill_bundle
from dataforge_workbench.research_map.skill_retrieval import (
    DEFAULT_MAX_INTRO_TOKENS,
    EXTERNAL_AGENT_COST_NOT_MEASURED,
    SKILL_INDEX_RELPATH,
    TOKEN_ESTIMATOR,
    LibraryGrant,
    SkillAccessDeniedError,
    SkillIndex,
    SkillRecord,
    benchmark_skill_retrieval,
    escape_fts5_query,
    estimate_tokens,
    skill_record_from_bundle,
)
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state import create_project


def _make_project(base: Path, folder: str, name: str) -> tuple[Path, str]:
    ws = base / folder
    ws.mkdir(parents=True, exist_ok=True)
    ident = create_project(
        ws,
        display_name=name,
        initializer=lambda root: init_workspace(root, persist_identity=False),
    )
    assert ident.project_id is not None
    return ws, ident.project_id


def _sample_paper2skill_bundle(project_id: str, title: str = "Rank Stabilized LoRA") -> dict[str, str]:
    project = {
        "id": project_id,
        "revision": 3,
        "map": {
            "title": title,
            "profile": "ml.train_merge",
            "schema_version": "2.0",
            "sources": [
                {
                    "id": "src-rslora",
                    "title": "A Rank Stabilization Scaling Factor",
                    "section": "Section 3",
                    "equation": "Eq. 4",
                    "url": "https://arxiv.org/abs/2312.03732",
                }
            ],
            "decisions": {
                "scaling": {
                    "id": "scaling",
                    "label": "Scaling rule",
                    "default_choice": "alpha_over_sqrt_r",
                    "choices": ["alpha_over_r", "alpha_over_sqrt_r"],
                    "rationale": "Preserves gradient variance at high rank.",
                }
            },
        },
    }
    return build_paper2skill_bundle(
        project,
        compile_artifacts=[
            {
                "artifact_id": "rslora_adapter",
                "state": "verified",
                "bundle_sha256": "abc123def456",
                "verification_receipt_id": "rcpt-001",
                "plan": {"summary": "Compute alpha / sqrt(r) adapter scaling."},
                "script_text": "def scale(alpha: float, rank: int) -> float:\n    return alpha / (rank ** 0.5)\n",
            }
        ],
    )


def test_ingest_from_build_paper2skill_bundle_and_progressive_disclosure() -> None:
    bundle = _sample_paper2skill_bundle("proj-alpha")
    rec = skill_record_from_bundle(bundle, scope="project")
    assert rec.owner_project_id == "proj-alpha"
    assert rec.library_id is None
    assert rec.version == "2.0.r3"
    assert "ml.train_merge" in rec.tags
    assert "rslora_adapter" in rec.tags
    assert "Rank Stabilized LoRA" in rec.body

    with SkillIndex() as index:
        indexed = index.ingest_paper2skill_bundle(bundle, scope="project")
        res = index.search_skills(
            "rank stabilized lora scaling",
            project_id="proj-alpha",
            grants=(),
            limit=5,
            max_intro_tokens=DEFAULT_MAX_INTRO_TOKENS,
        )
        assert res.token_estimator == TOKEN_ESTIMATOR
        assert res.total_intro_tokens <= DEFAULT_MAX_INTRO_TOKENS
        assert len(res.results) == 1
        card = res.results[0]
        assert card.skill_id == indexed.skill_id
        assert card.scope == "project"
        assert "body" not in card.to_dict()
        assert "```" not in card.summary

        doc = index.fetch_skill(indexed.skill_id, project_id="proj-alpha", grants=())
        assert doc.body == bundle["SKILL.md"]
        assert doc.body_tokens == estimate_tokens(bundle["SKILL.md"])
        assert doc.token_estimator == TOKEN_ESTIMATOR


def test_intro_token_budget_strictly_bounded_and_truncated() -> None:
    records = [
        SkillRecord(
            skill_id=f"skill-{idx:02d}",
            name=f"Transformer Optimization Skill {idx}",
            summary=(
                "Detailed optimization summary for transformer training stability, "
                "gradient clipping, cosine warmup scheduling, mixed precision scaling, "
                "and memory-efficient checkpointing across multi-layer decoders."
            ),
            body="Full operator implementation body.\n" * 80,
            tags=("transformer", "optimization", "training"),
            scope="project",
            owner_project_id="proj-budget",
        )
        for idx in range(20)
    ]
    with SkillIndex() as index:
        index.bulk_upsert_skills(records)
        res = index.search_skills(
            "transformer optimization stability",
            project_id="proj-budget",
            grants=(),
            limit=10,
            max_intro_tokens=300,
        )
        assert res.truncated is True
        assert res.total_matches == 20
        assert res.results
        assert res.total_intro_tokens <= 300
        assert sum(item.intro_tokens for item in res.results) == res.total_intro_tokens
        serialized = json.dumps(
            [item.to_dict() for item in res.results],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        # Compact list payload stays within budget (tiny JSON bracket/comma margin accounted).
        assert estimate_tokens(serialized) <= 300 + len(res.results)

        # Very tight budget trims top card summary deterministically rather than exceeding cap.
        tiny = index.search_skills(
            "transformer optimization",
            project_id="proj-budget",
            grants=(),
            limit=5,
            max_intro_tokens=35,
        )
        assert tiny.truncated is True
        assert tiny.total_intro_tokens <= 35
        assert len(tiny.results) == 1
        assert tiny.results[0].summary.endswith("…")


def test_project_scoping_and_cross_project_denial() -> None:
    secret_a = SkillRecord(
        skill_id="private-proj-a-recipe",
        name="Alpha Secret Recipe",
        summary="Private calibration coefficients for project Alpha.",
        body="SECRET_ALPHA_PAYLOAD",
        tags=("calibration", "secret"),
        scope="project",
        owner_project_id="proj-A",
    )
    public_b = SkillRecord(
        skill_id="private-proj-b-recipe",
        name="Beta Calibration Recipe",
        summary="Calibration coefficients for project Beta.",
        body="BETA_PAYLOAD",
        tags=("calibration",),
        scope="project",
        owner_project_id="proj-B",
    )
    with SkillIndex() as index:
        index.bulk_upsert_skills((secret_a, public_b))

        res_a = index.search_skills("calibration", project_id="proj-A", grants=())
        assert [item.skill_id for item in res_a.results] == ["private-proj-a-recipe"]

        res_b = index.search_skills("calibration", project_id="proj-B", grants=())
        assert [item.skill_id for item in res_b.results] == ["private-proj-b-recipe"]

        # Guessing Project A's skill_id from Project B must fail without leaking metadata.
        with pytest.raises(SkillAccessDeniedError) as exc:
            index.fetch_skill("private-proj-a-recipe", project_id="proj-B", grants=())
        assert "Alpha Secret" not in str(exc.value)
        assert "SECRET_ALPHA_PAYLOAD" not in str(exc.value)
        assert "proj-A" not in str(exc.value)


def test_shared_library_grants_permission_versions_and_instant_revocation() -> None:
    shared_v1 = SkillRecord(
        skill_id="shared-rope-v1",
        name="RoPE Scaling v1",
        summary="Rotary base theta extension baseline.",
        body="ROPE_V1_BODY",
        tags=("rope", "rotary"),
        scope="shared_library",
        library_id="lib-core",
        permission_version=1,
    )
    shared_v2 = SkillRecord(
        skill_id="shared-rope-v2",
        name="RoPE Scaling v2",
        summary="Updated rotary base theta extension requiring permission v2.",
        body="ROPE_V2_BODY",
        tags=("rope", "rotary"),
        scope="shared_library",
        library_id="lib-core",
        permission_version=2,
    )
    with SkillIndex() as index:
        index.bulk_upsert_skills((shared_v1, shared_v2))

        # No grants -> invisible.
        assert index.search_skills("rope", project_id="proj-A", grants=()).results == ()

        # Grant belonging to proj-B cannot authorize proj-A.
        wrong_proj_grant = (LibraryGrant(library_id="lib-core", project_id="proj-B", permission_version=2),)
        assert index.search_skills("rope", project_id="proj-A", grants=wrong_proj_grant).results == ()

        # Version 1 grant sees v1 only, never v2.
        grant_v1 = (LibraryGrant(library_id="lib-core", project_id="proj-A", permission_version=1),)
        res_v1 = index.search_skills("rope", project_id="proj-A", grants=grant_v1)
        assert [item.skill_id for item in res_v1.results] == ["shared-rope-v1"]
        with pytest.raises(SkillAccessDeniedError):
            index.fetch_skill("shared-rope-v2", project_id="proj-A", grants=grant_v1)

        # Version 2 grant sees both v1 and v2.
        grant_v2 = (LibraryGrant(library_id="lib-core", project_id="proj-A", permission_version=2),)
        res_v2 = index.search_skills("rope", project_id="proj-A", grants=grant_v2)
        assert {item.skill_id for item in res_v2.results} == {"shared-rope-v1", "shared-rope-v2"}
        assert index.fetch_skill("shared-rope-v2", project_id="proj-A", grants=grant_v2).body == "ROPE_V2_BODY"

        # Revoking the library grant (even alongside an older active grant) denies immediately.
        revoked_mix = (
            LibraryGrant(library_id="lib-core", project_id="proj-A", permission_version=1, revoked=False),
            LibraryGrant(library_id="lib-core", project_id="proj-A", permission_version=2, revoked=True),
        )
        assert index.search_skills("rope", project_id="proj-A", grants=revoked_mix).results == ()
        with pytest.raises(SkillAccessDeniedError):
            index.fetch_skill("shared-rope-v1", project_id="proj-A", grants=revoked_mix)

        # Revoking a single skill removes it immediately from search and fetch.
        assert index.revoke_skill("shared-rope-v1") is True
        res_after = index.search_skills("rope", project_id="proj-A", grants=grant_v2)
        assert [item.skill_id for item in res_after.results] == ["shared-rope-v2"]
        with pytest.raises(SkillAccessDeniedError):
            index.fetch_skill("shared-rope-v1", project_id="proj-A", grants=grant_v2)

        # Bumping skill permission_version past grant denies immediately.
        assert index.set_skill_permission_version("shared-rope-v2", 3) is True
        assert index.search_skills("rope", project_id="proj-A", grants=grant_v2).results == ()
        with pytest.raises(SkillAccessDeniedError):
            index.fetch_skill("shared-rope-v2", project_id="proj-A", grants=grant_v2)


def test_workspace_persistence_project_gate_and_symlink_rejection(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-a", "Project Alpha")
    _ws_b, pid_b = _make_project(tmp_path, "proj-b", "Project Beta")

    with SkillIndex(workspace=ws_a, expected_project_id=pid_a) as index:
        assert Path(index.db_path) == ws_a / SKILL_INDEX_RELPATH
        index.upsert_skill(
            SkillRecord(
                skill_id="ws-skill-1",
                name="Workspace Persisted Skill",
                summary="Stored on disk under research_map/skills/index.sqlite3.",
                body="PERSISTED_BODY",
                tags=("persisted",),
                scope="project",
                owner_project_id=pid_a,
            )
        )
        # Wrong project_id rejected by destination-time gate.
        with pytest.raises(ProjectGateError) as exc:
            index.search_skills("persisted", project_id=pid_b, grants=())
        assert exc.value.code == "project_mismatch"

    # Re-open from disk and confirm persistence.
    with SkillIndex(workspace=ws_a, expected_project_id=pid_a) as reopened:
        assert reopened.fetch_skill("ws-skill-1", project_id=pid_a, grants=()).body == "PERSISTED_BODY"

    # Symlink workspace rejected.
    link_ws = tmp_path / "link-ws"
    link_ws.symlink_to(ws_a, target_is_directory=True)
    with pytest.raises(ProjectGateError) as exc:
        SkillIndex(workspace=link_ws, expected_project_id=pid_a)
    assert exc.value.code == "project_required"

    # Symlink index file rejected.
    outside_db = tmp_path / "outside.sqlite3"
    outside_db.write_bytes(b"")
    link_db = tmp_path / "link.sqlite3"
    link_db.symlink_to(outside_db)
    with pytest.raises(ValueError, match="[Ss]ymlink"):
        SkillIndex(db_path=link_db)


def test_fts5_query_escaping_handles_adversarial_inputs() -> None:
    record = SkillRecord(
        skill_id="escape-target",
        name="Low-Rank OR NEAR Adapter",
        summary="Handles quotes, hyphens, and boolean keywords safely.",
        body="Body text with term alpha and beta.",
        tags=("low-rank", "near", "or"),
        scope="project",
        owner_project_id="proj-safe",
    )
    adversarial_queries = (
        "",
        "   ",
        "---",
        '"""',
        "OR AND NOT NEAR",
        'low-rank "adapter" OR (NEAR/2 *foo*) ^bar +baz',
        "name:secret; DROP TABLE skills; --",
        "''' OR 1=1 --",
        "a[b]{c}(d)",
    )
    with SkillIndex() as index:
        index.upsert_skill(record)
        for bad_query in adversarial_queries:
            res = index.search_skills(bad_query, project_id="proj-safe", grants=())
            assert res.total_intro_tokens <= DEFAULT_MAX_INTRO_TOKENS
        # Index remains intact after SQL/FTS injection attempts.
        assert index.count_skills() == 1
        assert escape_fts5_query("OR NEAR/3 -foo") == '"near" OR "3" OR "foo"'
        assert escape_fts5_query("OR") == '"or"'
        assert escape_fts5_query("?!@#$%") == ""


def test_benchmark_scales_10_1000_10000_bounded_intro_and_fast() -> None:
    t0 = time.perf_counter()
    results = benchmark_skill_retrieval(scales=(10, 1000, 10000), top_k=5, max_intro_tokens=500)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 5.0, f"Benchmark took too long: {elapsed_s:.2f}s"

    assert [r.scale for r in results] == [10, 1000, 10000]
    for item in results:
        assert item.token_estimator == TOKEN_ESTIMATOR
        assert item.external_agent_cost == EXTERNAL_AGENT_COST_NOT_MEASURED
        assert item.max_intro_tokens <= 500
        assert item.avg_intro_tokens <= 500
        assert item.recall_at_k >= 0.9
        assert item.total_session_tokens > 0
        assert item.avg_query_ms >= 0.0
        assert item.p95_query_ms >= item.avg_query_ms or item.query_count <= 2
