"""Shared, explicitly bounded research operations for CLI, Desktop and MCP."""

import json
from http.client import HTTPException, HTTPSConnection
from inspect import signature
from pathlib import Path
from sqlite3 import Error as DatabaseError
from urllib.parse import urlencode

from ..labs.model_git import ModelGitError
from ..research_map import batch_orchestrator as batch
from ..research_map import conflict_resolution as conflicts
from ..research_map import hypothesis_lab as lab
from ..research_map import paper_pipeline as paper
from ..research_map import supplemental_search as search
from ..research_map.formal_gate import verify_lean4_obligation
from ..security.paths import reject_link_ancestors
from ..security.project_gate import ProjectGateError, verify_project_target
from ..studio.fork_history_ops import resolve_model_git_db_path, revert_and_fork_branch
from ..studio.model_discovery import TargetHostProfile, discover_models
from ..studio.models import StudioError


def _crossref(query, meta):
    conn = HTTPSConnection("api.crossref.org", timeout=meta["timeout_seconds"])
    try:
        params = urlencode(
            {"query.bibliographic": query, "rows": 5, "select": "DOI,title,abstract"}
        )
        conn.request("GET", "/works?" + params)
        response = conn.getresponse()
        if response.status != 200:
            raise ConnectionError("Crossref request failed")
        raw = response.read(1_000_001)
        if len(raw) > 1_000_000:
            raise ConnectionError("Crossref response too large")
        items = json.loads(raw)["message"]["items"]
        return [
            {
                "doi": item["DOI"],
                "title": item["title"][0],
                "abstract": item.get("abstract"),
                "source_ref": "https://doi.org/" + item["DOI"],
            }
            for item in items
            if item.get("DOI") and item.get("title")
        ]
    except (HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ConnectionError("Invalid Crossref response") from exc
    finally:
        conn.close()


def _online(root, project, *, public_keywords, trigger_reason, context_key):
    approved = search.validate_approved_public_keywords(
        public_keywords,
        max_keywords=6,
        max_keyword_length=100,
    )
    return search.run_supplemental_search(
        root,
        project,
        trigger_reason=trigger_reason,
        context_key=context_key,
        project_goal=" ".join(approved),
        general_keywords=approved,
        approved_public_keywords=approved,
        require_approved_keywords=True,
        network_allowed=True,
        external_search_fn=_crossref,
        max_calls=2,
    )


def _run_bundle(
    root, project, *, orchestration_id, bundle_id, idempotency_key, expected_revision
):
    """Run only the separately approved paper whose ID and digest match this arm."""
    # Paper2Exec study IDs and the persisted workspace identity are distinct.
    workspace = Path(root).absolute()
    identity = verify_project_target(workspace, require_persisted_identity=True)
    db = resolve_model_git_db_path(workspace)
    reject_link_ancestors(db)
    if not db.is_file():
        raise ValueError(
            "Create a ModelGit checkpoint in Studio before batch-run"
        )
    pipeline = paper.get_paper_pipeline(root, project, bundle_id)
    digest = pipeline["bundle_digest"]

    def execute(context):
        result = paper.run_isolated_stage(
            root,
            project,
            bundle_id,
            expected_revision=pipeline["revision"],
            idempotency_key=idempotency_key,
        )
        run = result["isolated_run"]
        if (
            result["bundle_digest"] != digest
            or not run["verified"]
            or run["exit_code"] != 0
        ):
            raise ValueError("Unverified isolated run")
        return {
            "score": run["observed_metric"],
            "paired_measurement": False,
            "cost_summary": run["cost_summary"],
        }

    def fork(study, name, checkpoint, _key):
        branch = f"{study}/{name}"
        return revert_and_fork_branch(
            workspace, identity.project_id, checkpoint, branch, idempotency_key=branch
        )

    return batch.run_orchestration_bundle(
        root,
        project,
        orchestration_id,
        bundle_id,
        runner=execute,
        branch_creator=fork,
        observed_code_digest=digest,
        expected_revision=expected_revision,
        idempotency_key=idempotency_key,
    )


_TOOLS = {
    "batch-run": _run_bundle,
    "paper-list": paper.list_paper_pipelines,
    "paper-get": paper.get_paper_pipeline,
    "paper-extract": paper.extract_method_stage,
    "paper-run": paper.run_isolated_stage,
    "paper-cancel": paper.cancel_paper_pipeline,
    "experiment-list": lab.list_hypothesis_experiments,
    "experiment-get": lab.get_hypothesis_experiment,
    "experiment-propose": lab.propose_hypothesis_experiment,
    "experiment-from-conflict": lab.intake_from_df155_proposal,
    "batch-held-out": batch.held_out_spec,
    "batch-plan": batch.plan_batch_orchestration,
    "batch-status": batch.load_batch_orchestration,
    "batch-compare": batch.summarize_orchestration_comparison,
    "batch-cancel": batch.cancel_orchestration,
    "conflict-list": conflicts.load_conflict_ledger,
    "conflict-halt": conflicts.explain_and_halt,
    "sources-suggest": search.propose_local_supplemental_searches,
    "sources-search": search.run_supplemental_search,
    "sources-list": search.get_supplemental_state,
    "source-view": search.view_proposal_source,
}
# Desktop and CLI require explicit human confirmation. MCP has no review route.
_REVIEW = {
    "sources-online": _online,
    "lean-verify": verify_lean4_obligation,
    "paper-benefit": paper.record_project_benefit_stage,
    "paper-reproduction": paper.record_reproduction_stage,
    "experiment-evaluate": lab.run_hypothesis_experiment,
    "paper-approve": paper.approve_paper_pipeline,
    "experiment-approve": lab.approve_hypothesis_run,
    "batch-measure": batch.measure_orchestration,
    "batch-approve": batch.approve_batch_orchestration,
    "conflict-adapt": conflicts.adapt_known_method,
    "conflict-explore": conflicts.explore_new_hypothesis,
    "source-add": search.add_proposal_to_analysis,
    "source-dismiss": search.dismiss_proposal,
}
_RESERVED = {
    "df155_handoff_ref",
    "source_conflict_id",
    "source_decision_id",
    "compatibility_plan",
    "compatibility_methods",
    "compatibility_constraints",
    "conflict_ledger",
    "lean_executable",
    "build_runner",
    "kernel_runner",
    "verification_receipt",
    "sandbox_available",
    "opt_in",
    "timeout_s",
    "max_output_bytes",
    "root",
    "project",
    "experiment_fn",
    "evaluator_fn",
    "statistical_plan",
    "seed_manifest",
    "workspace_root",
    "project_id",
    "runner",
    "via_mcp",
    "actor_kind",
    "network_allowed",
    "allow_network",
    "auto_execute_external_code",
    "local_search_fn",
    "external_search_fn",
}


def describe(fn):
    params = signature(fn).parameters
    return {
        key: "required"
        if value.default is value.empty
        or key in {"expected_statement", "expected_lean_version"}
        else "optional"
        for key, value in params.items()
        if key not in _RESERVED
    }


def research_tool(
    root,
    project,
    payload,
    *,
    review=False,
    expected_project_id: str | None = None,
):
    if (
        not isinstance(project, str)
        or not project.strip()
        or project != project.strip()
        or project.startswith("-")
        or "/" in project
        or "\\" in project
        or ".." in project
        or "\0" in project
    ):
        raise ProjectGateError(
            "project_required",
            "A valid non-empty research project ID is required.",
        )
    if expected_project_id is not None:
        verify_project_target(
            root,
            expected_project_id=expected_project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
    if not isinstance(payload, dict) or set(payload) - {"operation", "inputs"}:
        raise ValueError("Only operation and inputs are accepted")
    op = payload.get("operation")
    values = payload.get("inputs", {})
    if not isinstance(op, str) or not op or not isinstance(values, dict):
        raise ValueError("Expected operation and an inputs object")
    if op == "catalog" and not review and not values:
        return {
            "operations": {key: describe(fn) for key, fn in _TOOLS.items()},
            "models": {
                "candidates": "required",
                "baseline": "optional",
                "host": "optional",
            },
            "requires_review": {key: describe(fn) for key, fn in _REVIEW.items()},
        }
    try:
        if op == "models" and not review:
            if set(values) - {"candidates", "baseline", "host"} or not isinstance(
                values.get("candidates"), list
            ):
                raise ValueError("Supply candidates, optional baseline and host")
            return discover_models(
                values["candidates"],
                baseline=values.get("baseline"),
                host=TargetHostProfile(**values.get("host", {})),
                offline=True,
            )
        fn = (_REVIEW if review else _TOOLS).get(op)
        if fn is None or values.keys() - describe(fn).keys():
            raise ValueError(
                "Unsupported operation or fields. Check catalog and review permissions."
            )
        if review and op.endswith("-approve"):
            values = dict(values, actor_kind="human")
        signature(fn).bind(root, project, **values)
        if op == "lean-verify":
            if not values.get("expected_statement") or not values.get(
                "expected_lean_version"
            ):
                raise ValueError("Supply the Lean statement and version to verify")
            receipt, _ = fn(root, project, opt_in=True, **values)
            return receipt
        return fn(root, project, **values)
    except (ModelGitError, DatabaseError, StudioError) as exc:
        raise ValueError(str(exc)) from exc
    except (TypeError, AttributeError, OverflowError, IndexError) as exc:
        raise ValueError(
            "Invalid research inputs. Check field names and types in catalog."
        ) from exc
