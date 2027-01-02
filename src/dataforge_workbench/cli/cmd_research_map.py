"""Offline research projects shared by the CLI and Desktop."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from ..research_map import (
    ALGORITHM_REGISTRY,
    AUTONOMY_MODES,
    FORMAL_ENGINES,
    VALID_HANDOFF_TARGETS,
    ResearchMapStore,
    RevisionConflictError,
    SandboxedResearchRunner,
    SimulationSpec,
    append_negative_result,
    attach_batch_resource,
    build_studio_handoff_spec,
    detect_formal_runtimes,
    evaluate_benchmark_aggregation,
    export_paper2skill,
    get_batch,
    get_compatibility_plan,
    heartbeat_session,
    ingest_batch_sources,
    ingest_paper_source,
    list_batches,
    list_compile_artifacts,
    list_negative_results,
    list_proof_receipts,
    list_sessions,
    load_autonomy_policy,
    load_compile_artifact,
    m2n2_example,
    no_code_example,
    pack_experiment_bundle,
    propose_revision,
    record_human_approval,
    record_hypothesis,
    register_session,
    retry_batch_item,
    run_declarative_simulation,
    run_pre_gpu_smoke_checks,
    save_compatibility_plan,
    set_autonomy_policy,
    simulate_m2n2,
    submit_compile_analysis,
    submit_compile_codegen,
    submit_compile_plan,
    unpack_experiment_bundle,
    update_compatibility_constraints,
    upsert_decision,
    verify_lean4_obligation,
    verify_m2n2_exhaustive_3x3,
    verify_non_m2n2,
    verify_sympy_obligation,
    verify_z3_obligation,
)
from ..research_map.schema_v2 import PROFILES

EXAMPLES = {"m2n2": m2n2_example, "no-code": no_code_example}


def add_research_map_subparsers(commands):
    actions = commands.add_parser("research-map").add_subparsers(
        dest="action", required=True
    )
    for action in (
        "list-examples",
        "list-projects",
        "init",
        "inspect",
        "branch",
        "preview",
        "run",
        "compare",
        "export-bundle",
        "ingest",
        "batch-ingest",
        "batch-list",
        "batch-get",
        "batch-retry",
        "batch-attach",
        "compat-analyze",
        "research-tool",
        "research-review",
        "compat-get",
        "compat-constraints",
        "pack",
        "unpack",
        "upgrade-v2",
        "fidelity-get",
        "fidelity-put",
        "discrepancy-resolve",
        "invalidate",
        "skill-export",
        "skill-search",
        "session-register",
        "session-heartbeat",
        "session-list",
        "decision-upsert",
        "simulate",
        "oracle-verify",
        "revision-propose",
        "compile-plan",
        "compile-analysis",
        "compile-codegen",
        "compile-get",
        "approve-bundle",
        "verify-run",
        "autonomy-get",
        "autonomy-set",
        "smoke-check",
        "hypothesis-add",
        "negative-result-add",
        "negative-result-list",
        "eval-compare",
        "studio-handoff",
        "formal-status",
        "formal-verify",
        "proof-list",
    ):
        p = actions.add_parser(action)
        p.add_argument("--json", action="store_true")
        p.add_argument("--workspace", type=Path, default=Path.cwd())
        if action in ("list-examples", "list-projects", "batch-list"):
            continue
        if action == "init":
            p.add_argument("example_id", choices=EXAMPLES)
            p.add_argument("--project-id")
            continue
        if action == "batch-ingest":
            p.add_argument("project_id")
            p.add_argument("--payload")
            p.add_argument("--source", action="append", default=[])
            p.add_argument("--dataforge-project-id")
            p.add_argument("--expected-revision", type=int)
            continue
        if action == "batch-retry":
            p.add_argument("project_id")
            p.add_argument("--item-id", required=True)
            p.add_argument("--source")
            p.add_argument("--expected-revision", type=int)
            continue
        if action == "batch-attach":
            p.add_argument("project_id")
            p.add_argument("--item-id", required=True)
            p.add_argument("--payload", required=True)
            p.add_argument("--expected-revision", type=int)
            continue
        if action in ("compat-analyze", "compat-constraints"):
            p.add_argument("project_id")
            p.add_argument("--payload", required=True)
            p.add_argument("--expected-revision", type=int)
            continue
        if action in ("research-tool", "research-review"):
            p.add_argument("project_id")
            p.add_argument("--payload", required=True)
            if action == "research-review":
                p.add_argument("--confirm-review", action="store_true", required=True)
            continue
        if action == "compat-get":
            p.add_argument("project_id")
            continue
        if action in ("ingest", "unpack"):
            p.add_argument("source")
            p.add_argument("--project-id")
            if action == "ingest":
                p.add_argument("--repo", type=Path)
                p.add_argument("--title")
                p.add_argument("--text")
            continue
        if action == "session-register":
            p.add_argument("--agent-name", required=True)
            p.add_argument("--client-kind", default="cli")
            p.add_argument("--project-id")
            continue
        if action == "session-heartbeat":
            p.add_argument("session_id")
            p.add_argument("--status", default="active")
            p.add_argument("--action", dest="current_action")
            continue
        if action == "session-list":
            p.add_argument("--stale-after", type=int, default=300)
            continue
        if action == "skill-search":
            p.add_argument("--query", required=True)
            p.add_argument("--project-id", default=None)
            p.add_argument("--limit", type=int, default=5)
            continue
        if action == "oracle-verify":
            p.add_argument(
                "--suite", choices=("m2n2_3x3", "non_m2n2", "all"), default="all"
            )
            continue
        if action == "formal-status":
            continue
        if action == "autonomy-get":
            continue
        if action == "autonomy-set":
            p.add_argument("--mode", required=True, choices=AUTONOMY_MODES)
            p.add_argument("--actor", required=True)
            p.add_argument("--max-timeout-s", type=float, default=30.0)
            p.add_argument("--max-output-bytes", type=int, default=131_072)
            p.add_argument("--allow-project", action="append", default=None)
            continue
        p.add_argument("project_id")
        if action in (
            "compile-plan",
            "compile-analysis",
            "compile-codegen",
            "smoke-check",
            "hypothesis-add",
            "negative-result-add",
            "eval-compare",
            "formal-verify",
        ):
            p.add_argument("--payload", required=True)
        if action in ("compile-analysis", "compile-codegen", "approve-bundle", "verify-run"):
            p.add_argument("--artifact-id", required=True)
        if action == "compile-get":
            p.add_argument("--artifact-id")
        if action == "approve-bundle":
            p.add_argument("--bundle-sha256", required=True)
            p.add_argument("--actor", required=True)
        if action == "verify-run":
            p.add_argument("--timeout-s", type=float, default=15.0)
        if action == "studio-handoff":
            p.add_argument("--branch", required=True)
            p.add_argument("--target", choices=VALID_HANDOFF_TARGETS, default="local_ssh")
            p.add_argument("--smoke-report", required=True)
            p.add_argument("--merge-method")
        if action == "formal-verify":
            p.add_argument("--engine", required=True, choices=FORMAL_ENGINES)
            p.add_argument("--opt-in", action="store_true")
        if action == "skill-export":
            p.add_argument("--out-dir", required=True, type=Path)
            p.add_argument("--overwrite", action="store_true")
        if action in ("revision-propose", "decision-upsert"):
            p.add_argument("--payload", required=True)
        if action == "revision-propose":
            p.add_argument("--expected-revision", required=True, type=int)
        if action == "simulate":
            p.add_argument(
                "--algorithm-id",
                choices=ALGORITHM_REGISTRY,
                default="m2n2.legacy_count.v1",
            )
            p.add_argument("--params", default="{}")
        if action == "upgrade-v2":
            p.add_argument("--profile", choices=PROFILES, default=PROFILES[0])
        if action in ("fidelity-get", "fidelity-put", "discrepancy-resolve"):
            p.add_argument("--claim-id", required=action != "fidelity-get")
        if action == "fidelity-put":
            p.add_argument("--payload", required=True)
        if action == "discrepancy-resolve":
            p.add_argument("--discrepancy-id", required=True)
            p.add_argument(
                "--resolution",
                required=True,
                choices=("paper_literal", "repo_canonical"),
            )
            p.add_argument("--rationale", default="")
        if action == "invalidate":
            p.add_argument("--level", required=True, choices=("source", "spec", "code"))
            p.add_argument("--hash", required=True)
        if action == "pack":
            p.add_argument("--out", required=True, type=Path)
            p.add_argument("--branch", action="append")
            p.add_argument("--no-runs", action="store_true")
        if action == "inspect":
            p.add_argument(
                "--allow-missing", action="store_true", help=argparse.SUPPRESS
            )
        if action in ("branch", "run"):
            p.add_argument("--expected-revision", type=int)
        if action == "branch":
            for flag in ("parent", "branch-id", "name", "params"):
                p.add_argument("--" + flag, required=True)
        if action in ("preview", "run"):
            p.add_argument("--branch", required=True)
        if action == "preview":
            p.add_argument("--compare-to")
        if action == "run":
            p.add_argument("--idempotency-key")
        if action == "compare":
            p.add_argument("branch_a")
            p.add_argument("branch_b")
        if action == "export-bundle":
            p.add_argument("--out-dir", required=True, type=Path)


def _branch(project, key):
    if key not in project["branches"]:
        raise ValueError(f"Unknown branch: {key}")
    return project["branches"][key]


def _run(store, project, args):
    if (
        not project["map"]["executable"]
        or project["map"]["nodes"][0]["id"] != "mate-selection"
    ):
        raise ValueError("Paper has no executable simulation")
    rule = _branch(project, args.branch)["parameters"]["rule"]
    record = {}
    if args.idempotency_key is not None:
        if not args.idempotency_key.strip():
            raise ValueError("Empty idempotency key")
        record["id"] = sha256(args.idempotency_key.encode()).hexdigest()

    # Compare-and-swap against the snapshot we searched. A concurrent replay
    # must see the winner even if the caller supplied the original revision.
    while True:
        if "id" in record:
            for run in project["runs"]:
                if run["id"] == record["id"]:
                    if run["branch_id"] != args.branch:
                        raise ValueError(
                            "Idempotency key already used on another branch"
                        )
                    return {"run": run, "revision": project["revision"]}
        rev = project["revision"]
        if args.expected_revision is not None and args.expected_revision != rev:
            raise RevisionConflictError(
                f"Expected revision {args.expected_revision}, found {rev}"
            )
        record["result"] = simulate_m2n2(rule)
        try:
            saved = store.record_run(project["id"], args.branch, record, rev)
            return {"run": saved["runs"][-1], "revision": saved["revision"]}
        except RevisionConflictError:
            project = store.load_project(project["id"])


def _compare(store, project, a, b):
    diff = store.diff_branches(project["id"], a, b)
    latest = {run["branch_id"]: run for run in project["runs"]}
    rows = []
    if a in latest and b in latest:
        left, right = (latest[key]["result"]["per_question"] for key in (a, b))
        rows = [
            {"question": x["question"], "before": x, "after": y, "changed": x != y}
            for x, y in zip(left, right, strict=True)
        ]
    return {
        "branch_a": a,
        "branch_b": b,
        "diff": diff,
        "per_question": rows,
        "runs": [latest.get(a), latest.get(b)],
    }


def _export(project, directory):
    # Never copy arbitrary parameters, runtime metadata, input files or credentials.
    sources = project["map"]["sources"]
    branches = {
        key: {
            "name": b["name"],
            "parent_branch_id": b["parent_branch_id"],
            "rule": b["parameters"].get("rule"),
        }
        for key, b in project["branches"].items()
    }
    runs = [
        {k: run[k] for k in ("id", "branch_id", "stale", "result")}
        for run in project["runs"]
    ]
    bundle = {
        "id": project["id"],
        "revision": project["revision"],
        "executable": project["map"]["executable"],
        "citations": sources,
        "branches": branches,
        "runs": runs,
    }
    lines = [
        f"# {project['map']['title']} ({project['id']})",
        "",
        "Read-only snapshot. Pair coverage does not predict merged model accuracy.",
        "",
        "## Citations",
    ]
    for s in sources:
        lines.append(
            f"- [{s['title']}]({s['url']}) §{s['section']} {s['equation']} {s['code_ref']} — {s['notes']}"
        )
    lines += ["", "## Branches"]
    for key, b in branches.items():
        lines.append(
            f"- {key} ({b['name']}) · parent {b['parent_branch_id']} · {b['rule']}"
        )
    lines += ["", "## Runs"]
    for run in runs:
        result = run["result"]
        lines.append(
            f"- {run['id']} · {run['branch_id']} · stale={run['stale']} · "
            f"{result['selected_candidate'] or result['probabilities']}"
        )
    directory.mkdir(parents=True, exist_ok=True)
    md, js = directory / "README.md", directory / "research-map.json"
    if any(p.exists() or p.is_symlink() for p in (md, js)):
        raise ValueError("Bundle files already exist")
    for path, content in (
        (md, "\n".join(lines)),
        (js, json.dumps(bundle, ensure_ascii=False, indent=2)),
    ):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content + "\n")
    return {"markdown": str(md), "json": str(js)}


def _execute(args):
    store = ResearchMapStore(args.workspace)
    action = args.action
    if action == "list-examples":
        return {
            "examples": [
                {
                    "id": key,
                    "title": ex.title,
                    "executable": ex.executable,
                    "has_code": ex.has_code,
                }
                for key, factory in EXAMPLES.items()
                for ex in [factory()]
            ]
        }
    if action == "list-projects":
        root = store.root / "research_map"
        projects = []
        if root.is_dir() and not root.is_symlink():
            for path in sorted(root.glob("*.json")):
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    item = json.loads(path.read_text(encoding="utf-8"))
                    rmap = item.get("map") if isinstance(item, dict) else None
                    if not isinstance(rmap, dict) or item.get("id") != path.stem:
                        continue
                    findings = (
                        rmap.get("findings")
                        if isinstance(rmap.get("findings"), dict)
                        else {}
                    )
                    projects.append(
                        {
                            "id": item["id"],
                            "title": rmap.get("title") or item["id"],
                            "executable": bool(rmap.get("executable")),
                            "draft_status": rmap.get("draft_status"),
                            "source_type": findings.get("source_type"),
                            "revision": item.get("revision", 0),
                        }
                    )
                except (OSError, ValueError, TypeError):
                    continue
        return {"projects": projects}
    if action == "init":
        example = EXAMPLES[args.example_id]()
        example.id = args.project_id if args.project_id is not None else args.example_id
        return store.create_project(example)
    if action == "session-register":
        return register_session(
            args.workspace, args.agent_name, args.client_kind, args.project_id
        )
    if action == "session-heartbeat":
        return heartbeat_session(
            args.workspace, args.session_id, args.status, args.current_action
        )
    if action == "session-list":
        return {"sessions": list_sessions(args.workspace, args.stale_after)}
    if action == "oracle-verify":
        report = {}
        if args.suite in ("all", "m2n2_3x3"):
            report["m2n2_3x3"] = verify_m2n2_exhaustive_3x3()
        if args.suite in ("all", "non_m2n2"):
            report["non_m2n2"] = verify_non_m2n2()
        return report
    if action == "formal-status":
        return {"formal_runtimes": detect_formal_runtimes()}
    if action == "autonomy-get":
        return load_autonomy_policy(args.workspace)
    if action == "autonomy-set":
        return set_autonomy_policy(
            args.workspace,
            args.mode,
            args.actor,
            max_timeout_s=args.max_timeout_s,
            max_output_bytes=args.max_output_bytes,
            allowed_project_ids=args.allow_project,
            via_mcp=False,
        )
    if action == "batch-list":
        return list_batches(args.workspace)
    if action == "skill-search":
        from ..research_map.skill_retrieval import SKILL_INDEX_RELPATH, SkillIndex
        from ..security.paths import reject_link_ancestors

        reject_link_ancestors(args.workspace)
        db_path = args.workspace / SKILL_INDEX_RELPATH
        if db_path.is_symlink():
            raise ValueError("Refusing symlink skill index path")
        if not db_path.is_file():
            return {
                "status": "index_missing",
                "index_exists": False,
                "query": args.query,
                "project_id": args.project_id,
                "results": [],
                "total_matches": 0,
                "total_intro_tokens": 0,
                "truncated": False,
            }
        if not args.project_id:
            raise ValueError("--project-id is required when searching an existing skill index")
        with SkillIndex(workspace=args.workspace, expected_project_id=args.project_id) as idx:
            payload = idx.search_skills(
                args.query,
                project_id=args.project_id,
                limit=args.limit,
            ).to_dict()
        return {"status": "ok", "index_exists": True, **payload}
    pid = args.project_id

    def _load_json_arg(raw_value):
        if not raw_value.lstrip().startswith("{"):
            path = Path(raw_value)
            if (
                path.is_symlink()
                or not path.is_file()
                or ".secrets" in path.resolve().as_posix().lower().split("/")
            ):
                raise ValueError("Expected regular payload file")
            raw_value = path.read_text(encoding="utf-8")
        parsed = json.loads(raw_value)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object")  # noqa: TRY004 - CLI input validation
        return parsed

    if action in ("research-tool", "research-review"):
        from .research_tools import research_tool

        store.load_project(pid)
        if not args.payload.lstrip().startswith("{"):
            raise ValueError("Expected inline JSON")
        payload = _load_json_arg(args.payload)
        return research_tool(args.workspace, pid, payload, review=action == "research-review")
    if action == "compile-plan":
        return submit_compile_plan(args.workspace, pid, _load_json_arg(args.payload))
    if action == "compile-analysis":
        return submit_compile_analysis(args.workspace, pid, args.artifact_id, _load_json_arg(args.payload))
    if action == "compile-codegen":
        return submit_compile_codegen(args.workspace, pid, args.artifact_id, _load_json_arg(args.payload))
    if action == "compile-get":
        if args.artifact_id:
            return load_compile_artifact(args.workspace, pid, args.artifact_id)
        return {"artifacts": list_compile_artifacts(args.workspace, pid)}
    if action == "approve-bundle":
        return record_human_approval(args.workspace, pid, args.artifact_id, args.bundle_sha256, args.actor, via_mcp=False)
    if action == "verify-run":
        return SandboxedResearchRunner(args.workspace).execute_verified_artifact(
            pid, args.artifact_id, timeout_s=args.timeout_s
        )
    if action == "smoke-check":
        return run_pre_gpu_smoke_checks(_load_json_arg(args.payload))
    if action == "hypothesis-add":
        return record_hypothesis(args.workspace, pid, _load_json_arg(args.payload))
    if action == "negative-result-add":
        return append_negative_result(args.workspace, pid, _load_json_arg(args.payload))
    if action == "negative-result-list":
        return {"negative_results": list_negative_results(args.workspace, pid)}
    if action == "eval-compare":
        payload = _load_json_arg(args.payload)
        return evaluate_benchmark_aggregation(
            payload.get("rows_by_benchmark") or {},
            payload.get("benchmark_sample_counts") or {},
            metric_contract=payload.get("metric_contract") or {},
            baseline_method=payload.get("baseline_method"),
            candidate_method=payload.get("candidate_method"),
        )
    if action == "studio-handoff":
        project = store.load_project(pid)
        return build_studio_handoff_spec(
            project,
            args.branch,
            target=args.target,
            smoke_check_report=_load_json_arg(args.smoke_report),
            merge_method=args.merge_method,
        )
    if action == "formal-verify":
        payload = _load_json_arg(args.payload)
        if args.engine == "sympy":
            receipt, _ = verify_sympy_obligation(
                args.workspace,
                pid,
                proof_id=str(payload.get("proof_id") or "proof-sympy"),
                claim_id=str(payload.get("claim_id") or "claim-1"),
                invariant_id=str(payload.get("invariant_id") or "inv-1"),
                lhs_expr=str(payload.get("lhs_expr") or ""),
                rhs_expr=str(payload.get("rhs_expr") or ""),
                evidence_ids=list(payload.get("evidence_ids") or []),
                opt_in=bool(args.opt_in),
            )
            return receipt
        if args.engine == "z3":
            receipt, _ = verify_z3_obligation(
                args.workspace,
                pid,
                proof_id=str(payload.get("proof_id") or "proof-z3"),
                claim_id=str(payload.get("claim_id") or "claim-1"),
                invariant_id=str(payload.get("invariant_id") or "inv-1"),
                assumptions_smt2=str(payload.get("assumptions_smt2") or ""),
                claim_smt2=str(payload.get("claim_smt2") or ""),
                evidence_ids=list(payload.get("evidence_ids") or []),
                opt_in=bool(args.opt_in),
            )
            return receipt
        receipt, _ = verify_lean4_obligation(
            args.workspace,
            pid,
            proof_id=str(payload.get("proof_id") or "proof-lean4"),
            claim_id=str(payload.get("claim_id") or "claim-1"),
            invariant_id=str(payload.get("invariant_id") or "inv-1"),
            theorem_name=str(payload.get("theorem_name") or ""),
            lean_source=str(payload.get("lean_source") or ""),
            lean_toolchain=str(payload.get("lean_toolchain") or ""),
            lake_manifest_json=str(payload.get("lake_manifest_json") or ""),
            expected_toolchain_sha256=str(payload.get("expected_toolchain_sha256") or ""),
            expected_dependency_lock_sha256=str(payload.get("expected_dependency_lock_sha256") or ""),
            expected_kernel_expr_sha256=str(payload.get("expected_kernel_expr_sha256") or ""),
            expected_statement=str(payload.get("expected_statement") or "") or None,
            expected_lean_version=str(payload.get("expected_lean_version") or "") or None,
            evidence_ids=list(payload.get("evidence_ids") or []),
            opt_in=bool(args.opt_in),
        )
        return receipt
    if action == "proof-list":
        return {"proofs": list_proof_receipts(args.workspace, pid)}
    if action == "skill-export":
        return export_paper2skill(
            args.workspace, pid, args.out_dir, overwrite=bool(getattr(args, "overwrite", False))
        )
    if action == "simulate":
        project = store.load_project(pid)
        if not project["map"]["executable"]:
            raise ValueError("Paper has no executable simulation")
        params = json.loads(args.params)
        if not isinstance(params, dict):
            raise ValueError("Expected a JSON object")
        return run_declarative_simulation(SimulationSpec(args.algorithm_id), params)
    if action == "upgrade-v2":
        return store.upgrade_project_to_v2(pid, args.profile)
    if action == "fidelity-get":
        return store.get_fidelity(pid, args.claim_id)
    if action in ("fidelity-put", "decision-upsert", "revision-propose"):
        raw = args.payload
        if not raw.lstrip().startswith("{"):
            path = Path(raw)
            if (
                path.is_symlink()
                or not path.is_file()
                or ".secrets" in path.resolve().as_posix().lower().split("/")
            ):
                raise ValueError("Expected regular payload file")
            raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        if action == "revision-propose":
            return propose_revision(
                args.workspace, pid, args.expected_revision, payload
            )
        if action == "decision-upsert":
            try:
                return upsert_decision(args.workspace, pid, payload)
            except TypeError as exc:
                raise ValueError("Invalid decision object") from exc
        return store.put_fidelity(pid, args.claim_id, payload)
    if action == "discrepancy-resolve":
        return store.resolve_discrepancy(
            pid, args.claim_id, args.discrepancy_id, args.resolution, args.rationale
        )
    if action == "invalidate":
        return store.invalidate_claims(pid, args.level, args.hash)
    if action == "batch-list":
        return list_batches(args.workspace)
    if action == "batch-get":
        return get_batch(args.workspace, pid)
    if action == "batch-ingest":
        sources = list(args.source or [])
        df_pid = args.dataforge_project_id
        if args.payload:
            raw = args.payload
            if not raw.lstrip().startswith("{"):
                path = Path(raw)
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or ".secrets" in path.resolve().as_posix().lower().split("/")
                ):
                    raise ValueError("Expected regular payload file")
                raw = path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Expected JSON object payload")
            extra = parsed.get("sources")
            if extra is not None:
                if not isinstance(extra, list):
                    raise ValueError("Expected sources list")
                sources.extend(extra)
            df_pid = df_pid or parsed.get("dataforge_project_id")
        return ingest_batch_sources(
            args.workspace,
            pid,
            sources,
            dataforge_project_id=df_pid,
            expected_revision=args.expected_revision,
        )
    if action == "batch-retry":
        return retry_batch_item(
            args.workspace,
            pid,
            args.item_id,
            source=args.source,
            expected_revision=args.expected_revision,
        )
    if action == "batch-attach":
        raw = args.payload
        if not raw.lstrip().startswith("{"):
            path = Path(raw)
            if (
                path.is_symlink()
                or not path.is_file()
                or ".secrets" in path.resolve().as_posix().lower().split("/")
            ):
                raise ValueError("Expected regular payload file")
            raw = path.read_text(encoding="utf-8")
        return attach_batch_resource(
            args.workspace,
            pid,
            args.item_id,
            json.loads(raw),
            expected_revision=args.expected_revision,
        )
    if action == "compat-get":
        return get_compatibility_plan(args.workspace, pid)
    if action in ("compat-analyze", "compat-constraints"):
        raw = args.payload
        if not raw.lstrip().startswith("{"):
            path = Path(raw)
            if (
                path.is_symlink()
                or not path.is_file()
                or ".secrets" in path.resolve().as_posix().lower().split("/")
            ):
                raise ValueError("Expected regular payload file")
            raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object payload")
        if action == "compat-constraints":
            constraints_obj = parsed.get("constraints", parsed)
            return update_compatibility_constraints(
                args.workspace,
                pid,
                constraints_obj,
                expected_revision=args.expected_revision,
            )
        methods = parsed.get("methods")
        if not isinstance(methods, list):
            raise ValueError("compat-analyze requires 'methods' list")
        return save_compatibility_plan(
            args.workspace,
            pid,
            methods,
            parsed.get("constraints"),
            expected_revision=args.expected_revision,
        )
    if action == "ingest":
        source_arg = args.source
        if getattr(args, "text", None):
            source_arg = {
                "url": args.source,
                "title": args.title,
                "text": args.text,
            }
        draft = ingest_paper_source(
            source_arg, project_id=pid or "draft", repo_dir=args.repo, title=args.title
        )
        return store.create_project(draft)
    if action == "pack":
        return pack_experiment_bundle(
            store, pid, args.out, branch_ids=args.branch, include_runs=not args.no_runs
        )
    if action == "unpack":
        return unpack_experiment_bundle(args.source, args.workspace, project_id=pid)
    if action == "inspect":
        try:
            return store.check_staleness(pid)
        except FileNotFoundError:
            if args.allow_missing:
                return {"missing": True}
            raise
    project = store.load_project(pid)
    if action == "branch":
        patch = json.loads(args.params)
        if not isinstance(patch, dict):
            raise ValueError("Expected a JSON object")
        if (
            "rule" in patch
            and patch["rule"] not in m2n2_example().nodes[0].parameters["rules"]
        ):
            raise ValueError("Unknown selection rule")
        return store.create_branch(
            pid, args.parent, args.branch_id, args.name, patch, args.expected_revision
        )
    if action == "preview":
        branch = _branch(project, args.branch)
        base = args.compare_to or branch["parent_branch_id"] or args.branch
        return {
            "branch": branch,
            "compare_to": base,
            "citations": project["map"]["sources"],
            "diff": store.diff_branches(pid, base, args.branch),
        }
    if action == "run":
        return _run(store, project, args)
    if action == "compare":
        return _compare(store, project, args.branch_a, args.branch_b)
    return _export(project, args.out_dir)


def research_map_command(args):
    try:
        data = _execute(args)
    except (ValueError, OSError, KeyError, TimeoutError) as exc:
        print(json.dumps({"error": str(exc)}) if args.json else str(exc))
        return 2
    print(json.dumps(data, ensure_ascii=False, indent=None if args.json else 2))
    return 0
