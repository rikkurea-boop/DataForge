"""Unified Desktop RPC & MCP handlers for Labs (12 modules), Pro Labs (Multi-Worker & Sandbox), and Benchmarks."""

from __future__ import annotations

import importlib
import inspect
import json
import math
import platform
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dataforge_workbench.desktop.errors import ProtocolFault

LAB_MODULES_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "auto_repair",
        "module": "dataforge_workbench.labs.auto_repair",
        "category": "ops",
        "title": "Auto Repair",
        "name_vi": "Chẩn đoán lỗi",
        "description": "Suggest changes for failed training runs.",
        "description_vi": "Đề xuất cách xử lý lỗi huấn luyện.",
        "param_hint": "error, run_id",
    },
    {
        "id": "budget_optimizer",
        "module": "dataforge_workbench.labs.budget_optimizer",
        "category": "ops",
        "title": "Budget Optimizer",
        "name_vi": "Ước tính chi phí",
        "description": "Estimate time and cost using a fixed rate.",
        "description_vi": "Ước tính thời gian và chi phí theo đơn giá cố định.",
        "param_hint": "target_tokens, max_budget_usd",
    },
    {
        "id": "experiment_editor",
        "module": "dataforge_workbench.labs.experiment_editor",
        "category": "workflow",
        "title": "Experiment Editor",
        "name_vi": "Thử cấu hình",
        "description": "Preview a configuration patch in memory.",
        "description_vi": "Xem trước cấu hình sau khi chỉnh sửa.",
        "param_hint": "initial, patch",
    },
    {
        "id": "forge_hub",
        "module": "dataforge_workbench.labs.forge_hub",
        "category": "surgery",
        "title": "Forge Hub",
        "name_vi": "Gói chia sẻ",
        "description": "Preview a redacted share package.",
        "description_vi": "Xem trước gói chia sẻ sau khi lọc thông tin nhạy cảm.",
        "param_hint": "bundle, include_fields, license_id, source_provenance",
    },
    {
        "id": "intelligence_lab",
        "module": "dataforge_workbench.labs.intelligence_lab",
        "category": "ops",
        "title": "Intelligence Lab",
        "name_vi": "Phân tích theo giai đoạn",
        "description": "Validate the order of supplied stages in memory.",
        "description_vi": "Kiểm tra thứ tự các bước phân tích trong phiên tạm.",
        "param_hint": "session_id, objective, stages",
    },
    {
        "id": "mergekit_preview",
        "module": "dataforge_workbench.labs.mergekit_preview",
        "category": "surgery",
        "title": "MergeKit Preview",
        "name_vi": "Kế hoạch MergeKit",
        "description": "Check model licenses and estimate RAM and disk.",
        "description_vi": "Kiểm tra giấy phép và ước tính RAM, dung lượng đĩa.",
        "param_hint": "config.models",
    },
    {
        "id": "model_git",
        "module": "dataforge_workbench.labs.model_git",
        "category": "surgery",
        "title": "Model Git",
        "name_vi": "Nhánh mô hình",
        "description": "List branches in this project.",
        "description_vi": "Liệt kê nhánh mô hình của dự án hiện tại.",
        "param_hint": "",
    },
    {
        "id": "multi_adapter",
        "module": "dataforge_workbench.labs.multi_adapter",
        "category": "surgery",
        "title": "Multi-Adapter",
        "name_vi": "Kiểm tra adapter",
        "description": "Check adapter compatibility.",
        "description_vi": "Kiểm tra các adapter có tương thích với nhau hay không.",
        "param_hint": "adapters",
    },
    {
        "id": "node_graph",
        "module": "dataforge_workbench.labs.node_graph",
        "category": "workflow",
        "title": "Node Graph",
        "name_vi": "Đồ thị tác vụ",
        "description": "Order nodes and detect cycles.",
        "description_vi": "Sắp xếp các nút và phát hiện vòng lặp.",
        "param_hint": "nodes, edges",
    },
    {
        "id": "notebook_sync",
        "module": "dataforge_workbench.labs.notebook_sync",
        "category": "workflow",
        "title": "Notebook Sync",
        "name_vi": "Làm sạch notebook",
        "description": "Redact secrets from notebook content.",
        "description_vi": "Lọc thông tin nhạy cảm trong notebook.",
        "param_hint": "notebook",
    },
    {
        "id": "self_improvement",
        "module": "dataforge_workbench.labs.self_improvement",
        "category": "ops",
        "title": "Self Improvement",
        "name_vi": "Kiểm tra thay đổi",
        "description": "Identify protected paths in a proposed change.",
        "description_vi": "Xác định đường dẫn được bảo vệ trong đề xuất thay đổi.",
        "param_hint": "paths",
    },
    {
        "id": "studio_bridge",
        "module": "dataforge_workbench.labs.studio_bridge",
        "category": "workflow",
        "title": "Studio Bridge",
        "name_vi": "Chính sách chỉnh sửa",
        "description": "Check adapter targets against model policy.",
        "description_vi": "Kiểm tra quyền chỉnh sửa các tensor của mô hình.",
        "param_hint": "adapters, model_family, target_tensors",
    },
)

VALID_LAB_IDS: frozenset[str] = frozenset(item["id"] for item in LAB_MODULES_CATALOG)


def _parse_json_obj(raw: object) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            raise ProtocolFault("DF618") from None
        if not isinstance(parsed, dict):
            raise ProtocolFault("DF618")
        return parsed
    raise ProtocolFault("DF618")


def _module_exports(module_path: str) -> tuple[bool, list[str]]:
    if (
        module_path != "dataforge_workbench.agent_sandbox.policy"
        and module_path not in {entry["module"] for entry in LAB_MODULES_CATALOG}
    ):
        raise ProtocolFault("DF618")
    try:
        mod = importlib.import_module(module_path)
    except Exception:  # noqa: BLE001
        return False, []
    names = sorted(
        name
        for name, obj in inspect.getmembers(mod)
        if not name.startswith("_")
        and getattr(obj, "__module__", None) == module_path
        and (inspect.isfunction(obj) or inspect.isclass(obj))
    )
    return True, names[:24]


LAB_ACTIONS = {
    "auto_repair": "diagnose",
    "budget_optimizer": "estimate",
    "experiment_editor": "preview_patch",
    "forge_hub": "preview_package",
    "intelligence_lab": "record_stage",
    "mergekit_preview": "preview",
    "model_git": "list_branches",
    "multi_adapter": "validate",
    "node_graph": "order",
    "notebook_sync": "scrub",
    "self_improvement": "validate_paths",
    "studio_bridge": "check_policy",
}


def _lab_operation(module_id, params, workspace):
    from dataforge_workbench.labs import (
        experiment_editor,
        forge_hub,
        intelligence_lab,
        mergekit_preview,
        model_git,
        multi_adapter,
        node_graph,
        notebook_sync,
        self_improvement,
        studio_bridge,
    )

    if module_id == "experiment_editor":
        editor = experiment_editor.ExperimentEditor(params.get("initial", {}))
        editor.push_tweak(params["patch"])
        return editor.branch_snapshot()
    if module_id == "forge_hub":
        return asdict(
            forge_hub.create_share_package(
                params["bundle"],
                include_fields=params["include_fields"],
                license_id=params["license_id"],
                source_provenance=params["source_provenance"],
            )
        )
    if module_id == "intelligence_lab":
        session = intelligence_lab.IntelligenceLabSession(
            params["session_id"], params["objective"]
        )
        for stage in params["stages"]:
            session.record_stage(
                stage["stage"], stage["summary"], stage.get("evidence")
            )
        return session.export_trace()
    if module_id == "mergekit_preview":
        return mergekit_preview.preview_mergekit_plan(params["config"])
    if module_id == "model_git":
        from dataforge_workbench.studio.fork_history_ops import (
            resolve_model_git_db_path,
        )

        project = model_git.resolve_project_id_from_workspace(workspace)
        with model_git.ModelGitStore(resolve_model_git_db_path(workspace)) as store:
            return {"branches": store.list_branches(project)}
    if module_id in ("multi_adapter", "studio_bridge"):
        specs = [multi_adapter.AdapterSpec(**row) for row in params["adapters"]]
        multi_adapter.validate_adapters(specs)
        if module_id == "multi_adapter":
            return {"validated": [spec.adapter_id for spec in specs]}
        if not params["target_tensors"]:
            raise ProtocolFault("DF618")
        return studio_bridge.verify_adapter_composition_policy(
            specs,
            model_family=params["model_family"],
            target_tensors=params["target_tensors"],
        )
    if module_id == "node_graph":
        graph = node_graph.NodeGraph()
        for node in params["nodes"]:
            graph.add_node(node["node_id"], node["op"], node.get("config"))
        for src, dst in params.get("edges", []):
            graph.add_edge(src, dst)
        return {"order": graph.topological_order()}
    if module_id == "notebook_sync":
        return {"notebook": notebook_sync.scrub_secrets(params["notebook"])}
    if module_id == "self_improvement":
        paths, protected = self_improvement.validate_touched_paths(params["paths"])
        return {"paths": paths, "protected": protected}
    raise ProtocolFault("DF618")


def handle_labs_list(payload: dict[str, object]) -> dict[str, Any]:
    category = str(payload.get("category") or "").strip().lower()
    items: list[dict[str, Any]] = []
    for meta in LAB_MODULES_CATALOG:
        if category and meta["category"] != category:
            continue
        available, exports = _module_exports(meta["module"])
        items.append(
            {
                **meta,
                "name": meta["title"],
                "actions": [LAB_ACTIONS[meta["id"]], "inspect"],
                "available": available,
                "exports": exports,
                "mcp_tool": "dataforge_labs",
                "mcp_action": meta["id"],
            }
        )
    return {"modules": items, "count": len(items)}


def handle_labs_invoke(
    payload: dict[str, object], workspace: Path | None = None
) -> dict[str, Any]:
    module_id = str(payload.get("module") or "").strip()
    if module_id not in VALID_LAB_IDS:
        raise ProtocolFault("DF618")
    action = str(payload.get("action") or LAB_ACTIONS[module_id]).strip()
    params = _parse_json_obj(payload.get("params"))
    meta = next(item for item in LAB_MODULES_CATALOG if item["id"] == module_id)
    available, exports = _module_exports(meta["module"])

    if action in ("inspect", "status"):
        return {
            "ok": available,
            "module": module_id,
            "available": available,
            "exports": exports,
            "actions": [LAB_ACTIONS[module_id]],
            "action": action,
        }
    if not available or action != LAB_ACTIONS[module_id]:
        raise ProtocolFault("DF618")
    if module_id == "auto_repair":
        error_text = str(params.get("error") or params.get("message") or "").lower()
        run_id = str(params.get("run_id") or "")
        suggestions: list[dict[str, str]] = []
        if "oom" in error_text or "out of memory" in error_text or "cuda" in error_text:
            suggestions.append(
                {
                    "patch": "Reduce micro_batch_size to 1, enable gradient_checkpointing, and use QLoRA 4-bit.",
                    "field": "batch_size",
                    "recommended_value": "1",
                }
            )
        if "gguf" in error_text or "unsloth" in error_text or "runtime" in error_text:
            suggestions.append(
                {
                    "patch": "Switch export backend to convert_format_run (CPU/Metal safe) with Q4_K_M quantization.",
                    "field": "export_backend",
                    "recommended_value": "convert_format_run",
                }
            )
        if not suggestions:
            suggestions.append(
                {
                    "patch": "Run diagnostics.verify and retry with safe defaults (lora_r=8, batch_size=1).",
                    "field": "retry_profile",
                    "recommended_value": "safe_default",
                }
            )
        return {
            "ok": True,
            "module": module_id,
            "action": action,
            "available": available,
            "exports": exports,
            "result": {
                "run_id": run_id,
                "status": "diagnosed",
                "suggestions": suggestions,
            },
        }

    if module_id == "budget_optimizer":
        target_tokens = int(params.get("target_tokens") or 2_000_000)
        max_budget = float(params.get("max_budget_usd") or 10.0)
        est_local_min = max(5, round(target_tokens / 120_000))
        est_cloud_usd = round((target_tokens / 1_000_000) * 0.45, 2)
        return {
            "ok": True,
            "module": module_id,
            "action": action,
            "available": available,
            "exports": exports,
            "result": {
                "target_tokens": target_tokens,
                "max_budget_usd": max_budget,
                "recommended_target": "local"
                if est_cloud_usd > max_budget or target_tokens <= 5_000_000
                else "kaggle_t4x2",
                "estimated_local_minutes": est_local_min,
                "estimated_cloud_usd": est_cloud_usd,
            },
        }

    result = _lab_operation(module_id, params, workspace)
    return {"ok": True, "module": module_id, "action": action, "result": result}


def handle_pro_multiworker_status(workspace: Path) -> dict[str, Any]:
    from dataforge_workbench.multiworker.service import MultiworkerService

    state_path = workspace / "state" / "dataforge.sqlite"
    artifact_path = workspace / "artifacts"
    jobs: list[dict[str, Any]] = []
    try:
        with MultiworkerService(
            workspace, state_db=state_path, artifact_root=artifact_path
        ) as service:
            jobs = service.desktop_recent_jobs(limit=20)
    except Exception as exc:
        raise ProtocolFault("DF910") from exc
    return {
        "ok": True,
        "local_node": {
            "worker_id": f"local-{platform.node() or 'workstation'}",
            "platform": f"{platform.system()} {platform.machine()}",
            "status": "online",
        },
        "recent_jobs": jobs,
        "job_count": len(jobs),
    }


def handle_pro_sandbox_policy_get(workspace: Path | None) -> dict[str, Any]:
    policy_available, exports = _module_exports(
        "dataforge_workbench.agent_sandbox.policy"
    )
    return {
        "ok": True,
        "available": policy_available,
        "exports": exports,
        "policy": {
            "network_policy": "deny_outbound",
            "workspace_scoped_writes": True,
            "workspace": str(workspace) if workspace else None,
            "audit_enabled": True,
            "commands": ["python3 --version"]
            if not getattr(sys, "frozen", False)
            else [],
        },
    }


def _audit_path(workspace):
    from dataforge_workbench.security.paths import contained_destination

    path = contained_destination(workspace, "state/sandbox_audit.jsonl")
    if path.is_symlink() or (
        path.exists() and (not path.is_file() or path.stat().st_nlink != 1)
    ):
        raise ProtocolFault("DF618")
    return path


def handle_pro_sandbox_audit_list(
    workspace: Path | None, payload: dict[str, object]
) -> dict[str, Any]:
    limit = 25
    raw_limit = str(payload.get("limit") or "").strip()
    if raw_limit.isdecimal():
        limit = max(1, min(100, int(raw_limit)))
    entries: list[dict[str, Any]] = []
    if workspace is not None:
        audit_file = _audit_path(workspace)
        if audit_file.is_file():
            try:
                with audit_file.open(encoding="utf-8") as stream:
                    lines = deque(stream, maxlen=limit)
                for line in reversed(lines):
                    if line.strip():
                        try:
                            entries.append(json.loads(line))
                        except json.JSONDecodeError:
                            entries.append({"decision": "invalid_receipt"})
            except OSError as exc:
                raise ProtocolFault("DF910") from exc
    return {"ok": True, "entries": entries, "count": len(entries)}


def handle_pro_sandbox_exec(
    workspace: Path, payload: dict[str, object]
) -> dict[str, Any]:
    command = str(payload.get("command") or "").strip()
    if not command:
        raise ProtocolFault("DF618")
    from dataforge_workbench.agent_sandbox import (
        AgentTokenScope,
        SandboxedToolRunner,
        ToolCapabilityRule,
    )
    from dataforge_workbench.agent_sandbox.audit import receipt

    token = AgentTokenScope(
        "tool_enabled", "desktop-version", allowed_tools=("version",)
    )
    allowed = (
        command == "python3 --version"
        and not getattr(sys, "frozen", False)
        and payload.get("network_policy", "deny_outbound") == "deny_outbound"
    )
    dry = str(payload.get("dry_run", "true")).lower() != "false"
    path = _audit_path(workspace)
    with path.open("a", encoding="utf-8") as log:
        if dry or not allowed:
            audit = receipt(
                "version",
                token,
                "preview" if allowed else "denied",
                "dry_run" if allowed else "not_allowed",
                time.monotonic(),
            )
            result = {"exit_code": None, "audit": audit}
        else:
            args = ("-I", "--version")
            rule = ToolCapabilityRule("version", ((sys.executable, *args),))
            result = SandboxedToolRunner(workspace, (rule,)).run("version", token, args)
        log.write(json.dumps(result["audit"]) + "\n")
    decision = result["audit"]["decision"]
    return {
        **result,
        "decision": decision,
        "dry_run": dry,
        "ok": decision == "preview"
        or (decision == "allowed" and result["exit_code"] == 0),
    }


def handle_benchmark_settings_finder(payload: dict[str, object]) -> dict[str, Any]:
    vram_gb = float(str(payload.get("available_vram_gb") or "16"))
    params_b = float(str(payload.get("model_params_b") or "7"))
    objective = str(payload.get("objective") or "sft").strip().lower()
    if not (0 < params_b < 1e6 and 0 < vram_gb < 1e6):
        raise ProtocolFault("DF618")
    est_peak_gb = round(
        params_b * 0.68 + (1.6 if objective in {"dpo", "orpo"} else 1.2), 2
    )
    fits = vram_gb >= est_peak_gb
    quant = (
        "Q8_0 / FP16 LoRA"
        if vram_gb >= params_b * 1.45
        else ("Q4_K_M / QLoRA 4-bit" if fits else "Q3_K_S / QLoRA 4-bit (tight)")
    )
    batch = 4 if vram_gb >= 24 else (2 if vram_gb >= 12 else 1)
    return {
        "ok": True,
        "available_vram_gb": vram_gb,
        "model_params_b": params_b,
        "objective": objective,
        "fits": fits,
        "status": "estimate",
        "estimated_peak_gb": est_peak_gb,
        "recommended_quant": quant,
        "micro_batch_size": batch,
        "grad_accum_steps": 8 if batch == 1 else 4,
        "lora_rank": 16 if vram_gb >= 16 else 8,
        "gradient_checkpointing": vram_gb <= 16,
    }


def handle_benchmark_quant_plan(payload: dict[str, object]) -> dict[str, Any]:
    base_model = str(payload.get("base_model") or "").strip()
    vram_gb = float(str(payload.get("available_vram_gb") or "16"))
    target_format = str(payload.get("target_format") or "gguf").strip().lower()
    params = float(payload["model_params_b"])
    if not (0 < params < 1e6 and 0 < vram_gb < 1e6) or target_format not in (
        "mlx",
        "gguf",
        "awq",
    ):
        raise ProtocolFault("DF618")
    scheme = (
        "Q4_K_M"
        if target_format == "gguf"
        else ("4bit-g64" if target_format == "mlx" else "int4-gemm")
    )
    if vram_gb >= 24 and target_format == "gguf":
        scheme = "Q6_K"
    return {
        "ok": True,
        "base_model": base_model,
        "target_format": target_format,
        "available_vram_gb": vram_gb,
        "recommended_scheme": scheme,
        "status": "estimate",
        "weight_payload_gb": round(params * (6 if scheme == "Q6_K" else 4) / 8, 3),
    }


def _array(raw):
    values = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(values, list) or not values:
        raise ProtocolFault("DF618")
    return values


def handle_benchmark_eval(method: str, payload: dict[str, object]) -> dict[str, Any]:
    name = method.split(".")[-1]
    if name == "mlx_eval":
        from dataforge_workbench.benchmark.mlx_eval import probe_mlx_lm_environment

        return {
            "ok": True,
            "benchmark": name,
            "status": "not_measured",
            "model": payload.get("model"),
            "environment": probe_mlx_lm_environment(),
        }
    if name == "moe_cache_eval":
        from dataforge_workbench.benchmark.moe_cache_eval import (
            simulate_expert_cache_policy,
        )

        trace = _array(payload["trace_expert_ids"])
        result = simulate_expert_cache_policy(
            trace,
            expert_size_bytes=int(payload["expert_size_bytes"]),
            fast_tier_slots=int(payload["fast_tier_slots"]),
            ram_tier_slots=int(payload.get("ram_tier_slots", 0)),
        )
        return {"ok": True, "benchmark": name, "status": "simulation", "result": result}
    if name == "pareto_eval":
        candidates = _array(payload["candidates"])
        if len(candidates) > 1024:
            raise ProtocolFault("DF618")
        use_memory = any("vram_gb" in c for c in candidates)

        def metrics(c):
            score = float(c["score"] if "score" in c else c["quality"])
            latency = float(c["latency_ms"])
            memory = float(c["vram_gb"]) if use_memory else 0
            if (
                not all(map(math.isfinite, (score, latency, memory)))
                or min(latency, memory) < 0
            ):
                raise ProtocolFault("DF618")
            return (-score, latency, memory)

        points = list(map(metrics, candidates))
        frontier = []
        for candidate, point in zip(candidates, points):
            dominated = any(
                q != point
                and q[0] <= point[0]
                and q[1] <= point[1]
                and q[2] <= point[2]
                for q in points
            )
            frontier.append({**candidate, "pareto_optimal": not dominated})
        return {"ok": True, "benchmark": name, "results": frontier}
    if name == "lora_merge":
        if "steps" in payload:
            from dataforge_workbench.studio.merge_stack import (
                MergeStackStep,
                preview_merge_stack,
            )

            steps = [MergeStackStep.from_dict(row) for row in _array(payload["steps"])]
            matrices = _parse_json_obj(payload.get("matrices"))
            if not matrices:
                return {
                    "ok": True,
                    "status": "plan_only",
                    "steps": [s.to_dict() for s in steps],
                    "requires": "matrices",
                    "dry_run": True,
                }
            preview = preview_merge_stack(
                steps,
                matrices,
                task_deltas_by_tensor=_parse_json_obj(payload.get("task_deltas"))
                or None,
            )
            return {
                "ok": True,
                "status": "preview",
                "dry_run": True,
                "result": preview.to_dict(),
            }
        adapters = _array(payload["adapters"])
        weights = (
            _array(payload["weights"])
            if "weights" in payload
            else [1 / len(adapters)] * len(adapters)
        )
        if len(weights) != len(adapters) or not all(
            math.isfinite(float(w)) for w in weights
        ):
            raise ProtocolFault("DF618")
        return {
            "ok": True,
            "benchmark": name,
            "status": "plan_only",
            "dry_run": True,
            "method": payload.get("method", "linear"),
            "adapters": adapters,
            "weights": weights,
        }
    raise ProtocolFault("DF619")


def dispatch_labs_pro_benchmark(
    method, payload, *, resolve_workspace, require_workspace
):
    try:
        return _dispatch(
            method,
            payload,
            resolve_workspace=resolve_workspace,
            require_workspace=require_workspace,
        )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise ProtocolFault("DF618") from exc


def _dispatch(
    method: str,
    payload: dict[str, object],
    *,
    resolve_workspace: Any,
    require_workspace: Any,
) -> dict[str, Any]:
    if method == "labs.list":
        return handle_labs_list(payload)
    if method == "labs.invoke":
        ws = None
        if (
            payload.get("module") == "model_git"
            and payload.get("action", "list_branches") == "list_branches"
        ):
            ws = resolve_workspace(payload["workspace"])
            require_workspace(ws)
        return handle_labs_invoke(payload, ws)
    if method == "pro.multiworker.status":
        ws = resolve_workspace(payload["workspace"])
        require_workspace(ws)
        return handle_pro_multiworker_status(ws)
    if method == "pro.sandbox.policy_get":
        raw_ws = payload.get("workspace")
        ws = resolve_workspace(raw_ws) if isinstance(raw_ws, str) and raw_ws else None
        return handle_pro_sandbox_policy_get(ws)
    if method == "pro.sandbox.audit_list":
        raw_ws = payload.get("workspace")
        ws = resolve_workspace(raw_ws) if isinstance(raw_ws, str) and raw_ws else None
        return handle_pro_sandbox_audit_list(ws, payload)
    if method == "pro.sandbox.exec":
        ws = resolve_workspace(payload["workspace"])
        require_workspace(ws)
        return handle_pro_sandbox_exec(ws, payload)
    if method == "benchmark.settings_finder":
        return handle_benchmark_settings_finder(payload)
    if method == "benchmark.quant_plan":
        return handle_benchmark_quant_plan(payload)
    if method.startswith("benchmark."):
        return handle_benchmark_eval(method, payload)
    raise ProtocolFault("DF619")
