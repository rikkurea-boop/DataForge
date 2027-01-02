"""Regression checks for desktop and headless Labs payloads."""

import json
from uuid import uuid4

import pytest

from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import PROTOCOL_VERSION, parse_request


@pytest.fixture
def rpc(tmp_path):
    adapter = DesktopAdapter(start_workers=False)

    def call(method, **values):
        message = {
            "protocol": PROTOCOL_VERSION,
            "id": str(uuid4()),
            "type": "request",
            "method": method,
            "payload": dict(workspace=str(tmp_path), **values),
        }
        return adapter.dispatch(parse_request(json.dumps(message).encode()))

    call("workspace.init")
    yield call
    adapter.close()


ADAPTER = {
    "adapter_id": "a",
    "base_model": "base",
    "rank": 4,
    "target_modules": ["q_proj"],
    "scale": 1,
    "sha256": "a" * 64,
    "params_b": 1,
}
LABS = {
    "auto_repair": {"error": "CUDA OOM"},
    "budget_optimizer": {"target_tokens": 30000},
    "experiment_editor": {"patch": {"rank": 4}},
    "forge_hub": {
        "bundle": {"name": "base"},
        "include_fields": ["name"],
        "license_id": "MIT",
        "source_provenance": {"origin": "fixture"},
    },
    "intelligence_lab": {
        "session_id": "one",
        "objective": "test",
        "stages": [{"stage": "observe", "summary": "first"}],
    },
    "mergekit_preview": {
        "config": {
            "models": [
                {"model_id": m, "params_b": 1, "license": "MIT"} for m in ("x", "y")
            ]
        }
    },
    "model_git": {},
    "multi_adapter": {"adapters": [ADAPTER]},
    "node_graph": {
        "nodes": [{"node_id": "x", "op": "load"}, {"node_id": "y", "op": "save"}],
        "edges": [["x", "y"]],
    },
    "notebook_sync": {"notebook": {"cells": []}},
    "self_improvement": {"paths": ["src/model.py"]},
    "studio_bridge": {
        "adapters": [ADAPTER],
        "model_family": "llm",
        "target_tensors": ["model.layers.0.self_attn.q_proj.weight"],
    },
}


@pytest.mark.parametrize("module", LABS)
def test_catalog_actions_call_real_operations(rpc, module):
    catalog = rpc("labs.list")["modules"]
    assert {m["id"] for m in catalog} == LABS.keys()
    item = next(m for m in catalog if m["id"] == module)
    assert item["name"] and item["name_vi"]
    result = rpc(
        "labs.invoke", module=module, action=item["actions"][0], params=LABS[module]
    )
    assert result["ok"] and result["result"] and "params_echo" not in result["result"]
    json.dumps(result)
    if module == "node_graph":
        assert result["result"]["order"] == ["x", "y"]


def test_sandbox_does_not_invent_success(rpc):
    blocked = rpc("pro.sandbox.exec", command="false", dry_run=False)
    assert not blocked["ok"] and blocked["exit_code"] is None
    preview = rpc("pro.sandbox.exec", command="python3 --version", dry_run=True)
    assert preview["decision"] == "preview" and preview["exit_code"] is None
    assert [e["decision"] for e in rpc("pro.sandbox.audit_list")["entries"]] == [
        "preview",
        "denied",
    ]


def test_benchmarks_use_input(rpc):
    rows = [{"quality": 80, "latency_ms": 4}, {"quality": 90, "latency_ms": 3}]
    for value in (rows, json.dumps(rows)):
        result = rpc("benchmark.pareto_eval", candidates=value)
        assert result["results"] == [
            dict(rows[0], pareto_optimal=False),
            dict(rows[1], pareto_optimal=True),
        ]
    with pytest.raises(ProtocolFault):
        rpc("benchmark.pareto_eval", candidates=[])
    assert rpc("benchmark.mlx_eval")["status"] == "not_measured"
    assert (
        rpc(
            "benchmark.moe_cache_eval",
            trace_expert_ids=[1, 1, 2],
            fast_tier_slots=1,
            expert_size_bytes=100,
        )["status"]
        == "simulation"
    )
    assert (
        rpc("benchmark.lora_merge", steps=[{"step_id": "demo", "method": "ties"}])[
            "status"
        ]
        == "plan_only"
    )


def test_merge_preview_computes_on_supplied_data(rpc):
    result = rpc(
        "benchmark.lora_merge",
        steps=[{"step_id": "one", "method": "ties"}],
        matrices={"model.layers.0.self_attn.q_proj.weight": [[1, 2], [3, 4]]},
    )
    assert result["status"] == "preview"
    assert result["result"]["before_digest"]
    assert result["result"]["steps"]
