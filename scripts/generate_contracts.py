#!/usr/bin/env python3
"""100% stdlib canonical contract extractor and drift verifier (ARCH-01/02)."""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
PROTOCOL_PY = REPO_ROOT / "src" / "dataforge_workbench" / "desktop" / "protocol.py"
ERRORS_PY = REPO_ROOT / "src" / "dataforge_workbench" / "desktop" / "errors.py"
MAIN_PY = REPO_ROOT / "src" / "dataforge_workbench" / "desktop" / "__main__.py"
CATALOG_PY = REPO_ROOT / "src" / "dataforge_workbench" / "diagnostics" / "catalog.py"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"
LIVE_IPC_RS = REPO_ROOT / "apps" / "desktop" / "src-tauri" / "src" / "live_ipc.rs"
CLI_FAST_RS = REPO_ROOT / "apps" / "desktop" / "src-tauri" / "src" / "cli_fast.rs"
MCP_RS = REPO_ROOT / "apps" / "desktop" / "src-tauri" / "src" / "mcp.rs"

CONTRACTS_DIR = REPO_ROOT / "contracts"
METHODS_JSON = CONTRACTS_DIR / "live" / "methods.json"
MCP_TOOLS_JSON = CONTRACTS_DIR / "mcp" / "tools.json"
ERROR_CODES_JSON = CONTRACTS_DIR / "errors" / "codes.json"
CLI_COMMANDS_JSON = CONTRACTS_DIR / "cli" / "commands.json"
SCHEMAS_JSON = CONTRACTS_DIR / "schemas" / "manifests.json"

CONTROL_LANE_METHODS = frozenset(
    {
        "health.ping",
        "shutdown",
        "job.status",
        "job.cancel",
        "job.list_recent",
        "diagnostics.status",
    }
)

STRICT_UNKNOWN_KEY_GUARD = "expected_keys <= actual_keys <= (expected_keys | optional_keys)"

_RUST_SPEC_RE = re.compile(
    r'spec\(\s*"([^"]+)"\s*,\s*(true|false)\s*,\s*"[^"]*"\s*,\s*&\[[^\]]*\]\s*,\s*'
    r"(true|false)\s*,\s*(true|false)\s*,\s*(true|false)",
    re.DOTALL,
)
_MCP_TOOL_RE = re.compile(r'McpToolSpec\s*\{.*?\bname:\s*"([^"]+)"', re.DOTALL)
_MCP_FALLBACK_NAME_RE = re.compile(r'\bname:\s*"([^"]+)"')
_PROTOCOL_FAULT_RE = re.compile(r'ProtocolFault\(\s*"(DF[0-9]+)"')
_QUOTED_DF_RE = re.compile(r'"(DF[0-9]+)"')


def _eval_protocol_expr(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unsupported name in protocol AST: {node.id}")
        return env[node.id]
    if isinstance(node, ast.Set):
        return frozenset(_eval_protocol_expr(elt, env) for elt in node.elts)
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values, strict=True):
            if k is None:
                raise ValueError("Dict unpacking is not supported in protocol AST")
            out[_eval_protocol_expr(k, env)] = _eval_protocol_expr(v, env)
        return out
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "frozenset":
        if not node.args:
            return frozenset()
        if len(node.args) == 1:
            return frozenset(_eval_protocol_expr(node.args[0], env))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left = _eval_protocol_expr(node.left, env)
        right = _eval_protocol_expr(node.right, env)
        return left | right
    raise ValueError(f"Unsupported AST expression node: {ast.dump(node)}")


def _parse_python_protocol() -> tuple[set[str], dict[str, frozenset[str]], dict[str, frozenset[str]], str]:
    source = PROTOCOL_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(PROTOCOL_PY))
    env: dict[str, Any] = {}
    targets = {"PROTOCOL_VERSION", "_REQUEST_METHODS", "_PAYLOAD_KEYS", "_FINETUNE_PHASE_ONE_KEYS", "_OPTIONAL_PAYLOAD_KEYS"}
    for stmt in tree.body:
        name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            value_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            name = stmt.target.id
            value_node = stmt.value
        if name in targets and value_node is not None:
            env[name] = _eval_protocol_expr(value_node, env)

    methods = set(env["_REQUEST_METHODS"])
    required_map: dict[str, frozenset[str]] = env["_PAYLOAD_KEYS"]
    optional_map: dict[str, frozenset[str]] = env["_OPTIONAL_PAYLOAD_KEYS"]
    protocol_version = str(env["PROTOCOL_VERSION"])
    return methods, required_map, optional_map, protocol_version


def _parse_rust_rpc_methods() -> dict[str, dict[str, bool]]:
    text = LIVE_IPC_RS.read_text(encoding="utf-8")
    block_match = re.search(r"pub const RPC_METHODS:.*?=\s*&\[(.*?)\];", text, re.DOTALL)
    if not block_match:
        raise ValueError("Could not locate RPC_METHODS in live_ipc.rs")
    methods: dict[str, dict[str, bool]] = {}
    for canonical, needs_ws, long_to, mutates, destructive in _RUST_SPEC_RE.findall(block_match.group(1)):
        methods[canonical] = {
            "requires_workspace": needs_ws == "true",
            "long_timeout": long_to == "true",
            "mutates": mutates == "true",
            "destructive": destructive == "true",
        }
    return methods


def _parse_mcp_tools() -> list[str]:
    text = MCP_RS.read_text(encoding="utf-8")
    names = _MCP_TOOL_RE.findall(text)
    if not names:
        names = [n for n in _MCP_FALLBACK_NAME_RE.findall(text) if n.startswith("dataforge_")]
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return seen


def _parse_catalog_metadata() -> dict[str, dict[str, str]]:
    text = CATALOG_PY.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(CATALOG_PY))
    catalog_meta: dict[str, dict[str, str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_spec"
            and len(node.args) >= 3
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[1], ast.Constant)
        ):
            code = str(node.args[0].value)
            safe_summary = str(node.args[1].value)
            severity = "UNKNOWN"
            sev_node = node.args[2]
            if isinstance(sev_node, ast.Attribute):
                severity = sev_node.attr
            catalog_meta[code] = {
                "severity": severity,
                "safe_summary": safe_summary,
            }
    return catalog_meta


def _extract_protocol_error_codes() -> dict[str, Any]:
    protocol_text = PROTOCOL_PY.read_text(encoding="utf-8")
    errors_text = ERRORS_PY.read_text(encoding="utf-8")
    main_text = MAIN_PY.read_text(encoding="utf-8")
    codes = sorted(
        set(_PROTOCOL_FAULT_RE.findall(protocol_text))
        | set(_QUOTED_DF_RE.findall(errors_text))
        | set(_PROTOCOL_FAULT_RE.findall(main_text))
    )
    catalog_meta = _parse_catalog_metadata()
    entries = []
    for code in codes:
        meta = catalog_meta.get(code)
        if meta is None:
            raise ValueError(f"Protocol error code {code} missing from diagnostics/catalog.py")
        entries.append(
            {
                "code": code,
                "severity": meta["severity"],
                "safe_summary": meta["safe_summary"],
            }
        )
    return {
        "schema_version": "dataforge.contracts.errors.v1",
        "codes": entries,
    }


def _inspect_argparse_node(parser: argparse.ArgumentParser) -> dict[str, Any]:
    options: set[str] = set()
    subcommands: list[dict[str, Any]] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, subparser in sorted(action.choices.items()):
                subcommands.append({"name": name, **_inspect_argparse_node(subparser)})
        else:
            for opt in action.option_strings:
                if opt not in ("-h", "--help"):
                    options.add(opt)
    return {
        "options": sorted(options),
        "subcommands": subcommands,
    }


def _extract_cli_commands() -> dict[str, Any]:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from dataforge_workbench.cli.parser import _build_parser

    pyproject_doc = tomllib.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))
    scripts = pyproject_doc.get("project", {}).get("scripts", {})
    entry_points = sorted(str(name) for name in scripts)

    cli_fast_text = CLI_FAST_RS.read_text(encoding="utf-8")
    if '"mcp" => crate::mcp::run_mcp_cli' not in cli_fast_text:
        raise ValueError(f"Expected 'mcp' dispatch handler missing from {CLI_FAST_RS}")

    root = _inspect_argparse_node(_build_parser())
    top_commands = root["subcommands"]
    return {
        "schema_version": "dataforge.contracts.cli_commands.v1",
        "entry_points": entry_points,
        "desktop_native_commands": ["mcp"],
        "root_options": root["options"],
        "command_count": len(top_commands),
        "commands": top_commands,
    }


def _extract_schemas_contract() -> dict[str, Any]:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from dataforge_workbench.cli.live_client import LIVE_PROTOCOL
    from dataforge_workbench.desktop.protocol import PROTOCOL_VERSION
    from dataforge_workbench.impact.gate import _EXIT_CODES, IMPACT_GATE_SCHEMA
    from dataforge_workbench.impact.models import (
        ARTIFACT_KINDS,
        COMPARISON_STATUSES,
        CONTAMINATION_STATUSES,
        GATE_VERDICTS,
        IMPACT_ARTIFACT_SCHEMA,
        IMPACT_COMPARISON_SCHEMA,
        IMPACT_EVAL_SCHEMA,
        IMPACT_REPORT_SCHEMA,
        IMPACT_SWEEP_SCHEMA,
        MODEL_FAMILIES,
        TRAINER_SOURCES,
        VERIFICATION_TIERS,
    )
    from dataforge_workbench.plugins.models import PLUGIN_PROTOCOL
    from dataforge_workbench.studio.bundles import (
        BUNDLE_SCHEMA_VERSION,
        VALID_BUNDLE_MODALITIES,
        VALID_BUNDLE_SPLITS,
    )
    from dataforge_workbench.studio.capability_registry import CAPABILITY_REGISTRY_SCHEMA
    from dataforge_workbench.studio.eval_lab import EVAL_RUBRIC_RULE_KINDS
    from dataforge_workbench.studio.recipe_io import TRAINING_PRESET_SCHEMA_VERSION
    from dataforge_workbench.studio.runner_protocol import RUNNER_PROTOCOL_VERSION
    from dataforge_workbench.studio.surgery_policy import SURGERY_POLICY_SCHEMA
    from dataforge_workbench.tools.api import API_VERSION

    return {
        "schema_version": "dataforge.contracts.schemas.v1",
        "protocols": {
            "desktop_sidecar": PROTOCOL_VERSION,
            "live_ipc": LIVE_PROTOCOL,
            "plugin": PLUGIN_PROTOCOL,
            "runner": RUNNER_PROTOCOL_VERSION,
            "tools_api": API_VERSION,
        },
        "schemas": {
            "capability_registry": CAPABILITY_REGISTRY_SCHEMA,
            "multimodal_bundle": BUNDLE_SCHEMA_VERSION,
            "surgery_policy": SURGERY_POLICY_SCHEMA,
            "training_preset": TRAINING_PRESET_SCHEMA_VERSION,
            "impact_artifact": IMPACT_ARTIFACT_SCHEMA,
            "impact_eval_run": IMPACT_EVAL_SCHEMA,
            "impact_comparison": IMPACT_COMPARISON_SCHEMA,
            "impact_report": IMPACT_REPORT_SCHEMA,
            "impact_gate": IMPACT_GATE_SCHEMA,
            "impact_lora_sweep": IMPACT_SWEEP_SCHEMA,
        },
        "enums": {
            "model_families": sorted(MODEL_FAMILIES),
            "artifact_kinds": sorted(ARTIFACT_KINDS),
            "trainer_sources": sorted(TRAINER_SOURCES),
            "verification_tiers": sorted(VERIFICATION_TIERS),
            "comparison_statuses": sorted(COMPARISON_STATUSES),
            "contamination_statuses": sorted(CONTAMINATION_STATUSES),
            "gate_verdicts": sorted(GATE_VERDICTS),
            "gate_exit_codes": dict(sorted(_EXIT_CODES.items())),
            "bundle_modalities": sorted(VALID_BUNDLE_MODALITIES),
            "bundle_splits": list(VALID_BUNDLE_SPLITS),
            "eval_rubric_rule_kinds": sorted(EVAL_RUBRIC_RULE_KINDS),
        },
    }


def build_contracts() -> dict[Path, dict[str, Any]]:
    py_methods, required_map, optional_map, protocol_version = _parse_python_protocol()
    rust_methods = _parse_rust_rpc_methods()

    only_py = sorted(py_methods - set(rust_methods))
    only_rust = sorted(set(rust_methods) - py_methods)
    if only_py != ["shutdown"]:
        raise ValueError(
            f"Python/Rust RPC method mismatch: only_python={only_py}, expected=['shutdown']"
        )
    if only_rust:
        raise ValueError(f"Rust RPC methods missing from Python protocol.py: {only_rust}")

    method_entries: list[dict[str, Any]] = []
    for method in sorted(py_methods):
        rust_meta = rust_methods.get(method)
        internal_only = method == "shutdown"
        mutates = False if internal_only else bool(rust_meta and rust_meta["mutates"])
        requires_workspace = False if internal_only else bool(rust_meta and rust_meta["requires_workspace"])
        if method in CONTROL_LANE_METHODS:
            lane = "control"
        elif mutates:
            lane = "write"
        else:
            lane = "read"
        method_entries.append(
            {
                "method": method,
                "required_keys": sorted(required_map[method]),
                "optional_keys": sorted(optional_map.get(method, frozenset())),
                "mutates": mutates,
                "requires_workspace": requires_workspace,
                "lane": lane,
                "internal_sidecar_only": internal_only,
            }
        )

    methods_doc = {
        "schema_version": "dataforge.contracts.live_methods.v1",
        "protocol_version": protocol_version,
        "method_count": len(method_entries),
        "methods": method_entries,
    }

    mcp_names = _parse_mcp_tools()
    if len(mcp_names) != 17:
        raise ValueError(f"Expected 17 MCP tools in mcp.rs, found {len(mcp_names)}: {mcp_names}")
    mcp_doc = {
        "schema_version": "dataforge.contracts.mcp_tools.v1",
        "tool_count": len(mcp_names),
        "tools": [{"name": name} for name in mcp_names],
    }

    errors_doc = _extract_protocol_error_codes()
    cli_doc = _extract_cli_commands()
    schemas_doc = _extract_schemas_contract()
    return {
        METHODS_JSON: methods_doc,
        MCP_TOOLS_JSON: mcp_doc,
        ERROR_CODES_JSON: errors_doc,
        CLI_COMMANDS_JSON: cli_doc,
        SCHEMAS_JSON: schemas_doc,
    }


def _check_strict_unknown_key_guard() -> None:
    protocol_text = PROTOCOL_PY.read_text(encoding="utf-8")
    if STRICT_UNKNOWN_KEY_GUARD not in protocol_text:
        raise ValueError(
            "Red-Team 1/3 violation: strict unknown-key rejection guard "
            f"{STRICT_UNKNOWN_KEY_GUARD!r} missing from {PROTOCOL_PY}"
        )


def _format_json(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def extract_contracts() -> int:
    _check_strict_unknown_key_guard()
    docs = build_contracts()
    for target, doc in docs.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_format_json(doc), encoding="utf-8")
    print(f"Extracted {len(docs)} canonical contract files under {CONTRACTS_DIR}")
    return 0


def check_contracts() -> int:
    _check_strict_unknown_key_guard()
    docs = build_contracts()
    mismatches = 0
    for target, doc in docs.items():
        expected_text = _format_json(doc)
        if not target.is_file():
            print(f"MISSING contract file: {target}", file=sys.stderr)
            mismatches += 1
            continue
        actual_text = target.read_text(encoding="utf-8")
        if actual_text != expected_text:
            diff = "".join(
                difflib.unified_diff(
                    actual_text.splitlines(keepends=True),
                    expected_text.splitlines(keepends=True),
                    fromfile=str(target.relative_to(REPO_ROOT)),
                    tofile=f"{target.relative_to(REPO_ROOT)} (expected)",
                )
            )
            print(f"DRIFT detected in {target}:\n{diff}", file=sys.stderr)
            mismatches += 1
    if mismatches:
        return 1
    print(f"All {len(docs)} canonical contracts match codebase.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonical contracts extractor and drift checker.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extract", action="store_true", help="Write canonical contracts under contracts/.")
    mode.add_argument("--check", action="store_true", help="Verify contracts/ match codebase with zero drift.")
    args = parser.parse_args(argv)
    if args.extract:
        return extract_contracts()
    return check_contracts()


if __name__ == "__main__":
    raise SystemExit(main())
