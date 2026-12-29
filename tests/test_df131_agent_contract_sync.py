"""Drift checks keeping agent docs synchronized with canonical contracts (DF-131)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.check_public_release_hygiene import is_private_only_path

ROOT = Path(__file__).resolve().parents[1]
AGENTS_MD = ROOT / "AGENTS.md"
DOCS_MCP_MD = ROOT / "docs" / "mcp.md"
README_MD = ROOT / "README.md"
README_VI_MD = ROOT / "README.vi.md"
METHODS_JSON = ROOT / "contracts" / "live" / "methods.json"
MCP_TOOLS_JSON = ROOT / "contracts" / "mcp" / "tools.json"
LIVE_IPC_RS = ROOT / "apps" / "desktop" / "src-tauri" / "src" / "live_ipc.rs"
MCP_RS = ROOT / "apps" / "desktop" / "src-tauri" / "src" / "mcp.rs"
MCP_RESEARCH_RS = ROOT / "apps" / "desktop" / "src-tauri" / "src" / "mcp_research.rs"

_RUST_SPEC_RE = re.compile(
    r'spec\(\s*"([^"]+)"\s*,\s*(?:true|false)\s*,\s*"[^"]*"\s*,\s*&\[[^\]]*\]\s*,\s*'
    r"(?:true|false)\s*,\s*(?:true|false)\s*,\s*(true|false)",
    re.DOTALL,
)


def _load_contract_facts() -> dict[str, object]:
    live_doc = json.loads(METHODS_JSON.read_text(encoding="utf-8"))
    methods = live_doc["methods"]
    internal = sorted(m["method"] for m in methods if m["internal_sidecar_only"])
    public = sorted(m["method"] for m in methods if not m["internal_sidecar_only"])

    live_rs = LIVE_IPC_RS.read_text(encoding="utf-8")
    rpc_block = re.search(r"pub const RPC_METHODS:.*?=\s*&\[(.*?)\];", live_rs, re.DOTALL)
    assert rpc_block is not None
    specs = _RUST_SPEC_RE.findall(rpc_block.group(1))
    rust_methods = sorted(name for name, _ in specs)
    destructive = sorted(name for name, is_destructive in specs if is_destructive == "true")

    tools_doc = json.loads(MCP_TOOLS_JSON.read_text(encoding="utf-8"))
    mcp_tools = [entry["name"] for entry in tools_doc["tools"]]

    mcp_rs = MCP_RS.read_text(encoding="utf-8")
    tools_block = re.search(r"const TOOLS: &\[ToolSpec\] = &\[(.*?)\n\];", mcp_rs, re.DOTALL)
    assert tools_block is not None
    rust_mcp_tools = re.findall(r'name:\s*"([^"]+)"', tools_block.group(1))

    research_rs = MCP_RESEARCH_RS.read_text(encoding="utf-8")
    profile_match = re.search(r'RESEARCH_PROFILE:\s*&str\s*=\s*"([^"]+)"', research_rs)
    tool_match = re.search(r'RESEARCH_TOOL_NAME:\s*&str\s*=\s*"([^"]+)"', research_rs)
    actions_block = re.search(
        r"pub\(crate\) const RESEARCH_ACTIONS:\s*&\[&str\]\s*=\s*&\[(.*?)\];",
        research_rs,
        re.DOTALL,
    )
    assert profile_match and tool_match and actions_block
    research_actions = re.findall(r'"([^"]+)"', actions_block.group(1))

    return {
        "total_methods": live_doc["method_count"],
        "public_methods": public,
        "internal_methods": internal,
        "rust_methods": rust_methods,
        "destructive_methods": destructive,
        "mcp_tool_count": tools_doc["tool_count"],
        "mcp_tools": mcp_tools,
        "rust_mcp_tools": rust_mcp_tools,
        "research_profile": profile_match.group(1),
        "research_tool": tool_match.group(1),
        "research_action_count": len(research_actions),
    }


def test_agents_md_matches_live_ipc_and_destructive_counts() -> None:
    facts = _load_contract_facts()
    text = AGENTS_MD.read_text(encoding="utf-8")
    total = facts["total_methods"]
    public_count = len(facts["public_methods"])
    internal = facts["internal_methods"]
    destructive = facts["destructive_methods"]

    assert facts["rust_methods"] == facts["public_methods"]
    assert internal == ["shutdown"]
    assert f"**{public_count} Live IPC RPCs**" in text
    assert f"**{public_count} Live IPC RPC methods**" in text
    assert f"### 6.3 Complete {public_count}/{public_count} Live Shortcut Families" in text
    assert f"`{total}` total" in text
    assert f"full {public_count}-method Live IPC parameter catalog" in text
    assert f"**{len(destructive)} destructive / owner-confirmed RPCs**" in text
    assert f"the {len(destructive)} destructive / owner-confirmed RPCs:" in text
    for method in destructive:
        assert f"`{method}`" in text, f"Missing destructive RPC {method} in AGENTS.md"

    # Reject regression to previously stale counts.
    for stale in (
        "91 Live IPC",
        "91/91 Live",
        "92-method parameter catalog",
        "The 9 destructive / owner-confirmed RPCs",
    ):
        assert stale not in text


def test_agents_md_and_docs_mcp_match_mcp_profiles() -> None:
    facts = _load_contract_facts()
    agents = AGENTS_MD.read_text(encoding="utf-8")
    mcp_doc = DOCS_MCP_MD.read_text(encoding="utf-8")

    assert facts["mcp_tools"] == facts["rust_mcp_tools"]
    assert facts["research_tool"] not in facts["mcp_tools"]
    assert f"**{facts['mcp_tool_count']}** tools in `contracts/mcp/tools.json`" in agents
    assert f"**`default` profile (`{facts['mcp_tool_count']}` tools" in agents
    for tool_name in facts["mcp_tools"]:
        assert f"`{tool_name}`" in agents, f"Missing MCP tool {tool_name} in AGENTS.md"
        assert f"`{tool_name}`" in mcp_doc, f"Missing MCP tool {tool_name} in docs/mcp.md"

    profile = facts["research_profile"]
    research_tool = facts["research_tool"]
    action_count = facts["research_action_count"]
    assert f"**`{profile}` profile (`1` tool" in agents
    assert f"`{research_tool}`" in agents
    assert f"**{action_count}** actions in `RESEARCH_ACTIONS`" in agents
    assert f"--profile {profile}" in mcp_doc
    assert f"`{research_tool}`" in mcp_doc
    assert f"`{action_count}` actions in `RESEARCH_ACTIONS`" in mcp_doc
    assert "python scripts/generate_contracts.py --check" in agents


def test_public_capability_docs_match_contract_counts() -> None:
    facts = _load_contract_facts()
    total = facts["total_methods"]
    public_count = len(facts["public_methods"])
    mcp_count = facts["mcp_tool_count"]

    mcp_doc = DOCS_MCP_MD.read_text(encoding="utf-8")
    assert f"{public_count} Live IPC RPCs" in mcp_doc
    assert f"{total} `dataforge.desktop.v1`" in mcp_doc
    assert f"({mcp_count} Curated" in mcp_doc

    for rel, path in (("README.md", README_MD), ("README.vi.md", README_VI_MD)):
        text = path.read_text(encoding="utf-8")
        assert f"{mcp_count} tool" in text, f"{rel} missing MCP tool count {mcp_count}"
        assert f"**{public_count} Live IPC RPC" in text, f"{rel} missing {public_count} Live IPC RPCs"
        assert f"{total} " in text, f"{rel} missing total method count {total}"


def test_agents_md_stays_excluded_from_public_release() -> None:
    assert is_private_only_path("AGENTS.md")
    assert "AGENTS.md" in (ROOT / "scripts" / "check_public_release_hygiene.py").read_text(encoding="utf-8")
    assert "AGENTS.md" in (ROOT / "scripts" / "stage_public_release.py").read_text(encoding="utf-8")
