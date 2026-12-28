"""DAG node graph editor with cycle detection, JSON save/load, and replay (DF-058)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import atomic_write_text


class CycleDetectedError(ValueError):
    """Raised when a directed graph contains an invalid cycle."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        super().__init__(f"Invalid cycle detected: {' -> '.join(cycle)}")


@dataclass
class NodeSpec:
    node_id: str
    op: str
    config: dict[str, Any] = field(default_factory=dict)


class NodeGraph:
    """Directed acyclic operation graph supporting save, load, and deterministic replay."""

    def __init__(self) -> None:
        self.nodes: dict[str, NodeSpec] = {}
        self.edges: list[tuple[str, str]] = []

    def add_node(self, node_id: str, op: str, config: dict[str, Any] | None = None) -> NodeSpec:
        if not node_id.strip():
            raise ValueError("node_id must be non-empty")
        if node_id in self.nodes:
            raise ValueError(f"Node '{node_id}' already exists")
        spec = NodeSpec(node_id=node_id, op=op, config=dict(config or {}))
        self.nodes[node_id] = spec
        return spec

    def add_edge(self, src: str, dst: str) -> None:
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError(f"Both endpoints must exist: '{src}' -> '{dst}'")
        edge = (src, dst)
        if edge not in self.edges:
            self.edges.append(edge)

    def _adjacency(self) -> dict[str, list[str]]:
        adj: dict[str, list[str]] = {nid: [] for nid in sorted(self.nodes)}
        for src, dst in sorted(self.edges):
            adj[src].append(dst)
        return adj

    def validate_acyclic(self) -> None:
        adj = self._adjacency()
        color: dict[str, int] = dict.fromkeys(adj, 0)  # 0=white, 1=gray, 2=black
        stack: list[str] = []

        def dfs(node: str) -> None:
            color[node] = 1
            stack.append(node)
            for nxt in adj[node]:
                if color[nxt] == 1:
                    start = stack.index(nxt)
                    raise CycleDetectedError([*stack[start:], nxt])
                if color[nxt] == 0:
                    dfs(nxt)
            stack.pop()
            color[node] = 2

        for node in adj:
            if color[node] == 0:
                dfs(node)

    def topological_order(self) -> list[str]:
        self.validate_acyclic()
        adj = self._adjacency()
        indegree: dict[str, int] = dict.fromkeys(adj, 0)
        for _, dst in self.edges:
            indegree[dst] += 1
        ready = sorted(nid for nid, deg in indegree.items() if deg == 0)
        order: list[str] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for nxt in adj[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
            ready.sort()
        return order

    def replay(
        self,
        handlers: dict[str, Callable[[Any, dict[str, Any]], Any]],
        initial_input: Any,
    ) -> dict[str, Any]:
        order = self.topological_order()
        preds: dict[str, list[str]] = {nid: [] for nid in order}
        for src, dst in sorted(self.edges):
            preds[dst].append(src)

        outputs: dict[str, Any] = {}
        for nid in order:
            spec = self.nodes[nid]
            if spec.op not in handlers:
                raise KeyError(f"Missing handler for op '{spec.op}'")
            upstream = preds[nid]
            if not upstream:
                value = initial_input
            elif len(upstream) == 1:
                value = outputs[upstream[0]]
            else:
                value = {u: outputs[u] for u in upstream}
            outputs[nid] = handlers[spec.op](value, spec.config)

        return {"order": order, "outputs": outputs}

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "nodes": [
                {"node_id": n.node_id, "op": n.op, "config": n.config}
                for n in (self.nodes[k] for k in sorted(self.nodes))
            ],
            "edges": [[s, d] for s, d in sorted(self.edges)],
        }
        atomic_write_text(out_path, json.dumps(payload, indent=2, sort_keys=True))
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> NodeGraph:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        graph = cls()
        for raw in data["nodes"]:
            graph.add_node(raw["node_id"], raw["op"], raw.get("config"))
        for src, dst in data["edges"]:
            graph.add_edge(src, dst)
        return graph
