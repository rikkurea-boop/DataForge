"""Branching experiment tweak editor with multi-step undo/redo and atomic save (DF-055)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import atomic_write_text


def _state_digest(params: dict[str, Any]) -> str:
    encoded = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class BranchState:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    undo_stack: list[dict[str, Any]] = field(default_factory=list)
    redo_stack: list[dict[str, Any]] = field(default_factory=list)
    tweaks: list[dict[str, Any]] = field(default_factory=list)

    def digest(self) -> str:
        return _state_digest(self.params)


class ExperimentEditor:
    """Manages branching parameter stacks with full undo/redo and JSON persistence."""

    def __init__(self, initial_params: dict[str, Any] | None = None) -> None:
        base = copy.deepcopy(initial_params or {})
        self.branches: dict[str, BranchState] = {"main": BranchState(name="main", params=base)}
        self.active_branch: str = "main"

    def _branch(self, name: str | None = None) -> BranchState:
        target = name or self.active_branch
        if target not in self.branches:
            raise KeyError(f"Unknown branch '{target}'")
        return self.branches[target]

    def create_branch(self, name: str, *, from_branch: str | None = None) -> BranchState:
        if not name.strip():
            raise ValueError("Branch name must be non-empty")
        if name in self.branches:
            raise ValueError(f"Branch '{name}' already exists")
        src = self._branch(from_branch)
        branch = BranchState(
            name=name,
            params=copy.deepcopy(src.params),
            undo_stack=copy.deepcopy(src.undo_stack),
            redo_stack=copy.deepcopy(src.redo_stack),
            tweaks=copy.deepcopy(src.tweaks),
        )
        self.branches[name] = branch
        return branch

    def checkout(self, name: str) -> BranchState:
        branch = self._branch(name)
        self.active_branch = name
        return branch

    def push_tweak(self, patch: dict[str, Any], *, note: str = "") -> dict[str, Any]:
        branch = self._branch()
        branch.undo_stack.append(copy.deepcopy(branch.params))
        branch.redo_stack.clear()
        branch.params.update(copy.deepcopy(patch))
        entry = {"patch": copy.deepcopy(patch), "note": note, "digest": branch.digest()}
        branch.tweaks.append(entry)
        return copy.deepcopy(branch.params)

    def undo(self, steps: int = 1) -> dict[str, Any]:
        if steps <= 0:
            raise ValueError("steps must be > 0")
        branch = self._branch()
        for _ in range(steps):
            if not branch.undo_stack:
                raise IndexError("Undo stack is empty")
            branch.redo_stack.append(copy.deepcopy(branch.params))
            branch.params = branch.undo_stack.pop()
        return copy.deepcopy(branch.params)

    def redo(self, steps: int = 1) -> dict[str, Any]:
        if steps <= 0:
            raise ValueError("steps must be > 0")
        branch = self._branch()
        for _ in range(steps):
            if not branch.redo_stack:
                raise IndexError("Redo stack is empty")
            branch.undo_stack.append(copy.deepcopy(branch.params))
            branch.params = branch.redo_stack.pop()
        return copy.deepcopy(branch.params)

    def branch_snapshot(self, name: str | None = None) -> dict[str, Any]:
        branch = self._branch(name)
        return {
            "branch": branch.name,
            "params": copy.deepcopy(branch.params),
            "digest": branch.digest(),
            "undo_depth": len(branch.undo_stack),
            "redo_depth": len(branch.redo_stack),
        }

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "active_branch": self.active_branch,
            "branches": {
                name: {
                    "name": br.name,
                    "params": br.params,
                    "undo_stack": br.undo_stack,
                    "redo_stack": br.redo_stack,
                    "tweaks": br.tweaks,
                    "digest": br.digest(),
                }
                for name, br in sorted(self.branches.items())
            },
        }
        atomic_write_text(out_path, json.dumps(payload, indent=2, sort_keys=True))
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> ExperimentEditor:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        editor = cls()
        editor.branches = {}
        for name, raw in data["branches"].items():
            br = BranchState(
                name=raw["name"],
                params=copy.deepcopy(raw["params"]),
                undo_stack=copy.deepcopy(raw["undo_stack"]),
                redo_stack=copy.deepcopy(raw["redo_stack"]),
                tweaks=copy.deepcopy(raw["tweaks"]),
            )
            if br.digest() != raw["digest"]:
                raise ValueError(f"Digest mismatch when loading branch '{name}'")
            editor.branches[name] = br
        editor.active_branch = data["active_branch"]
        if editor.active_branch not in editor.branches:
            raise ValueError(f"Active branch '{editor.active_branch}' missing from file")
        return editor
