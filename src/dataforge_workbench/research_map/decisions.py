"""Materialize one validated selection at a time."""

import ast
import math
import operator
from dataclasses import asdict, dataclass, field
from keyword import iskeyword

from .store import ResearchMapStore, RevisionConflictError


@dataclass
class DecisionUnit:
    id: str
    label: str
    choices: list
    default_choice: object
    rationale: str = ""
    evidence_ids: list = field(default_factory=list)
    constraints: list = field(default_factory=list)

    def __post_init__(self):
        if (
            not isinstance(self.id, str)
            or not self.id.isidentifier()
            or iskeyword(self.id)
            or self.id.startswith("__")
            or not isinstance(self.label, str)
            or not self.label.strip()
        ):
            raise ValueError("Invalid decision ID or label")
        if (
            not isinstance(self.choices, list)
            or not self.choices
            or not any(
                type(x) is type(self.default_choice) and x == self.default_choice
                for x in self.choices
            )
        ):
            raise ValueError("Invalid choices or default")
        for x in [*self.choices, self.default_choice]:
            _scalar(x)
        for items in (self.constraints, self.evidence_ids):
            if not isinstance(items, list) or any(
                not isinstance(x, str) for x in items
            ):
                raise ValueError("Expected string list")
        for expr in self.constraints:
            _parse(expr)


_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda x, y: x in y,
    ast.NotIn: lambda x, y: x not in y,
}
_ARITH = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _scalar(x):
    if (
        x is None
        or type(x) is bool
        or (type(x) is str and len(x) <= 4096)
        or (type(x) is int and x.bit_length() <= 256)
        or (type(x) is float and math.isfinite(x))
    ):
        return x
    raise ValueError("Invalid or oversized literal")


def _parse(expr):
    if not isinstance(expr, str) or len(expr) > 4096:
        raise ValueError("Invalid expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid constraint") from exc
    allowed = (
        ast.Expression,
        ast.Constant,
        ast.List,
        ast.Tuple,
        ast.Set,
        ast.Name,
        ast.Load,
        ast.BoolOp,
        ast.And,
        ast.Or,
        ast.UnaryOp,
        ast.Not,
        ast.USub,
        ast.UAdd,
        ast.Compare,
        ast.BinOp,
        *_COMPARE,
        *_ARITH,
    )
    for i, node in enumerate(ast.walk(tree)):
        if (
            i > 256
            or type(node) not in allowed
            or isinstance(node, ast.Name)
            and node.id.startswith("__")
        ):
            raise ValueError("Forbidden constraint expression")
    return tree.body


def safe_eval_constraint(expr: str, env: dict[str, object]) -> bool:
    root = _parse(expr)
    for node in ast.walk(root):
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError("Unknown decision")
            _scalar(env[node.id])

    def numeric(x):
        if type(x) not in (int, float):
            raise ValueError("Expected numeric operand")
        return x

    def visit(node):
        if isinstance(node, ast.Constant):
            return _scalar(node.value)
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](
                visit(n) for n in node.elts
            )
        if isinstance(node, ast.BoolOp):
            return (all if isinstance(node.op, ast.And) else any)(
                visit(n) for n in node.values
            )
        if isinstance(node, ast.UnaryOp):
            x = visit(node.operand)
            if isinstance(node.op, ast.Not):
                return not x
            return -numeric(x) if isinstance(node.op, ast.USub) else numeric(x)
        if isinstance(node, ast.BinOp):
            return _scalar(
                _ARITH[type(node.op)](
                    numeric(visit(node.left)), numeric(visit(node.right))
                )
            )
        if isinstance(node, ast.Compare):
            x = visit(node.left)
            for op, right in zip(node.ops, node.comparators, strict=True):
                y = visit(right)
                if not _COMPARE[type(op)](x, y):
                    return False
                x = y
            return True
        raise ValueError("Unsupported expression")

    try:
        return bool(visit(root))
    except (TypeError, OverflowError) as exc:
        raise ValueError("Invalid constraint operands") from exc


def validate_decision_selection(units, selection):
    units = [DecisionUnit(**u) if isinstance(u, dict) else u for u in units]
    env = {u.id: u.default_choice for u in units}
    if (
        len(env) != len(units)
        or not isinstance(selection, dict)
        or selection.keys() - env.keys()
    ):
        raise ValueError("Unknown or duplicate decision")
    env.update(selection)
    for u in units:
        if not any(
            type(env[u.id]) is type(c) and env[u.id] == c for c in u.choices
        ):
            raise ValueError(
                f"Invalid selection for {u.id}: {env[u.id]!r} not in {u.choices!r}"
            )
        for expr in u.constraints:
            if not safe_eval_constraint(expr, env):
                raise ValueError(
                    f"Invalid selection for {u.id}: violates constraint '{expr}'"
                )
    return env


def upsert_decision(workspace_root, project_id, payload):
    unit = DecisionUnit(**payload)
    store = ResearchMapStore(workspace_root)
    with store._edit(project_id) as project:
        project.setdefault("decisions", {})[unit.id] = asdict(unit)
    return project


def create_lazy_branch(
    workspace_root,
    project_id,
    selection,
    *,
    branch_id,
    parent_branch_id="main",
    name=None,
    max_materialized_branches=32,
    expected_revision=None,
):
    store = ResearchMapStore(workspace_root)
    project = store.load_project(project_id)
    if (
        type(max_materialized_branches) != int
        or len(project["branches"]) - 1 >= max_materialized_branches
    ):
        raise ValueError("Branch budget exceeded")
    if not project.get("decisions"):
        raise ValueError("No decisions")
    patch = validate_decision_selection(project["decisions"].values(), selection)
    # Compare-and-swap pins both the budget and decision set under the store lock.
    if expected_revision is not None and expected_revision != project["revision"]:
        raise RevisionConflictError("Stale revision")
    return store.create_branch(
        project_id,
        parent_branch_id,
        branch_id,
        name or branch_id,
        patch,
        project["revision"],
    )
