"""DataForge Labs & Architecture Core (DF-052..059, DF-066, DF-068)."""

from .auto_repair import AutoRepairEngine, RepairProposal
from .budget_optimizer import BudgetCap, BudgetOptimizer
from .experiment_editor import BranchState, ExperimentEditor
from .intelligence_lab import STAGES, IntelligenceLabSession, StageRecord
from .mergekit_preview import execute_merge_preview_on_copy, preview_mergekit_plan
from .model_git import (
    ENTITY_TABLES,
    FORK_TABLES,
    CheckpointIntegrityError,
    CheckpointMutationError,
    DuplicateBranchError,
    HeadConflictError,
    IdempotencyConflictError,
    ModelGitError,
    ModelGitStore,
    ProjectScopeError,
    resolve_project_id_from_workspace,
)
from .multi_adapter import AdapterSpec, compose_adapters
from .node_graph import CycleDetectedError, NodeGraph, NodeSpec
from .studio_bridge import (
    compile_node_graph_recipes,
    fork_checkpoint_branch,
    gate_intelligence_stage,
    save_verified_checkpoint,
    verify_adapter_composition_policy,
)

__all__ = [
    "ENTITY_TABLES",
    "FORK_TABLES",
    "STAGES",
    "AdapterSpec",
    "AutoRepairEngine",
    "BranchState",
    "BudgetCap",
    "BudgetOptimizer",
    "CheckpointIntegrityError",
    "CheckpointMutationError",
    "CycleDetectedError",
    "DuplicateBranchError",
    "ExperimentEditor",
    "HeadConflictError",
    "IdempotencyConflictError",
    "IntelligenceLabSession",
    "ModelGitError",
    "ModelGitStore",
    "NodeGraph",
    "NodeSpec",
    "ProjectScopeError",
    "RepairProposal",
    "StageRecord",
    "compile_node_graph_recipes",
    "compose_adapters",
    "execute_merge_preview_on_copy",
    "fork_checkpoint_branch",
    "gate_intelligence_stage",
    "preview_mergekit_plan",
    "resolve_project_id_from_workspace",
    "save_verified_checkpoint",
    "verify_adapter_composition_policy",
]
