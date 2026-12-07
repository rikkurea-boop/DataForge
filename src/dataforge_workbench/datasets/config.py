from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TrainingCandidateConfig:
    mode: Literal["source_only", "teacher_pair"] = "source_only"
    source_group_policy: Literal["asset_id_v1"] = "asset_id_v1"

    def __post_init__(self) -> None:
        if self.mode not in {"source_only", "teacher_pair"}:
            raise ValueError("mode must be source_only or teacher_pair")
        if self.source_group_policy != "asset_id_v1":
            raise ValueError("unsupported source_group_policy")


@dataclass(frozen=True)
class DeterministicQAConfig:
    input_soft_limit_bytes: int = 16384
    input_hard_limit_bytes: int = 65536
    target_soft_limit_bytes: int = 16384
    target_hard_limit_bytes: int = 65536
    duplicate_policy: Literal["suspicious_after_first"] = "suspicious_after_first"
    placeholder_policy: Literal["m7_placeholder_v1"] = "m7_placeholder_v1"

    def __post_init__(self) -> None:
        if not 0 < self.input_soft_limit_bytes <= self.input_hard_limit_bytes:
            raise ValueError("input limits must satisfy 0 < soft <= hard")
        if not 0 < self.target_soft_limit_bytes <= self.target_hard_limit_bytes:
            raise ValueError("target limits must satisfy 0 < soft <= hard")
        if self.duplicate_policy != "suspicious_after_first":
            raise ValueError("unsupported duplicate_policy")
        if self.placeholder_policy != "m7_placeholder_v1":
            raise ValueError("unsupported placeholder_policy")


@dataclass(frozen=True)
class DatasetSplitConfig:
    train_basis_points: int = 9000
    validation_basis_points: int = 500
    test_basis_points: int = 500
    seed: str = "dataforge-m7-v1"
    source_group_policy: Literal["asset_id_v1"] = "asset_id_v1"

    def __post_init__(self) -> None:
        values = (
            self.train_basis_points,
            self.validation_basis_points,
            self.test_basis_points,
        )
        if any(value < 0 for value in values) or sum(values) != 10000:
            raise ValueError("split basis points must be non-negative and sum to 10000")
        if not isinstance(self.seed, str) or not self.seed:
            raise ValueError("seed must be non-empty")
        if self.source_group_policy != "asset_id_v1":
            raise ValueError("unsupported source_group_policy")


@dataclass(frozen=True)
class DatasetExportConfig:
    export_schema: Literal["dataforge.dataset-record.jsonl@1"] = (
        "dataforge.dataset-record.jsonl@1"
    )
    manifest_schema: Literal["dataforge.dataset-manifest.json@1"] = (
        "dataforge.dataset-manifest.json@1"
    )

    def __post_init__(self) -> None:
        if self.export_schema != "dataforge.dataset-record.jsonl@1":
            raise ValueError("unsupported export_schema")
        if self.manifest_schema != "dataforge.dataset-manifest.json@1":
            raise ValueError("unsupported manifest_schema")
