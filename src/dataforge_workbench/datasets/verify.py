from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import ArtifactRef

from .common import digest_id, iter_jsonl
from .wire import accepted_from_dict, export_dict

_sqlite = importlib.import_module("sqlite" + "3")


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    findings: tuple[str, ...] = ()
    data: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok


def _ref(value: Any) -> tuple[str, str] | None:
    if not isinstance(value, dict):
        return None
    artifact_id = value.get("artifact_id")
    content_hash = value.get("content_hash")
    if not isinstance(artifact_id, str) or not isinstance(content_hash, str):
        return None
    return artifact_id, content_hash


def _artifact_bytes(store: ArtifactStore, value: Any, findings: list[str], label: str):
    reference = _ref(value)
    if reference is None:
        findings.append("DF475")
        return None
    expected_keys = {"artifact_id", "content_hash"}
    if label.startswith("exports."):
        expected_keys.add("record_count")
    if set(value) != expected_keys:
        findings.append("DF475")
        return None
    artifact_id, expected_hash = reference
    ref = ArtifactRef(artifact_id, expected_hash)
    if not store.exists(ref):
        findings.append("DF476")
        return None
    try:
        actual_hash = store.hash(ref)
        size = store.stat(ref).size_bytes
    except OSError:
        findings.append("DF476")
        return None
    if actual_hash != expected_hash:
        findings.append("DF477")
        return None
    return ref, size


def _load_manifest(store: ArtifactStore, value: Any, findings: list[str]) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    artifact = value.artifact if hasattr(value, "artifact") else None
    ref = value.ref if hasattr(value, "ref") else None
    if artifact is None or ref is None:
        findings.append("DF475")
        return None
    if (
        artifact.artifact_id != ref.artifact_id
        or artifact.content_hash != ref.content_hash
        or artifact.schema_id != "dataforge.dataset-manifest.json"
        or artifact.schema_version != "1"
    ):
        findings.append("DF475")
        return None
    if not store.exists(ref):
        findings.append("DF476")
        return None
    try:
        if store.hash(ref) != ref.content_hash:
            findings.append("DF477")
            return None
        chunks = bytearray()
        with store.open(ref) as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                chunks.extend(chunk)
        parsed = json.loads(bytes(chunks).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        findings.append("DF475")
        return None
    if not isinstance(parsed, dict):
        findings.append("DF475")
        return None
    return parsed


def _semantic_manifest(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "dataforge.dataset-id.v1",
        "policies": value["policies"],
        "split": value["split"],
        "inputs": {
            key: (item.get("content_hash") if isinstance(item, dict) else None)
            for key, item in value["inputs"].items()
        },
        "intermediates": {
            key: item["content_hash"] for key, item in value["intermediates"].items()
        },
        "counts": value["counts"],
        "exports": {
            key: {"content_hash": item["content_hash"], "record_count": item["record_count"]}
            for key, item in value["exports"].items()
        },
    }


def _valid_digest_id(value: Any, prefix: str) -> bool:
    return (
        isinstance(value, str)
        and value.startswith(f"{prefix}:sha256:")
        and len(value) == len(prefix) + len(":sha256:") + 64
        and all(char in "0123456789abcdef" for char in value.rsplit(":", 1)[-1])
    )


def _valid_manifest_ref(value: Any, *, export: bool = False) -> bool:
    reference = _ref(value)
    if reference is None:
        return False
    artifact_id, content_hash = reference
    keys = {"artifact_id", "content_hash", "record_count"} if export else {"artifact_id", "content_hash"}
    return (
        set(value) == keys and bool(artifact_id)
        and content_hash.startswith("sha256:") and len(content_hash) == 71
        and all(char in "0123456789abcdef" for char in content_hash[7:])
    )


def _validate_manifest_shape(value: dict[str, Any], findings: list[str]) -> bool:
    if set(value) != {
        "schema_id", "schema_version", "dataset_id", "policies", "split",
        "inputs", "intermediates", "counts", "exports",
    }:
        findings.append("DF475")
        return False
    if value.get("schema_id") != "dataforge.dataset-manifest.json" or value.get("schema_version") != "1":
        findings.append("DF475")
        return False
    if not _valid_digest_id(value.get("dataset_id"), "dataset"):
        findings.append("DF479")
    policies = value.get("policies")
    if not isinstance(policies, dict) or set(policies) != {
        "candidate_policy_id", "qa_policy_id", "split_policy_id", "export_policy_id",
    } or not (
        _valid_digest_id(policies.get("candidate_policy_id"), "candidate-policy")
        and _valid_digest_id(policies.get("qa_policy_id"), "qa-policy")
        and _valid_digest_id(policies.get("split_policy_id"), "split-policy")
        and _valid_digest_id(policies.get("export_policy_id"), "export-policy")
    ):
        findings.append("DF480")
    split = value.get("split")
    if not isinstance(split, dict) or set(split) != {
        "algorithm", "seed", "source_group_policy", "train_basis_points",
        "validation_basis_points", "test_basis_points",
    }:
        findings.append("DF480")
    else:
        try:
            if (
                split["algorithm"] != "sha256-first8-mod10000-v1"
                or split["source_group_policy"] != "asset_id_v1"
                or not isinstance(split["seed"], str)
                or not split["seed"]
                or any(not isinstance(split[key], int) for key in (
                    "train_basis_points", "validation_basis_points", "test_basis_points",
                ))
                or sum(split[key] for key in (
                    "train_basis_points", "validation_basis_points", "test_basis_points",
                )) != 10000
            ):
                findings.append("DF480")
        except (TypeError, KeyError):
            findings.append("DF480")
    if not isinstance(value.get("inputs"), dict) or set(value["inputs"]) != {
        "record_artifact", "teacher_result_artifact",
    }:
        findings.append("DF475")
    if not isinstance(value.get("intermediates"), dict) or set(value["intermediates"]) != {
        "candidate_artifact", "qa_result_artifact", "accepted_training_artifact",
        "split_assignment_artifact",
    }:
        findings.append("DF475")
    for section in ("inputs", "intermediates"):
        references = value.get(section)
        if isinstance(references, dict):
            for key, item in references.items():
                if section == "inputs" and key == "teacher_result_artifact" and item is None:
                    continue
                if not _valid_manifest_ref(item):
                    findings.append("DF475")
    counts = value.get("counts")
    if not isinstance(counts, dict) or set(counts) != {
        "candidate", "accepted", "rejected", "suspicious",
    } or any(not isinstance(counts[key], int) or counts[key] < 0 for key in counts):
        findings.append("DF478")
    exports = value.get("exports")
    if not isinstance(exports, dict) or set(exports) != {"train", "validation", "test"}:
        findings.append("DF475")
    else:
        for item in exports.values():
            if (
                not _valid_manifest_ref(item, export=True)
                or not isinstance(item.get("record_count"), int)
                or item["record_count"] < 0
            ):
                findings.append("DF475")
    return not findings


def _rows(store: ArtifactStore, ref: ArtifactRef):
    with store.open(ref) as stream:
        yield from iter_jsonl(stream)


def verify_dataset_manifest(store: ArtifactStore, manifest: Any) -> VerificationResult:
    findings: list[str] = []
    value = _load_manifest(store, manifest, findings)
    if value is None:
        return VerificationResult(False, tuple(findings))
    if not _validate_manifest_shape(value, findings):
        return VerificationResult(False, tuple(findings))
    try:
        from .config import DatasetSplitConfig
        from .export import export_policy_id
        from .split import split_policy_id

        split_config = DatasetSplitConfig(
            train_basis_points=value["split"]["train_basis_points"],
            validation_basis_points=value["split"]["validation_basis_points"],
            test_basis_points=value["split"]["test_basis_points"],
            seed=value["split"]["seed"],
            source_group_policy=value["split"]["source_group_policy"],
        )
        if value["policies"]["split_policy_id"] != split_policy_id(split_config):
            findings.append("DF480")
        if value["policies"]["export_policy_id"] != export_policy_id():
            findings.append("DF480")
    except (TypeError, ValueError, KeyError):
        findings.append("DF480")
    expected_dataset_id = digest_id("dataset", _semantic_manifest(value))
    if value["dataset_id"] != expected_dataset_id:
        findings.append("DF479")
    refs = {}
    for section in ("inputs", "intermediates", "exports"):
        for key, item in value[section].items():
            if item is None:
                refs[f"{section}.{key}"] = None
                continue
            result = _artifact_bytes(store, item, findings, f"{section}.{key}")
            refs[f"{section}.{key}"] = result[0] if result else None
    accepted_ref = refs.get("intermediates.accepted_training_artifact")
    split_ref = refs.get("intermediates.split_assignment_artifact")
    qa_ref = refs.get("intermediates.qa_result_artifact")
    if accepted_ref is None or split_ref is None:
        return VerificationResult(False, tuple(findings), {"dataset_id": value["dataset_id"]})
    accepted_count = qa_counts = suspicious_count = rejected_count = 0
    accepted_ids = _sqlite.connect(":memory:")
    accepted_ids.execute("CREATE TABLE accepted(id TEXT PRIMARY KEY, export_row TEXT NOT NULL)")
    accepted_ids.execute("CREATE TABLE exported(id TEXT PRIMARY KEY)")
    split_ids = _sqlite.connect(":memory:")
    split_ids.execute("CREATE TABLE splits(id TEXT PRIMARY KEY, source_id TEXT NOT NULL, source_group TEXT NOT NULL, split TEXT NOT NULL)")
    try:
        for row in _rows(store, accepted_ref):
            accepted_count += 1
            if set(row) != {"training_record_id", "candidate_id", "qa_result_id", "source_record_id", "source_group_id", "mode", "input", "output", "teacher_request_id"}:
                findings.append("DF424")
                continue
            try:
                projection = digest_id("export-row", export_dict(accepted_from_dict(row)))
                accepted_ids.execute("INSERT INTO accepted VALUES(?,?)", (row["training_record_id"], projection))
            except _sqlite.IntegrityError:
                findings.append("DF473")
        if qa_ref is not None:
            for row in _rows(store, qa_ref):
                qa_counts += 1
                status = row.get("status")
                if status == "REJECT":
                    rejected_count += 1
                elif status == "SUSPICIOUS":
                    suspicious_count += 1
        for row in _rows(store, split_ref):
            if set(row) != {"split_assignment_id", "training_record_id", "source_record_id", "source_group_id", "split", "split_policy_id"}:
                findings.append("DF454")
                continue
            try:
                split_ids.execute("INSERT INTO splits VALUES(?,?,?,?)", (row["training_record_id"], row["source_record_id"], row["source_group_id"], row["split"]))
            except _sqlite.IntegrityError:
                findings.append("DF453")
        accepted_ids.commit()
        split_ids.commit()
        split_count = split_ids.execute("SELECT COUNT(*) FROM splits").fetchone()[0]
        if accepted_count != int(value["counts"].get("accepted", -1)) or split_count != accepted_count:
            findings.append("DF478")
        if qa_counts != int(value["counts"].get("candidate", qa_counts)):
            findings.append("DF478")
        if rejected_count != int(value["counts"].get("rejected", -1)) or suspicious_count != int(value["counts"].get("suspicious", -1)):
            findings.append("DF478")
        for split_name in ("train", "validation", "test"):
            export_ref = refs.get(f"exports.{split_name}")
            if export_ref is None:
                continue
            actual = 0
            with store.open(export_ref) as stream:
                for row in iter_jsonl(stream):
                    actual += 1
                    if set(row) != {"id", "input", "output", "source_group_id", "source_record_id"}:
                        findings.append("DF474")
                        continue
                    try:
                        accepted_ids.execute("INSERT INTO exported(id) VALUES(?)", (row["id"],))
                    except _sqlite.IntegrityError:
                        findings.append("DF473")
                    match = accepted_ids.execute("SELECT export_row FROM accepted WHERE id=?", (row["id"],)).fetchone()
                    assignment = split_ids.execute("SELECT split,source_id,source_group FROM splits WHERE id=?", (row["id"],)).fetchone()
                    if match is None:
                        findings.append("DF472")
                    elif digest_id("export-row", row) != match[0]:
                        findings.append("DF474")
                    if assignment is None or assignment[0] != split_name or assignment[1] != row["source_record_id"] or assignment[2] != row["source_group_id"]:
                        findings.append("DF471")
            if actual != int(value["exports"][split_name]["record_count"]):
                findings.append("DF478")
        for row in split_ids.execute(
            "SELECT source_group,COUNT(DISTINCT split) FROM splits GROUP BY source_group"
        ):
            if int(row[1]) > 1:
                findings.append("DF481")
        exported_count = accepted_ids.execute("SELECT COUNT(*) FROM exported").fetchone()[0]
        if exported_count != accepted_count:
            findings.append("DF478")
        for split_name in ("train", "validation", "test"):
            actual = split_ids.execute("SELECT COUNT(*) FROM splits WHERE split=?", (split_name,)).fetchone()[0]
            if actual != int(value["exports"][split_name]["record_count"]):
                findings.append("DF478")
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        findings.append("DF475")
    finally:
        accepted_ids.close()
        split_ids.close()
    return VerificationResult(
        not findings,
        tuple(dict.fromkeys(findings)),
        {"dataset_id": value["dataset_id"], "counts": value["counts"]},
    )


deep_verify = verify_dataset_manifest
