"""One atomic JSON snapshot per project, serialized across writers by a local file lock."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text
from .contracts import HASH_FIELDS, ClaimFidelityRecord, compute_spec_hash
from .fidelity_store import (
    checked_ref,
    fidelity_directory,
    fidelity_ref,
    load_claim_fidelity,
    receipt_matches,
    save_claim_fidelity,
)
from .loader import validate_snapshot
from .schema import validate_input_files, workspace_path
from .schema_v2 import (
    PROFILES,
    SCHEMA_VERSION_V2,
    check_id,
    valid_hash,
    validate_research_map_v2,
)

STORE_VERSION = "1.0"


class RevisionConflictError(ValueError):
    """The caller edited an older project snapshot."""


def _branch(project, key):
    if key not in project["branches"]:
        raise ValueError(f"Unknown branch: {key}")
    return project["branches"][key]


class ResearchMapStore:
    """Branch patches replace top-level parameters. The initial branch is 'main'."""

    def __init__(self, workspace_root):
        self.root = Path(workspace_root).resolve()

    def _path(self, project_id, suffix=".json"):
        if not isinstance(project_id, str) or not re.fullmatch(
            r"[\w-][\w.-]*", project_id
        ):
            raise ValueError("Invalid project ID")
        path = self.root / "research_map" / (project_id + suffix)
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError("Symlink in project path")
        return workspace_path(path, self.root)

    def _write(self, project):
        atomic_write_text(
            self._path(project["id"]),
            json.dumps(project, ensure_ascii=False, allow_nan=False, indent=2),
        )

    def create_project(self, rmap):
        rmap = validate_snapshot(rmap, self.root)
        params = (
            rmap.nodes[0].parameters
            if len(rmap.nodes) == 1
            else {node.id: node.parameters for node in rmap.nodes}
        )
        project = {
            "id": rmap.id,
            "store_version": rmap.schema_version,
            "revision": 1,
            "map": rmap.to_dict(),
            "branches": {
                "main": {
                    "id": "main",
                    "name": rmap.title,
                    "parent_branch_id": None,
                    "parameters_patch": {},
                    "parameters": params,
                }
            },
            "runs": [],
        }
        return self._insert(project)

    def _insert(self, project):
        pid = project["id"]
        with LocalFileLock(self._path(pid, ".lock"), timeout=10):
            if self._path(pid).exists():
                raise ValueError("Project already exists")
            self._write(project)
        return project

    def _read_snapshot(self, project_id):
        project = json.loads(self._path(project_id).read_text(encoding="utf-8"))
        if (
            not isinstance(project, dict)
            or project.get("store_version") not in (STORE_VERSION, SCHEMA_VERSION_V2)
            or project.get("id") != project_id
        ):
            raise ValueError("Unsupported store version or mismatched project ID")
        return project

    def load_project(self, project_id):
        project = self._read_snapshot(project_id)
        if project["store_version"] == SCHEMA_VERSION_V2:
            rmap = validate_research_map_v2(project.get("map"), self.root)
            if rmap.id != project_id:
                raise ValueError("Mismatched map ID")
            rmap.fidelity_refs = [
                checked_ref(self.root, rmap, ref) for ref in rmap.fidelity_refs
            ]
            project["map"] = rmap.to_dict()
        return project

    @contextmanager
    def _edit(self, project_id, expected_revision=None):
        with LocalFileLock(self._path(project_id, ".lock"), timeout=10):
            project = self.load_project(project_id)
            current = project["revision"]
            if expected_revision is not None and expected_revision != current:
                raise RevisionConflictError(
                    f"Expected revision {expected_revision}, found {current}"
                )
            yield project
            project["revision"] += 1
            self._write(project)

    def create_branch(
        self,
        project_id,
        parent_branch_id,
        branch_id,
        name,
        parameters_patch,
        expected_revision=None,
    ):
        with self._edit(project_id, expected_revision) as project:
            parent = _branch(project, parent_branch_id)
            if (
                not isinstance(branch_id, str)
                or not branch_id.strip()
                or branch_id in project["branches"]
            ):
                raise ValueError("Invalid or duplicate branch ID")
            if not isinstance(parameters_patch, dict):
                raise TypeError("Expected parameters_patch object")
            merged = parent["parameters"] | parameters_patch
            decisions = project.get("decisions")
            if isinstance(decisions, dict) and decisions:
                from .decisions import validate_decision_selection

                decision_selection = {
                    k: v for k, v in merged.items() if k in decisions
                }
                validate_decision_selection(
                    list(decisions.values()), decision_selection
                )
            project["branches"][branch_id] = {
                "id": branch_id,
                "name": name,
                "parent_branch_id": parent_branch_id,
                "parameters_patch": parameters_patch,
                "parameters": merged,
            }
        return project

    def diff_branches(self, project_id, branch_a, branch_b):
        project = self.load_project(project_id)
        a, b = (_branch(project, k)["parameters"] for k in (branch_a, branch_b))
        return {
            key: {
                side: params[key]
                for side, params in (("before", a), ("after", b))
                if key in params
            }
            for key in sorted(a.keys() | b.keys())
            if key not in a or key not in b or a[key] != b[key]
        }

    def record_run(self, project_id, branch_id, run_record, expected_revision=None):
        """Snapshot the declared input hashes for this run, defaulting to the map inputs."""
        with self._edit(project_id, expected_revision) as project:
            branch = _branch(project, branch_id)
            refs = validate_input_files(
                run_record.get("input_files", project["map"]["input_files"]), self.root
            )
            run_id = run_record.get("id", uuid4().hex)
            if any(r["id"] == run_id for r in project["runs"]):
                raise ValueError("Duplicate run ID")
            project["runs"].append(
                {
                    **run_record,
                    "id": run_id,
                    "branch_id": branch_id,
                    "project_revision": project["revision"],
                    "parameters": branch["parameters"],
                    "input_files": [asdict(ref) for ref in refs],
                    "stale": False,
                    "stale_reason": None,
                }
            )
        return project

    def check_staleness(self, project_id, workspace_root=None):
        """Keep original results and hashes. Once invalidated, runs remain marked."""
        root = self.root if workspace_root is None else Path(workspace_root).resolve()
        if root != self.root:
            raise ValueError("Expected the project workspace")
        hashes = {}
        with LocalFileLock(self._path(project_id, ".lock"), timeout=10):
            project = self.load_project(project_id)
            changed = False
            for run in project["runs"]:
                if run["stale"]:
                    continue
                for ref in run["input_files"]:
                    path = workspace_path(ref["path"], root)
                    if path not in hashes:
                        try:
                            with path.open("rb") as stream:
                                hashes[path] = file_digest(stream, "sha256").hexdigest()
                        except FileNotFoundError:
                            hashes[path] = None
                    if hashes[path] != ref["sha256"].lower():
                        why = (
                            "Input missing"
                            if hashes[path] is None
                            else "SHA-256 changed"
                        )
                        run.update(stale=True, stale_reason=f"{why}: {ref['path']}")
                        changed = True
                        break
            if changed:
                project["revision"] += 1
                self._write(project)
        return project

    def upgrade_project_to_v2(self, project_id, profile="algo.deterministic"):
        with LocalFileLock(self._path(project_id, ".lock"), timeout=10):
            project = self.load_project(project_id)
            if project["store_version"] == SCHEMA_VERSION_V2:
                return project
            if profile not in PROFILES:
                raise ValueError("Invalid profile")
            data = project["map"]
            findings = data.get("findings", {})
            pin = {
                k: findings[k]
                for k in ("raw_source_sha256", "extracted_text_sha256", "math_fidelity")
                if k in findings
            }
            data.update(
                schema_version=SCHEMA_VERSION_V2,
                profile=profile,
                source_pin=pin,
                invalidation={"source_hash": pin.get("raw_source_sha256", "")},
                fidelity_refs=[],
            )
            rmap = validate_research_map_v2(data, self.root)
            ids = [check_id(n.id) for n in rmap.nodes]
            folder = fidelity_directory(self.root, project_id)
            if any((folder / (cid + ".json")).exists() for cid in ids):
                raise ValueError("Refusing to overwrite existing claim evidence")
            backup = self._path(project_id, ".v1.backup.json")
            if (
                backup.exists()
                and json.loads(backup.read_bytes()).get("id") != project_id
            ):
                raise ValueError("Backup path belongs to another project")
            if not backup.exists():
                with backup.open("xb") as stream:
                    stream.write(self._path(project_id).read_bytes())
            folder.mkdir(exist_ok=True)
            project.update(
                store_version=SCHEMA_VERSION_V2,
                map=rmap.to_dict(),
                revision=project["revision"] + 1,
            )
            for cid in ids:
                record = ClaimFidelityRecord(
                    cid, profile, invalidation=rmap.invalidation
                )
                self._save_claim(project, record)
            self._write(project)
        return project

    def _claim(self, project, ref):
        record = load_claim_fidelity(
            self.root, project["id"], ref["claim_id"], ref["sha256"]
        )
        if record.profile != project["map"]["profile"]:
            raise ValueError("Profile mismatch")
        return record

    def _save_claim(self, project, record):
        pid = project["id"]
        digest = save_claim_fidelity(self.root, pid, record)
        ref = asdict(fidelity_ref(self.root, pid, record, digest))
        refs = project["map"]["fidelity_refs"]
        for existing in refs:
            if existing["claim_id"] == record.claim_id:
                existing.update(ref)
                return existing
        refs.append(ref)
        return ref

    @staticmethod
    def _refs(project, claim_ids=None):
        if project["store_version"] != SCHEMA_VERSION_V2:
            raise ValueError("Upgrade project to v2 first")
        refs = project["map"]["fidelity_refs"]
        if claim_ids is None:
            return refs
        if set(claim_ids) - {r["claim_id"] for r in refs}:
            raise ValueError("Unknown claim")
        return [r for r in refs if r["claim_id"] in claim_ids]

    def get_fidelity(self, project_id, claim_id=None):
        project = self.load_project(project_id)
        if claim_id is None:
            return {"fidelity_refs": self._refs(project)}
        ref = self._refs(project, [claim_id])[0]
        return {"record": self._claim(project, ref).to_dict(), "ref": ref}

    def put_fidelity(self, project_id, claim_id, payload):
        if (
            not isinstance(payload, dict)
            or payload.get("claim_id", claim_id) != claim_id
        ):
            raise ValueError("Invalid claim payload")
        with self._edit(project_id) as project:
            refs = self._refs(project)
            profile = project["map"]["profile"]
            record = ClaimFidelityRecord.from_dict(
                {"profile": profile, **payload, "claim_id": claim_id}
            )
            if record.profile != profile:
                raise ValueError("Profile mismatch")
            prior = next((r for r in refs if r["claim_id"] == claim_id), None)
            required = project["map"]["invalidation"].copy()
            if prior:
                old = self._claim(project, prior)
                required.update(
                    {k: v for k, v in vars(old.expected_hashes).items() if v}
                )
            for key, value in required.items():
                if value:
                    setattr(record.expected_hashes, key, value)
            if prior is None and not record.invalidation.source_hash:
                project_source_hash = project["map"]["invalidation"].get(
                    "source_hash", ""
                )
                if project_source_hash:
                    record.invalidation.source_hash = project_source_hash
            record.invalidation.spec_hash = compute_spec_hash(record)
            if not receipt_matches(self.root, project_id, record):
                record.broker_receipt = None
            ref = self._save_claim(project, record)
        return {"ref": ref, "record": record.to_dict()}

    def resolve_discrepancy(
        self, project_id, claim_id, discrepancy_id, resolution, rationale=""
    ):
        if resolution not in ("paper_literal", "repo_canonical"):
            raise ValueError("Invalid resolution")
        with self._edit(project_id) as project:
            record = self._claim(project, self._refs(project, [claim_id])[0])
            matches = [
                e for e in record.discrepancies.entries if e.id == discrepancy_id
            ]
            if len(matches) != 1:
                raise ValueError("Unknown or ambiguous discrepancy")
            matches[0].resolution = resolution
            matches[0].rationale = rationale
            record.invalidation.spec_hash = compute_spec_hash(record)
            record.broker_receipt = None
            ref = self._save_claim(project, record)
        return {"ref": ref, "record": record.to_dict()}

    def invalidate_claims(
        self,
        project_id,
        changed_level: str,
        new_hash: str,
        claim_ids: list[str] | None = None,
    ):
        if changed_level not in HASH_FIELDS or not valid_hash(new_hash):
            raise ValueError("Invalid level or SHA-256")
        key = HASH_FIELDS[changed_level]
        with self._edit(project_id) as project:
            refs = self._refs(project, claim_ids)
            if claim_ids is None:
                project["map"]["invalidation"][key] = new_hash
            for ref in refs:
                record = self._claim(project, ref)
                setattr(record.expected_hashes, key, new_hash)
                record.broker_receipt = None
                self._save_claim(project, record)
                ref.update(
                    ui_state="STALE_OR_FAILED", reason_code="stale_" + changed_level
                )
        return project
