from __future__ import annotations

import hashlib
import tempfile
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.datasets.common import (
    canonical_bytes,
    close_temp,
    digest_id,
    iter_jsonl,
    validate_artifact,
)
from dataforge_workbench.datasets.models import (
    AcceptedTrainingRecord,
    QAResultArtifact,
    TrainingCandidateArtifact,
    TrainingRecordArtifact,
)
from dataforge_workbench.datasets.wire import (
    accepted_from_dict,
    candidate_dict,
    candidate_from_dict,
    qa_from_dict,
)
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.review import (
    ReviewAction,
    ReviewDecision,
    ReviewItem,
    compute_review_id,
)
from dataforge_workbench.state.repository import SQLiteStateRepository, StateError
from dataforge_workbench.state.review import (
    RegistrationBinding,
    ReviewRepository,
    StoredReviewItem,
)

from .manual import DecisionImport, ManualFileReviewAdapter
from .models import (
    DECISION_EVIDENCE_SCHEMA,
    PACKAGE_SCHEMA,
    REVIEW_CONTRACT_VERSION,
    ReplacementCandidateArtifact,
    ReviewPackage,
    ReviewSelectionArtifact,
)
from .replacement import repair_policy_id, replacement_lineage_hash
from .wire import (
    decision_id,
    evidence_dict,
    evidence_from_dict,
    qa_identity,
    selection_from_dict,
)


class _PackageIndex:
    """Bounded package membership index backed by a temporary spool and SQLite."""

    def __init__(self, connection: Any, spool: Any, manifest: dict[str, Any], count: int) -> None:
        self.connection = connection
        self.spool = spool
        self.manifest = manifest
        self.count = count

    def item(self, ordinal: int) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT offset, length FROM package_items WHERE ordinal = ?", (ordinal,)
        ).fetchone()
        if row is None:
            return None
        self.spool.seek(row[0])
        raw = self.spool.read(row[1])
        try:
            return next(iter_jsonl((raw,)))
        except (StopIteration, ValueError) as exc:
            raise ValueError("DF441 review package row is invalid") from exc

    def ordered_items(self) -> Iterator[dict[str, Any]]:
        for ordinal, in self.connection.execute("SELECT ordinal FROM package_items ORDER BY ordinal"):
            item = self.item(ordinal)
            if item is None:
                raise ValueError("DF441 review package ordinal is missing")
            yield item


class _ArtifactRowIndex:
    """Transient key-to-spool-offset index; SQLite never stores payload."""

    def __init__(self, connection: Any, spool: Any, parser: Any, count: int) -> None:
        self.connection = connection
        self.spool = spool
        self.parser = parser
        self.count = count

    def first_key(self) -> str | None:
        row = self.connection.execute("SELECT row_key FROM artifact_rows ORDER BY rowid LIMIT 1").fetchone()
        return None if row is None else row[0]

    def get(self, key: str) -> Any | None:
        row = self.connection.execute(
            "SELECT offset, length FROM artifact_rows WHERE row_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        self.spool.seek(row[0])
        raw = self.spool.read(row[1])
        try:
            value = next(iter_jsonl((raw,)))
        except (StopIteration, ValueError) as exc:
            raise ValueError("DF431 transient Artifact row is invalid") from exc
        return self.parser(value)

    def ordered(self) -> Iterator[Any]:
        for row in self.connection.execute("SELECT offset,length FROM artifact_rows ORDER BY rowid"):
            self.spool.seek(row[0])
            raw = self.spool.read(row[1])
            try:
                value = next(iter_jsonl((raw,)))
            except (StopIteration, ValueError) as exc:
                raise ValueError("DF431 transient Artifact row is invalid") from exc
            yield self.parser(value)


class _DecisionSpool:
    def __init__(self, connection: Any, spool: Any, package_index: _PackageIndex, repository: ReviewRepository) -> None:
        self.connection = connection
        self.spool = spool
        self.package_index = package_index
        self.repository = repository

    def imports(self) -> Iterator[DecisionImport]:
        for row in self.connection.execute("SELECT offset,length FROM decision_rows ORDER BY ordinal"):
            self.spool.seek(row[0])
            raw = self.spool.read(row[1])
            try:
                wire = next(iter_jsonl((raw,)))
                wire["action"] = ReviewAction(wire["action"])
                package_item = self.package_index.item(wire["package_ordinal"])
            except (StopIteration, TypeError, ValueError, KeyError) as exc:
                raise ValueError("DF442 decision spool is invalid") from exc
            if package_item is None or package_item["review_id"] != wire["review_id"] or package_item["expected_version"] != wire["expected_version"]:
                raise ValueError("DF443 decision item is unknown or stale")
            stored = self.repository.get_item(wire["review_id"])
            evidence_id = decision_id(
                review_id=stored.review_id,
                candidate_id=stored.candidate_id,
                qa_result_id=package_item["evidence"]["qa_result_id"],
                expected_item_version=wire["expected_version"],
                action=wire["action"],
                edit_value=wire["edit_value"],
                reason_codes=tuple(wire["reason_codes"]),
            )
            yield DecisionImport(stored=stored, package_item=package_item, row=wire, decision_id=evidence_id)


@contextmanager
def _package_index(store: ArtifactStore, ref: ArtifactRef) -> Iterator[_PackageIndex]:
    """Read and index a package once; never trust an in-memory DTO copy."""

    from dataforge_workbench.state._transient_sqlite import transient_sqlite

    with tempfile.TemporaryFile() as spool, transient_sqlite() as connection:
            connection.execute(
                "CREATE TABLE package_items(ordinal INTEGER PRIMARY KEY, offset INTEGER NOT NULL, length INTEGER NOT NULL, review_id TEXT NOT NULL)"
            )
            with store.open(ref) as stream:
                raw_manifest = next(iter(stream), None)
                if raw_manifest is None:
                    raise ValueError("DF441 review package is empty")
                try:
                    manifest = next(iter_jsonl((raw_manifest,)))
                except (StopIteration, ValueError) as exc:
                    raise ValueError("DF441 review package manifest is invalid") from exc
                required = {
                    "type", "schema", "package_id", "selection_artifact_hash",
                    "candidate_artifact_hash", "qa_artifact_hash", "item_count",
                }
                if (
                    set(manifest) != required
                    or manifest["type"] != "manifest"
                    or manifest["schema"] != "dataforge.review-package.ndjson@1"
                    or not isinstance(manifest["item_count"], int)
                    or manifest["item_count"] < 0
                ):
                    raise ValueError("DF441 review package manifest is invalid")
                semantic = _package_hasher(
                    selection_hash=manifest["selection_artifact_hash"],
                    candidate_hash=manifest["candidate_artifact_hash"],
                    qa_hash=manifest["qa_artifact_hash"],
                )
                count = 0
                for raw in stream:
                    offset = spool.tell()
                    try:
                        item = next(iter_jsonl((raw,)))
                    except (StopIteration, ValueError) as exc:
                        raise ValueError("DF441 review package row is invalid") from exc
                    if item.get("type") != "item" or not isinstance(item.get("package_ordinal"), int) or not isinstance(item.get("review_id"), str):
                        raise ValueError("DF441 review package row is invalid")
                    semantic.add({key: item[key] for key in ("package_ordinal", "review_id", "expected_version", "state")})
                    spool.write(raw)
                    connection.execute(
                        "INSERT INTO package_items(ordinal,offset,length,review_id) VALUES(?,?,?,?)",
                        (item["package_ordinal"], offset, len(raw), item["review_id"]),
                    )
                    count += 1
                if count != manifest["item_count"]:
                    raise ValueError("DF441 review package count is invalid")
                expected_package_id = "review-package:sha256:" + semantic.hexdigest()
                if manifest["package_id"] != expected_package_id:
                    raise ValueError("DF441 review package identity is invalid")
                spool.flush()
            spool.seek(0)
            yield _PackageIndex(connection, spool, manifest, count)


@contextmanager
def _artifact_row_index(store: ArtifactStore, ref: ArtifactRef, parser: Any) -> Iterator[_ArtifactRowIndex]:
    from dataforge_workbench.state._transient_sqlite import transient_sqlite

    with tempfile.TemporaryFile() as spool, transient_sqlite() as connection:
        connection.execute(
            "CREATE TABLE artifact_rows(row_key TEXT PRIMARY KEY, offset INTEGER NOT NULL, length INTEGER NOT NULL)"
        )
        count = 0
        with store.open(ref) as stream:
            for raw in stream:
                offset = spool.tell()
                try:
                    value = next(iter_jsonl((raw,)))
                    parsed = parser(value)
                    key = parsed.candidate_id
                except (StopIteration, TypeError, ValueError, KeyError) as exc:
                    raise ValueError("DF431 Artifact row is invalid") from exc
                spool.write(raw)
                try:
                    connection.execute(
                        "INSERT INTO artifact_rows(row_key,offset,length) VALUES(?,?,?)",
                        (key, offset, len(raw)),
                    )
                except Exception as exc:
                    raise ValueError("DF431 duplicate Artifact row") from exc
                count += 1
        spool.flush()
        spool.seek(0)
        yield _ArtifactRowIndex(connection, spool, parser, count)


@contextmanager
def _decision_spool(
    payload: bytes,
    manual: ManualFileReviewAdapter,
    package_index: _PackageIndex,
    repository: ReviewRepository,
) -> Iterator[_DecisionSpool]:
    from dataforge_workbench.state._transient_sqlite import transient_sqlite

    with tempfile.TemporaryFile() as spool, transient_sqlite() as connection:
        connection.execute("CREATE TABLE decision_rows(ordinal INTEGER PRIMARY KEY, offset INTEGER NOT NULL, length INTEGER NOT NULL)")
        package_id: str | None = None
        for ordinal, (package_id, row) in enumerate(manual.iter_decision_file(payload)):
            package_item = package_index.item(row["package_ordinal"])
            if package_item is None or package_item["review_id"] != row["review_id"] or package_item["expected_version"] != row["expected_version"]:
                raise ValueError("DF443 decision item is unknown or stale")
            wire = dict(row)
            wire["action"] = row["action"].value
            raw = canonical_bytes(wire) + b"\n"
            offset = spool.tell()
            spool.write(raw)
            connection.execute("INSERT INTO decision_rows(ordinal,offset,length) VALUES(?,?,?)", (ordinal, offset, len(raw)))
        if package_id is None:
            package_id = package_index.manifest["package_id"]
        if package_id != package_index.manifest["package_id"]:
            raise ValueError("DF442 decision package mismatch")
        spool.flush()
        spool.seek(0)
        yield _DecisionSpool(connection, spool, package_index, repository)


class ReviewCoordinator:
    """Execution-owned orchestration around review Artifacts and control state."""

    def __init__(self, state: SQLiteStateRepository, store: ArtifactStore, repository: ReviewRepository | None = None) -> None:
        self.state = state
        self.store = store
        self.repository = repository or ReviewRepository(state)
        self.manual = ManualFileReviewAdapter(store)

    def load_package(self, artifact_id: str) -> ReviewPackage:
        """Load a physically verified ReviewPackage by its indexed Artifact ID."""

        try:
            artifact = self.state.get_artifact(artifact_id)
        except StateError as exc:
            raise ValueError("DF441 review package Artifact is not indexed") from exc
        ref = ArtifactRef(artifact_id, artifact.content_hash)
        self._verify_artifact(artifact, ref, PACKAGE_SCHEMA, "DF441")
        with _package_index(self.store, ref) as package_index:
            manifest = package_index.manifest
            return ReviewPackage(
                artifact=artifact,
                ref=ref,
                package_id=manifest["package_id"],
                item_count=package_index.count,
                selection_artifact_hash=manifest["selection_artifact_hash"],
                candidate_artifact_hash=manifest["candidate_artifact_hash"],
                qa_artifact_hash=manifest["qa_artifact_hash"],
            )

    def iter_package_items(self, package: ReviewPackage) -> Iterator[dict[str, Any]]:
        """Stream rows from the verified immutable package, never from DTO copies."""

        self._verify_artifact(package.artifact, package.ref, PACKAGE_SCHEMA, "DF441")
        with _package_index(self.store, package.ref) as package_index:
            manifest = package_index.manifest
            if (
                manifest["package_id"] != package.package_id
                or manifest["selection_artifact_hash"] != package.selection_artifact_hash
                or manifest["candidate_artifact_hash"] != package.candidate_artifact_hash
                or manifest["qa_artifact_hash"] != package.qa_artifact_hash
                or package.item_count != package_index.count
            ):
                raise ValueError("DF441 review package reference is invalid")
            yield from package_index.ordered_items()

    def register_selection(
        self,
        selection: ReviewSelectionArtifact,
        candidates: TrainingCandidateArtifact,
        qa_results: QAResultArtifact,
    ) -> tuple[StoredReviewItem, ...]:
        self._verify_artifact(selection.artifact, selection.ref, "dataforge.review-selection.ndjson", "DF428")
        self._verify_artifact(candidates.artifact, candidates.ref, "dataforge.training-candidate.ndjson", "DF428")
        self._verify_artifact(qa_results.artifact, qa_results.ref, "dataforge.qa-result.ndjson", "DF428")
        self._ensure_indexed((selection.artifact, candidates.artifact, qa_results.artifact))
        candidate_parser = _candidate_parser_for_artifact(candidates.artifact, "DF428")
        with (
            _artifact_row_index(self.store, candidates.ref, candidate_parser) as candidate_rows,
            _artifact_row_index(self.store, qa_results.ref, _parse_qa) as qa_rows,
        ):
            def bindings() -> Iterator[RegistrationBinding]:
                for raw in self._rows(selection.ref):
                    row = selection_from_dict(raw)
                    candidate = candidate_rows.get(row.candidate_id)
                    qa = qa_rows.get(row.candidate_id)
                    if candidate is None or qa is None or qa.qa_result_id != row.qa_result_id:
                        raise ValueError("DF429 review selection join mismatch")
                    evidence = {
                        "qa_result_id": qa.qa_result_id,
                        "qa_policy_id": qa.qa_policy_id,
                        "qa_status": qa.status,
                        "findings": [{"validator_id": f.validator_id, "severity": f.severity, "detail_code": f.detail_code} for f in qa.findings],
                        "selection_id": row.selection_id,
                        "selection_policy_id": row.selection_policy_id,
                    }
                    review_id = compute_review_id(
                        review_contract_version=REVIEW_CONTRACT_VERSION,
                        subject_id=candidate.candidate_id,
                        field="candidate",
                        original_value=candidate_dict(candidate),
                        proposed_value=candidate_dict(candidate),
                        evidence=evidence,
                    )
                    yield RegistrationBinding(
                        review_id=review_id,
                        selection_id=row.selection_id,
                        candidate_id=candidate.candidate_id,
                        candidate_artifact_id=candidates.artifact.artifact_id,
                        candidate_artifact_hash=candidates.ref.content_hash,
                        qa_result_id=qa.qa_result_id,
                        qa_artifact_id=qa_results.artifact.artifact_id,
                        qa_artifact_hash=qa_results.ref.content_hash,
                        selection_artifact_id=selection.artifact.artifact_id,
                        selection_artifact_hash=selection.ref.content_hash,
                        qa_status=row.qa_status,
                    )
            return self.repository.register_items(bindings())

    def claim(self, review_id: str, *, expected_version: int, actor_ref: str):
        return self.repository.claim(review_id, expected_version=expected_version, actor_ref=actor_ref)

    def release(self, review_id: str, *, expected_version: int, actor_ref: str | None = None):
        return self.repository.release(review_id, expected_version=expected_version, actor_ref=actor_ref)

    def cancel(self, review_id: str, *, expected_state: str, expected_version: int, reason_code: str | None = None, actor_ref: str | None = None):
        return self.repository.cancel(review_id, expected_state=expected_state, expected_version=expected_version, reason_code=reason_code, actor_ref=actor_ref)

    def invalidate(self, review_id: str, *, expected_state: str, expected_version: int, reason_code: str | None = None, actor_ref: str | None = None):
        return self.repository.invalidate(review_id, expected_state=expected_state, expected_version=expected_version, reason_code=reason_code, actor_ref=actor_ref)

    def review_item(self, stored: StoredReviewItem, candidate: Any, qa_result: Any, selection: Any) -> ReviewItem:
        evidence = {
            "qa_result_id": qa_result.qa_result_id,
            "qa_policy_id": qa_result.qa_policy_id,
            "qa_status": qa_result.status,
            "findings": [{"validator_id": f.validator_id, "severity": f.severity, "detail_code": f.detail_code} for f in qa_result.findings],
            "selection_id": selection.selection_id,
            "selection_policy_id": selection.selection_policy_id,
        }
        return ReviewItem(
            review_id=stored.review_id,
            subject_id=candidate.candidate_id,
            field="candidate",
            original_value=candidate_dict(candidate),
            proposed_value=candidate_dict(candidate),
            evidence=evidence,
            metadata={"qa_result_id": qa_result.qa_result_id, "selection_id": selection.selection_id},
            provenance={"candidate_artifact_id": stored.candidate_artifact_id, "qa_artifact_id": stored.qa_artifact_id, "selection_artifact_id": stored.selection_artifact_id},
        )

    def export_package(
        self,
        selection: ReviewSelectionArtifact,
        candidates: TrainingCandidateArtifact,
        qa_results: QAResultArtifact,
        *,
        include_claimed: bool = True,
    ) -> ReviewPackage:
        stored = self.register_selection(selection, candidates, qa_results)
        item_count = 0
        with tempfile.TemporaryFile() as item_spool:
            semantic = _package_hasher(
                selection_hash=selection.ref.content_hash,
                candidate_hash=candidates.ref.content_hash,
                qa_hash=qa_results.ref.content_hash,
            )
            with (
                _artifact_row_index(
                    self.store,
                    candidates.ref,
                    _candidate_parser_for_artifact(candidates.artifact, "DF428"),
                ) as candidate_rows,
                _artifact_row_index(self.store, qa_results.ref, _parse_qa) as qa_rows,
                _artifact_row_index(self.store, selection.ref, _parse_selection) as selections,
            ):
                for ordinal, item in enumerate(stored):
                    if item.state not in {"OPEN", "CLAIMED"}:
                        raise ValueError("DF441 terminal review item is not exportable")
                    if item.state == "OPEN" or (include_claimed and item.state == "CLAIMED"):
                        candidate = candidate_rows.get(item.candidate_id)
                        qa = qa_rows.get(item.candidate_id)
                        sel = selections.get(item.candidate_id)
                        if candidate is None or qa is None or sel is None:
                            raise ValueError("DF441 review package join mismatch")
                        row = {
                            "type": "item", "package_ordinal": ordinal, "review_id": item.review_id,
                            "expected_version": item.version, "state": item.state,
                            "subject_id": candidate.candidate_id, "field": "candidate",
                            "original_value": candidate_dict(candidate), "proposed_value": candidate_dict(candidate),
                            "evidence": {"qa_result_id": qa.qa_result_id, "qa_policy_id": qa.qa_policy_id, "qa_status": qa.status, "findings": [{"validator_id": f.validator_id, "severity": f.severity, "detail_code": f.detail_code} for f in qa.findings], "selection_id": sel.selection_id, "selection_policy_id": sel.selection_policy_id},
                        }
                        item_spool.write(canonical_bytes(row) + b"\n")
                        semantic.add({key: row[key] for key in ("package_ordinal", "review_id", "expected_version", "state")})
                        item_count += 1
            package_id = "review-package:sha256:" + semantic.hexdigest()
            manifest = {"type": "manifest", "schema": "dataforge.review-package.ndjson@1", "package_id": package_id, "selection_artifact_hash": selection.ref.content_hash, "candidate_artifact_hash": candidates.ref.content_hash, "qa_artifact_hash": qa_results.ref.content_hash, "item_count": item_count}
            item_spool.seek(0)
            artifact, ref = self._publish_stream(
                lambda temp: self._write_package(temp, manifest, item_spool),
                schema_id=PACKAGE_SCHEMA,
                producer="review-package",
            )
        self.state.register_artifact(artifact)
        return ReviewPackage(artifact, ref, package_id, item_count, selection.ref.content_hash, candidates.ref.content_hash, qa_results.ref.content_hash, ())

    def import_decision_file(
        self,
        package: ReviewPackage,
        payload: bytes,
        *,
        reviewer_ref: str | None = None,
    ) -> tuple[ReviewDecision, ...]:
        self._verify_artifact(package.artifact, package.ref, PACKAGE_SCHEMA, "DF441")
        with _package_index(self.store, package.ref) as package_index:
            manifest = package_index.manifest
            if manifest["package_id"] != package.package_id:
                raise ValueError("DF442 decision package mismatch")
            if manifest["selection_artifact_hash"] != package.selection_artifact_hash or manifest["candidate_artifact_hash"] != package.candidate_artifact_hash or manifest["qa_artifact_hash"] != package.qa_artifact_hash:
                raise ValueError("DF441 review package provenance is invalid")
            with _decision_spool(payload, self.manual, package_index, self.repository) as decisions:
                evidence_artifact, evidence_ref = self._publish_lines(
                    (evidence_dict(item.to_evidence()) for item in decisions.imports()),
                    schema_id=DECISION_EVIDENCE_SCHEMA,
                    producer="review-decision-evidence",
                )
                evidence_binding = ArtifactRef(evidence_artifact.artifact_id, evidence_ref.content_hash)
                original_actor_refs: dict[str, str | None] = {}

                def requests() -> Iterator[dict[str, Any]]:
                    for ordinal, item in enumerate(decisions.imports()):
                        evidence = item.to_evidence()
                        try:
                            original_actor_refs[item.decision_id] = self.repository.decision(item.decision_id).actor_ref
                        except Exception as exc:
                            if getattr(exc, "diagnostic_code", None) != "DF438":
                                raise
                        yield {
                            "review_id": item.stored.review_id,
                            "decision_id": item.decision_id,
                            "candidate_id": item.stored.candidate_id,
                            "qa_result_id": evidence.qa_result_id,
                            "expected_item_version": evidence.expected_item_version,
                            "action": evidence.action.value,
                            "semantic_hash": evidence.decision_id,
                            "edit_value_hash": (hashlib.sha256(canonical_bytes(evidence.edit_value)).hexdigest() if evidence.edit_value is not None else None),
                            "reason_codes": evidence.reason_codes,
                            "decision_evidence_artifact": evidence_artifact,
                            "decision_evidence_ref": evidence_binding,
                            "decision_ordinal": ordinal,
                            "review_package_id": package.package_id,
                            "review_package_artifact": package.artifact,
                            "actor_ref": reviewer_ref if reviewer_ref is not None else item.row.get("reviewer_ref"),
                        }

                updated_items = self.repository.accept_decisions(requests())
                results: list[ReviewDecision] = []
                for item, updated in zip(decisions.imports(), updated_items, strict=True):
                    evidence = item.to_evidence()
                    actor_ref = original_actor_refs.get(item.decision_id, reviewer_ref if reviewer_ref is not None else item.row.get("reviewer_ref"))
                    candidate_artifact = self.state.get_artifact(
                        item.stored.candidate_artifact_id
                    )
                    candidate_ref = ArtifactRef(
                        item.stored.candidate_artifact_id,
                        item.stored.candidate_artifact_hash,
                    )
                    self._verify_artifact(
                        candidate_artifact,
                        candidate_ref,
                        "dataforge.training-candidate.ndjson",
                        "DF442",
                    )
                    candidate = _candidate_parser_for_artifact(
                        candidate_artifact, "DF442"
                    )(item.package_item["original_value"])
                    reviewed = candidate_dict(candidate)
                    if evidence.action is ReviewAction.EDIT:
                        reviewed = dict(reviewed)
                        reviewed["input"] = evidence.edit_value["input"]
                        reviewed["target"] = evidence.edit_value["target"]
                    elif evidence.action is ReviewAction.REJECT:
                        reviewed = None
                    results.append(ReviewDecision(updated.review_id, updated.candidate_id, evidence.action, candidate_dict(candidate), candidate_dict(candidate), reviewed, actor_ref, {"adapter": "manual-file", "review_contract_version": REVIEW_CONTRACT_VERSION}))
                return tuple(results)

    def _rows(self, ref: ArtifactRef):
        with self.store.open(ref) as stream:
            yield from iter_jsonl(stream)

    def _verify_artifact(self, artifact: Artifact, ref: ArtifactRef, schema_id: str, code: str) -> None:
        """Verify physical bytes and the immutable schema before any DB binding."""

        try:
            validate_artifact(self.store, artifact, ref, code)
            allowed_versions = (
                {"1", "2"}
                if schema_id
                in {
                    "dataforge.training-candidate.ndjson",
                    "dataforge.training-record.ndjson",
                }
                else {"1"}
            )
            if artifact.schema_id != schema_id or artifact.schema_version not in allowed_versions:
                raise ValueError(code)
            if artifact.media_type != "application/x-ndjson":
                raise ValueError(code)
        except (OSError, ValueError) as exc:
            raise ValueError(code) from exc

    def link_replacement(
        self,
        review_id: str,
        replacement: ReplacementCandidateArtifact,
        *,
        expected_version: int,
        decision_id: str,
        replacement_candidate_id: str | None = None,
        actor_ref: str | None = None,
    ) -> StoredReviewItem:
        """Validate an EDIT replacement at the Artifact-aware boundary."""

        self._verify_artifact(replacement.artifact, replacement.ref, "dataforge.training-candidate.ndjson", "DF445")
        self._ensure_indexed((replacement.artifact,))
        stored = self.repository.get_item(review_id)
        decision = self.repository.decision(decision_id)
        if decision.review_id != review_id or decision.action != "EDIT" or decision.candidate_id != stored.candidate_id:
            raise ValueError("DF446 replacement is not bound to an accepted EDIT")
        if stored.decision_id != decision_id or stored.qa_result_id != decision.qa_result_id:
            raise ValueError("DF446 replacement decision relation is invalid")
        evidence_artifact = self.state.get_artifact(decision.decision_evidence_artifact_id)
        evidence_ref = ArtifactRef(decision.decision_evidence_artifact_id, decision.decision_evidence_artifact_hash)
        self._verify_artifact(evidence_artifact, evidence_ref, DECISION_EVIDENCE_SCHEMA, "DF446")
        matched_evidence = None
        try:
            with self.store.open(evidence_ref) as stream:
                for raw in iter_jsonl(stream):
                    evidence = evidence_from_dict(raw)
                    if evidence.decision_id != decision_id:
                        continue
                    if matched_evidence is not None:
                        raise ValueError("DF446 duplicate DecisionEvidence row")
                    matched_evidence = evidence
        except (OSError, TypeError, ValueError, KeyError) as exc:
            raise ValueError("DF446 replacement DecisionEvidence is invalid") from exc
        if matched_evidence is None:
            raise ValueError("DF446 replacement DecisionEvidence is missing")
        expected_edit_hash = hashlib.sha256(canonical_bytes(matched_evidence.edit_value)).hexdigest()
        if (
            matched_evidence.review_id != decision.review_id
            or matched_evidence.candidate_id != decision.candidate_id
            or matched_evidence.qa_result_id != decision.qa_result_id
            or matched_evidence.expected_item_version != decision.expected_item_version
            or matched_evidence.action is not ReviewAction.EDIT
            or decision.semantic_hash != decision_id
            or decision.edit_value_hash != expected_edit_hash
            or decision.reason_codes != matched_evidence.reason_codes
        ):
            raise ValueError("DF446 replacement DecisionEvidence relation is invalid")

        try:
            original_candidate_artifact = self.state.get_artifact(stored.candidate_artifact_id)
            original_qa_artifact = self.state.get_artifact(stored.qa_artifact_id)
        except StateError as exc:
            raise ValueError("DF446 original review Artifact is missing") from exc
        original_candidate_ref = ArtifactRef(stored.candidate_artifact_id, stored.candidate_artifact_hash)
        original_qa_ref = ArtifactRef(stored.qa_artifact_id, stored.qa_artifact_hash)
        self._verify_artifact(original_candidate_artifact, original_candidate_ref, "dataforge.training-candidate.ndjson", "DF446")
        self._verify_artifact(original_qa_artifact, original_qa_ref, "dataforge.qa-result.ndjson", "DF446")
        original_candidate_parser = _candidate_parser_for_artifact(
            original_candidate_artifact, "DF446"
        )
        replacement_parser = _candidate_parser_for_artifact(replacement.artifact, "DF446")
        if original_candidate_artifact.schema_version != replacement.artifact.schema_version:
            raise ValueError("DF446 replacement Candidate version differs")
        try:
            with (
                _artifact_row_index(self.store, original_candidate_ref, original_candidate_parser) as candidate_index,
                _artifact_row_index(self.store, original_qa_ref, _parse_qa) as qa_index,
            ):
                original_candidate = candidate_index.get(stored.candidate_id)
                original_qa = qa_index.get(stored.candidate_id)
        except (OSError, TypeError, ValueError, KeyError) as exc:
            raise ValueError("DF446 original review Artifact row is invalid") from exc
        if (
            original_candidate is None
            or original_qa is None
            or original_qa.candidate_id != original_candidate.candidate_id
            or original_qa.qa_result_id != stored.qa_result_id
        ):
            raise ValueError("DF446 original review Artifact relation is invalid")
        provenance = replacement.artifact.provenance
        if (
            provenance.get("original_candidate_artifact_id") != stored.candidate_artifact_id
            or provenance.get("original_candidate_artifact_hash") != stored.candidate_artifact_hash
            or provenance.get("original_qa_artifact_id") != stored.qa_artifact_id
            or provenance.get("original_qa_artifact_hash") != stored.qa_artifact_hash
            or provenance.get("review_decision_evidence_artifact_id") != decision.decision_evidence_artifact_id
            or provenance.get("review_decision_evidence_artifact_hash") != decision.decision_evidence_artifact_hash
            or provenance.get("repair_policy_id") != repair_policy_id()
        ):
            raise ValueError("DF446 replacement lineage is invalid")
        from dataforge_workbench.state._transient_sqlite import transient_sqlite

        current_replacement_candidate = None
        current_evidence = None
        with (
            _artifact_row_index(self.store, original_candidate_ref, original_candidate_parser) as candidate_index,
            _artifact_row_index(self.store, original_qa_ref, _parse_qa) as qa_index,
            _artifact_row_index(self.store, replacement.ref, replacement_parser) as replacement_index,
            tempfile.TemporaryFile() as expected_spool,
            transient_sqlite() as expected_index,
        ):
            expected_index.execute(
                "CREATE TABLE expected_rows(ordinal INTEGER PRIMARY KEY, candidate_id TEXT UNIQUE NOT NULL, review_id TEXT NOT NULL, decision_id TEXT UNIQUE NOT NULL, original_candidate_id TEXT NOT NULL, original_qa_result_id TEXT NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL)"
            )
            expected_count = 0
            try:
                with self.store.open(evidence_ref) as stream:
                    for raw in iter_jsonl(stream):
                        evidence = evidence_from_dict(raw)
                        if evidence.decision_id == decision_id:
                            if current_evidence is not None:
                                raise ValueError("DF446 duplicate DecisionEvidence row")
                            current_evidence = evidence
                        related_item = self.repository.get_item(evidence.review_id)
                        related_decision = self.repository.decision(evidence.decision_id)
                        expected_edit_hash = (
                            None
                            if evidence.edit_value is None
                            else hashlib.sha256(canonical_bytes(evidence.edit_value)).hexdigest()
                        )
                        if (
                            related_item.candidate_artifact_id != stored.candidate_artifact_id
                            or related_item.candidate_artifact_hash != stored.candidate_artifact_hash
                            or related_item.qa_artifact_id != stored.qa_artifact_id
                            or related_item.qa_artifact_hash != stored.qa_artifact_hash
                            or related_item.decision_id != evidence.decision_id
                            or related_item.qa_result_id != evidence.qa_result_id
                            or related_decision.review_id != evidence.review_id
                            or related_decision.candidate_id != evidence.candidate_id
                            or related_decision.action != evidence.action.value
                            or related_decision.semantic_hash != evidence.decision_id
                            or related_decision.expected_item_version != evidence.expected_item_version
                            or related_decision.reason_codes != evidence.reason_codes
                            or related_decision.edit_value_hash != expected_edit_hash
                        ):
                            raise ValueError("DF446 replacement DecisionEvidence relation is invalid")
                        if evidence.action is not ReviewAction.EDIT:
                            continue
                        if evidence.edit_value is None:
                            raise ValueError("DF446 replacement edit is missing")
                        candidate = candidate_index.get(evidence.candidate_id)
                        qa = qa_index.get(evidence.candidate_id)
                        if (
                            candidate is None
                            or qa is None
                            or qa.qa_result_id != evidence.qa_result_id
                            or qa.candidate_id != candidate.candidate_id
                        ):
                            raise ValueError("DF446 original review Artifact relation is invalid")
                        expected_row = candidate_dict(candidate)
                        expected_row["input"] = evidence.edit_value["input"]
                        expected_row["target"] = evidence.edit_value["target"]
                        if original_candidate_artifact.schema_version == "2":
                            expected_row["lineage"]["source_pair_target_origin"] = "human_edited"
                            expected_row["lineage"]["source_pair_edit_decision_id"] = evidence.decision_id
                            identity = {
                                "schema": "dataforge.training-candidate.v2",
                                "mode": expected_row["mode"],
                                "source_record_id": expected_row["source_record_id"],
                                "source_asset_id": expected_row["source_asset_id"],
                                "source_group_id": expected_row["source_group_id"],
                                "input": expected_row["input"],
                                "target": expected_row["target"],
                                "teacher_request_id": expected_row["teacher_request_id"],
                                "source_pair_evidence_id": expected_row["lineage"]["source_pair_evidence_id"],
                                "source_pair_target_origin": "human_edited",
                                "source_pair_edit_decision_id": evidence.decision_id,
                            }
                        else:
                            identity = {
                                "schema": "dataforge.training-candidate.v1",
                                "mode": expected_row["mode"],
                                "source_record_id": expected_row["source_record_id"],
                                "source_asset_id": expected_row["source_asset_id"],
                                "source_group_id": expected_row["source_group_id"],
                                "input": expected_row["input"],
                                "target": expected_row["target"],
                                "teacher_request_id": expected_row["teacher_request_id"],
                            }
                        expected_row["candidate_id"] = digest_id(
                            "training-candidate", identity
                        )
                        try:
                            expected_candidate = original_candidate_parser(expected_row)
                        except (TypeError, ValueError, KeyError) as exc:
                            raise ValueError("DF446 replacement candidate identity is invalid") from exc
                        if expected_candidate.candidate_id == candidate.candidate_id:
                            raise ValueError("DF446 replacement candidate identity is unchanged")
                        expected_raw = canonical_bytes(candidate_dict(expected_candidate)) + b"\n"
                        expected_offset = expected_spool.tell()
                        expected_spool.write(expected_raw)
                        try:
                            expected_index.execute(
                                "INSERT INTO expected_rows(ordinal,candidate_id,review_id,decision_id,original_candidate_id,original_qa_result_id,offset,length) VALUES(?,?,?,?,?,?,?,?)",
                                (
                                    expected_count,
                                    expected_candidate.candidate_id,
                                    evidence.review_id,
                                    evidence.decision_id,
                                    candidate.candidate_id,
                                    qa.qa_result_id,
                                    expected_offset,
                                    len(expected_raw),
                                ),
                            )
                        except Exception as exc:
                            raise ValueError("DF446 replacement DecisionEvidence relation is invalid") from exc
                        expected_count += 1
            except (OSError, TypeError, ValueError, KeyError, StateError) as exc:
                if isinstance(exc, ValueError) and str(exc).startswith("DF446"):
                    raise
                raise ValueError("DF446 replacement DecisionEvidence is invalid") from exc
            if current_evidence is None:
                raise ValueError("DF446 replacement DecisionEvidence is missing")
            if expected_count != replacement.replacement_count or replacement_index.count != replacement.replacement_count:
                raise ValueError("DF445 replacement count or identity is invalid")

            actual_count = 0

            def actual_lineage_entries() -> Iterator[dict[str, str]]:
                nonlocal actual_count, current_replacement_candidate
                for replacement_candidate in replacement_index.ordered():
                    expected = expected_index.execute(
                        "SELECT ordinal,review_id,decision_id,original_candidate_id,original_qa_result_id,offset,length FROM expected_rows WHERE candidate_id=?",
                        (replacement_candidate.candidate_id,),
                    ).fetchone()
                    if expected is None or expected[0] != actual_count:
                        raise ValueError("DF446 replacement candidate order or identity is invalid")
                    expected_spool.seek(expected[5])
                    expected_raw = expected_spool.read(expected[6])
                    expected_value = original_candidate_parser(next(iter_jsonl((expected_raw,))))
                    if candidate_dict(replacement_candidate) != candidate_dict(expected_value):
                        raise ValueError("DF446 replacement candidate does not match the accepted edit")
                    if expected[1] == review_id and expected[2] == decision_id:
                        current_replacement_candidate = replacement_candidate
                    actual_count += 1
                    yield {
                        "original_candidate_id": expected[3],
                        "original_qa_result_id": expected[4],
                        "review_id": expected[1],
                        "decision_id": expected[2],
                        "replacement_candidate_id": replacement_candidate.candidate_id,
                        "repair_policy_id": repair_policy_id(),
                    }

            expected_lineage = replacement_lineage_hash(actual_lineage_entries())
            if actual_count != expected_count:
                raise ValueError("DF445 replacement count or identity is invalid")
        if current_replacement_candidate is None:
            raise ValueError("DF446 replacement candidate is missing")
        if replacement_candidate_id is not None and replacement_candidate_id != current_replacement_candidate.candidate_id:
            raise ValueError("DF446 replacement candidate is not bound to this decision")
        replacement_candidate_id = current_replacement_candidate.candidate_id
        if provenance.get("replacement_lineage_hash") != expected_lineage:
            raise ValueError("DF446 replacement lineage hash is invalid")
        if stored.replacement_artifact_id is not None:
            if (
                stored.replacement_candidate_id == replacement_candidate_id
                and stored.replacement_artifact_hash == replacement.ref.content_hash
            ):
                return stored
            raise ValueError("DF446 replacement binding conflicts")
        return self.repository.link_replacement(
            review_id,
            expected_version=expected_version,
            decision_id=decision_id,
            replacement_candidate_id=replacement_candidate_id,
            artifact=replacement.ref,
            actor_ref=actor_ref,
        )

    def link_reqa(
        self,
        review_id: str,
        reqa: QAResultArtifact,
        *,
        replacement_candidate_id: str,
        expected_version: int,
        decision_id: str,
        accepted_training: TrainingRecordArtifact | None = None,
        actor_ref: str | None = None,
    ) -> StoredReviewItem:
        """Validate re-QA and optional M7 accepted output before durable linking."""

        self._verify_artifact(reqa.artifact, reqa.ref, "dataforge.qa-result.ndjson", "DF448")
        self._ensure_indexed((reqa.artifact,))
        stored = self.repository.get_item(review_id)
        if stored.replacement_candidate_id != replacement_candidate_id or stored.decision_id != decision_id:
            raise ValueError("DF448 re-QA replacement linkage is invalid")
        if (
            stored.replacement_artifact_id is None
            or reqa.artifact.provenance.get("candidate_artifact_id") != stored.replacement_artifact_id
            or reqa.artifact.provenance.get("candidate_artifact_hash") != stored.replacement_artifact_hash
        ):
            raise ValueError("DF448 re-QA candidate lineage is invalid")
        try:
            replacement_artifact = self.state.get_artifact(stored.replacement_artifact_id)
        except StateError as exc:
            raise ValueError("DF448 replacement Candidate Artifact is missing") from exc
        replacement_ref = ArtifactRef(
            stored.replacement_artifact_id, stored.replacement_artifact_hash
        )
        self._verify_artifact(
            replacement_artifact,
            replacement_ref,
            "dataforge.training-candidate.ndjson",
            "DF448",
        )
        replacement_parser = _candidate_parser_for_artifact(
            replacement_artifact, "DF448"
        )
        with _artifact_row_index(
            self.store, replacement_ref, replacement_parser
        ) as replacement_index:
            replacement_candidate = replacement_index.get(replacement_candidate_id)
            declared_replacement_count = replacement_artifact.metadata.get(
                "candidate_count"
            )
            if (
                not isinstance(declared_replacement_count, int)
                or isinstance(declared_replacement_count, bool)
                or declared_replacement_count < 1
                or replacement_index.count != declared_replacement_count
                or replacement_candidate is None
            ):
                raise ValueError("DF448 replacement Candidate identity is invalid")
        with _artifact_row_index(self.store, reqa.ref, _parse_qa) as reqa_index:
            result = reqa_index.get(replacement_candidate_id)
            if reqa_index.count != 1 or result is None:
                raise ValueError("DF448 re-QA identity is invalid")
        if (
            result.source_record_id != replacement_candidate.source_record_id
            or result.source_group_id != replacement_candidate.source_group_id
        ):
            raise ValueError("DF448 re-QA Candidate lineage is invalid")
        if result.qa_result_id != reqa_artifact_result_id(reqa, result):
            raise ValueError("DF448 re-QA result is invalid")
        accepted_ref = None
        if accepted_training is not None:
            self._verify_artifact(accepted_training.artifact, accepted_training.ref, "dataforge.training-record.ndjson", "DF448")
            self._ensure_indexed((accepted_training.artifact,))
            accepted_parser = _accepted_parser_for_artifact(
                accepted_training.artifact, "DF448"
            )
            if (
                accepted_training.artifact.schema_version
                != replacement_artifact.schema_version
            ):
                raise ValueError("DF448 Candidate and accepted Record versions differ")
            with _artifact_row_index(self.store, accepted_training.ref, accepted_parser) as accepted_index:
                accepted_row = accepted_index.get(replacement_candidate_id)
                if result.status == "ACCEPT":
                    if (
                        accepted_index.count != 1
                        or accepted_row is None
                        or not _accepted_identity_matches(
                            accepted_row, result, replacement_candidate
                        )
                        or accepted_training.artifact.provenance.get("qa_result_artifact_id") != reqa.artifact.artifact_id
                        or accepted_training.artifact.provenance.get("qa_result_artifact_hash") != reqa.ref.content_hash
                        or (
                            replacement_candidate.mode == "source_pair"
                            and (
                                accepted_training.artifact.provenance.get(
                                    "candidate_artifact_id"
                                )
                                != replacement_artifact.artifact_id
                                or accepted_training.artifact.provenance.get(
                                    "candidate_artifact_hash"
                                )
                                != replacement_ref.content_hash
                            )
                        )
                    ):
                        raise ValueError("DF448 accepted training relation is invalid")
                elif accepted_index.count:
                    raise ValueError("DF448 accepted training relation is invalid")
            accepted_ref = accepted_training.ref
        elif result.status == "ACCEPT":
            raise ValueError("DF448 accepted training Artifact is missing")
        return self.repository.link_reqa(
            review_id,
            expected_version=expected_version,
            decision_id=decision_id,
            replacement_candidate_id=replacement_candidate_id,
            reqa_result_id=result.qa_result_id,
            reqa_artifact=reqa.ref,
            accepted_artifact=accepted_ref,
            actor_ref=actor_ref,
        )

    def _ensure_indexed(self, artifacts: Sequence[Artifact]) -> None:
        for artifact in artifacts:
            try:
                indexed = self.state.get_artifact(artifact.artifact_id)
            except StateError:
                self.state.register_artifact(artifact)
            else:
                if indexed.content_hash != artifact.content_hash:
                    raise ValueError("DF433 indexed Artifact hash differs")

    def _publish_lines(self, rows: Iterator[dict[str, Any]], *, schema_id: str, producer: str) -> tuple[Artifact, ArtifactRef]:
        return self._publish_stream(
            lambda temp: _write_lines(temp, rows), schema_id=schema_id, producer=producer
        )

    def _publish_stream(self, writer: Any, *, schema_id: str, producer: str) -> tuple[Artifact, ArtifactRef]:
        temp = self.store.put_temp()
        try:
            writer(temp)
            temp.close()
            artifact_id = f"{producer}-artifact:{uuid.uuid4().hex}"
            ref = self.store.publish_atomic(temp, artifact_id=artifact_id)
            artifact = Artifact(artifact_id, ref.content_hash, self.store.stat(ref).size_bytes, "application/x-ndjson", schema_id, "1", producer_stage_signature=producer, metadata={}, provenance={})
            return artifact, ref
        except Exception:
            close_temp(temp)
            raise

    def _write_package(self, temp: Any, manifest: dict[str, Any], items: Any) -> None:
        temp.write(canonical_bytes(manifest) + b"\n")
        while True:
            chunk = items.read(1024 * 1024)
            if not chunk:
                break
            temp.write(chunk)

    def _publish(self, payload: bytes, *, schema_id: str, producer: str) -> tuple[Artifact, ArtifactRef]:
        return self._publish_stream(lambda temp: temp.write(payload), schema_id=schema_id, producer=producer)


def _write_lines(temp: Any, rows: Iterator[dict[str, Any]]) -> None:
    for row in rows:
        temp.write(canonical_bytes(row) + b"\n")


def _candidate_parser_for_artifact(artifact: Artifact, code: str):
    if (
        artifact.schema_id != "dataforge.training-candidate.ndjson"
        or artifact.schema_version not in {"1", "2"}
    ):
        raise ValueError(code)
    return lambda value: candidate_from_dict(
        value, schema_version=artifact.schema_version
    )


def _accepted_parser_for_artifact(artifact: Artifact, code: str):
    if (
        artifact.schema_id != "dataforge.training-record.ndjson"
        or artifact.schema_version not in {"1", "2"}
    ):
        raise ValueError(code)
    return lambda value: accepted_from_dict(
        value, schema_version=artifact.schema_version
    )


def _parse_qa(value: dict[str, Any]) -> Any:
    result = qa_from_dict(value)
    if result.qa_result_id != qa_identity(result):
        raise ValueError("DF431 QA identity is invalid")
    return result


def _parse_selection(value: dict[str, Any]) -> Any:
    return selection_from_dict(value)


def _package_hasher(*, selection_hash: str, candidate_hash: str, qa_hash: str) -> Any:
    digest = hashlib.sha256()
    digest.update(b'{"candidate_artifact_hash":')
    digest.update(canonical_bytes(candidate_hash))
    digest.update(b',"items":[')
    first = True

    class _Hasher:
        def add(self, item: dict[str, Any]) -> None:
            nonlocal first
            if not first:
                digest.update(b",")
            first = False
            digest.update(canonical_bytes(item))

        def hexdigest(self) -> str:
            digest.update(b'],"qa_artifact_hash":')
            digest.update(canonical_bytes(qa_hash))
            digest.update(b',"schema":"dataforge.review-package.v1","selection_artifact_hash":')
            digest.update(canonical_bytes(selection_hash))
            digest.update(b"}")
            return digest.hexdigest()

    return _Hasher()


def reqa_artifact_result_id(value: QAResultArtifact, result: Any) -> str:
    if value.artifact.metadata.get("qa_result_id") is not None and value.artifact.metadata["qa_result_id"] != result.qa_result_id:
        raise ValueError("DF448 re-QA metadata identity is invalid")
    return result.qa_result_id


def _accepted_identity_matches(
    value: AcceptedTrainingRecord,
    result: Any,
    candidate: Any,
) -> bool:
    version = "2" if candidate.mode == "source_pair" else "1"
    identity = {
        "schema": f"dataforge.training-record.v{version}",
        "candidate_id": value.candidate_id,
        "qa_result_id": value.qa_result_id,
        "source_record_id": value.source_record_id,
        "source_group_id": value.source_group_id,
        "mode": value.mode,
        "input": value.input,
        "output": value.output,
        "teacher_request_id": value.teacher_request_id,
    }
    if version == "2":
        identity["source_pair_evidence_id"] = value.source_pair_evidence_id
    matches = (
        value.candidate_id == result.candidate_id
        and value.qa_result_id == result.qa_result_id
        and value.training_record_id == f"training-record:sha256:{hashlib.sha256(canonical_bytes(identity)).hexdigest()}"
    )
    if version == "1":
        return matches
    return (
        matches
        and value.source_record_id == candidate.source_record_id
        and value.source_group_id == candidate.source_group_id
        and value.mode == candidate.mode
        and value.input == candidate.input
        and value.output == candidate.target
        and value.teacher_request_id == candidate.teacher_request_id
        and value.source_pair_evidence_id
        == candidate.lineage.get("source_pair_evidence_id")
    )
