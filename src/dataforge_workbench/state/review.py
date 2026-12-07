from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from dataforge_workbench.domain.artifact import ArtifactRef

from .repository import SQLiteStateRepository, StateError, canonical_json, utc_now


class ReviewRepositoryError(StateError):
    def __init__(self, diagnostic_code: str, message: str):
        self.diagnostic_code = diagnostic_code
        super().__init__(message)


class ReviewRegistrationConflict(ReviewRepositoryError):
    pass


class ReviewNotFound(ReviewRepositoryError):
    pass


class ReviewTransitionInvalid(ReviewRepositoryError):
    pass


class ReviewVersionConflict(ReviewRepositoryError):
    pass


@dataclass(frozen=True)
class RegistrationBinding:
    review_id: str
    selection_id: str
    candidate_id: str
    candidate_artifact_id: str
    candidate_artifact_hash: str
    qa_result_id: str
    qa_artifact_id: str
    qa_artifact_hash: str
    selection_artifact_id: str
    selection_artifact_hash: str
    qa_status: str


@dataclass(frozen=True)
class StoredDecision:
    decision_id: str
    review_id: str
    candidate_id: str
    qa_result_id: str
    expected_item_version: int
    action: str
    semantic_hash: str
    edit_value_hash: str | None
    reason_codes: tuple[str, ...]
    decision_evidence_artifact_id: str
    decision_evidence_artifact_hash: str
    decision_ordinal: int
    review_package_id: str
    review_package_artifact_id: str
    review_package_artifact_hash: str
    actor_ref: str | None
    accepted_at: str


_EVENTS = {
    "ITEM_CREATED", "CLAIMED", "RELEASED", "DECISION_ACCEPTED",
    "CANCELLED", "INVALIDATED", "REPLACEMENT_MATERIALIZED", "REQA_LINKED",
}
_TERMINAL = {"DECIDED", "CANCELLED", "INVALID"}


@dataclass(frozen=True)
class StoredReviewItem:
    review_id: str
    selection_id: str
    candidate_id: str
    candidate_artifact_id: str
    candidate_artifact_hash: str
    qa_result_id: str
    qa_artifact_id: str
    qa_artifact_hash: str
    selection_artifact_id: str
    selection_artifact_hash: str
    qa_status: str
    state: str
    claim_actor_ref: str | None
    decision_id: str | None
    decision_evidence_artifact_id: str | None
    decision_evidence_artifact_hash: str | None
    replacement_candidate_id: str | None
    replacement_artifact_id: str | None
    replacement_artifact_hash: str | None
    reqa_result_id: str | None
    reqa_artifact_id: str | None
    reqa_artifact_hash: str | None
    accepted_artifact_id: str | None
    accepted_artifact_hash: str | None
    created_at: str
    updated_at: str
    version: int


@dataclass(frozen=True)
class ReviewEvent:
    review_id: str
    event_seq: int
    event_type: str
    item_version: int
    state_after: str
    decision_id: str | None
    related_candidate_id: str | None
    artifact_id: str | None
    artifact_hash: str | None
    secondary_artifact_id: str | None
    secondary_artifact_hash: str | None
    reason_code: str | None
    actor_ref: str | None
    created_at: str


class ReviewRepository:
    """Durable review control/audit state; payloads remain in Artifacts."""

    def __init__(self, state: SQLiteStateRepository):
        self.state = state

    def get_item(self, review_id: str) -> StoredReviewItem:
        row = self.state._connection.execute(
            "SELECT * FROM review_items WHERE review_id = ?", (review_id,)
        ).fetchone()
        if row is None:
            raise ReviewNotFound("DF434", "review item was not found")
        return _item(row)

    get_review_item = get_item

    def get_by_selection(self, selection_id: str) -> StoredReviewItem | None:
        row = self.state._connection.execute(
            "SELECT * FROM review_items WHERE selection_id = ?", (selection_id,)
        ).fetchone()
        return None if row is None else _item(row)

    def list_items(self, *, state: str | None = None) -> tuple[StoredReviewItem, ...]:
        if state is None:
            rows = self.state._connection.execute("SELECT * FROM review_items ORDER BY rowid").fetchall()
        else:
            rows = self.state._connection.execute(
                "SELECT * FROM review_items WHERE state = ? ORDER BY rowid", (state,)
            ).fetchall()
        return tuple(_item(row) for row in rows)

    def list_items_page(
        self, *, state: str | None = None, after_review_id: str | None = None,
        limit: int = 51,
    ) -> tuple[StoredReviewItem, ...]:
        """Return one stable, bounded page without changing legacy list semantics."""
        if not 1 <= limit <= 101:
            raise ValueError("review page limit is outside its fixed bound")
        clauses: list[str] = []
        values: list[Any] = []
        if state is not None:
            clauses.append("state = ?")
            values.append(state)
        if after_review_id is not None:
            clauses.append("review_id > ?")
            values.append(after_review_id)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        rows = self.state._connection.execute(
            f"SELECT * FROM review_items{where} ORDER BY review_id LIMIT ?",
            (*values, limit),
        )
        return tuple(_item(row) for row in rows)

    def package_for_selection(
        self, selection_artifact_id: str, selection_artifact_hash: str
    ) -> ArtifactRef | None:
        """Return the immutable package already used for this selection Artifact."""
        row = self.state._connection.execute(
            """SELECT d.review_package_artifact_id, d.review_package_artifact_hash
               FROM review_decisions AS d
               JOIN review_items AS i ON i.review_id = d.review_id
               WHERE i.selection_artifact_id = ? AND i.selection_artifact_hash = ?
               ORDER BY d.accepted_at DESC, d.decision_id DESC LIMIT 1""",
            (selection_artifact_id, selection_artifact_hash),
        ).fetchone()
        if row is None:
            return None
        return ArtifactRef(row["review_package_artifact_id"], row["review_package_artifact_hash"])

    def register_items(self, bindings: Sequence[RegistrationBinding]) -> tuple[StoredReviewItem, ...]:
        result: list[StoredReviewItem] = []
        try:
            with self.state.transaction():
                for binding in bindings:
                    result.append(self._register_one(binding))
        except sqlite3.IntegrityError as exc:
            raise ReviewRegistrationConflict("DF433", "review registration conflicts with immutable state") from exc
        return tuple(result)

    register_selection = register_items

    def _register_one(self, binding: RegistrationBinding) -> StoredReviewItem:
        if not binding.candidate_artifact_hash.startswith("sha256:") or not binding.qa_artifact_hash.startswith("sha256:") or not binding.selection_artifact_hash.startswith("sha256:"):
            raise ReviewRegistrationConflict("DF433", "review registration hash evidence is invalid")
        for artifact_id, content_hash in (
            (binding.candidate_artifact_id, binding.candidate_artifact_hash),
            (binding.qa_artifact_id, binding.qa_artifact_hash),
            (binding.selection_artifact_id, binding.selection_artifact_hash),
        ):
            self._verify_artifact_ref(ArtifactRef(artifact_id, content_hash), "DF433")
        row = self.state._connection.execute(
            "SELECT * FROM review_items WHERE review_id = ? OR selection_id = ?",
            (binding.review_id, binding.selection_id),
        ).fetchone()
        if row is not None:
            same = (
                row["review_id"] == binding.review_id
                and row["selection_id"] == binding.selection_id
                and row["candidate_id"] == binding.candidate_id
                and row["qa_result_id"] == binding.qa_result_id
                and row["candidate_artifact_hash"] == binding.candidate_artifact_hash
                and row["qa_artifact_hash"] == binding.qa_artifact_hash
                and row["selection_artifact_hash"] == binding.selection_artifact_hash
                and row["qa_status"] == binding.qa_status
            )
            if not same:
                raise ReviewRegistrationConflict("DF433", "review semantic registration differs")
            return _item(row)
        now = utc_now()
        self.state._connection.execute(
            """INSERT INTO review_items(
                review_id, selection_id, candidate_id, candidate_artifact_id,
                candidate_artifact_hash, qa_result_id, qa_artifact_id,
                qa_artifact_hash, selection_artifact_id, selection_artifact_hash,
                qa_status, state, created_at, updated_at, version
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)""",
            (
                binding.review_id, binding.selection_id, binding.candidate_id,
                binding.candidate_artifact_id, binding.candidate_artifact_hash,
                binding.qa_result_id, binding.qa_artifact_id, binding.qa_artifact_hash,
                binding.selection_artifact_id, binding.selection_artifact_hash,
                binding.qa_status, "OPEN", now, now,
            ),
        )
        self._append_event(
            binding.review_id, 1, "ITEM_CREATED", 1, "OPEN", actor_ref=None
        )
        return self.get_item(binding.review_id)

    def claim(self, review_id: str, *, expected_version: int, actor_ref: str) -> StoredReviewItem:
        return self._transition(review_id, expected_state="OPEN", expected_version=expected_version, new_state="CLAIMED", event_type="CLAIMED", actor_ref=actor_ref, claim_actor_ref=actor_ref)

    def release(self, review_id: str, *, expected_version: int, actor_ref: str | None = None) -> StoredReviewItem:
        return self._transition(review_id, expected_state="CLAIMED", expected_version=expected_version, new_state="OPEN", event_type="RELEASED", actor_ref=actor_ref, claim_actor_ref=None)

    def cancel(self, review_id: str, *, expected_state: str, expected_version: int, reason_code: str | None = None, actor_ref: str | None = None) -> StoredReviewItem:
        return self._transition(review_id, expected_state=expected_state, expected_version=expected_version, new_state="CANCELLED", event_type="CANCELLED", actor_ref=actor_ref, reason_code=reason_code)

    def invalidate(self, review_id: str, *, expected_state: str, expected_version: int, reason_code: str | None = None, actor_ref: str | None = None) -> StoredReviewItem:
        return self._transition(review_id, expected_state=expected_state, expected_version=expected_version, new_state="INVALID", event_type="INVALIDATED", actor_ref=actor_ref, reason_code=reason_code)

    def _transition(self, review_id: str, *, expected_state: str, expected_version: int, new_state: str, event_type: str, actor_ref: str | None, claim_actor_ref: str | None = None, reason_code: str | None = None) -> StoredReviewItem:
        if event_type not in _EVENTS or new_state not in {"OPEN", "CLAIMED", "CANCELLED", "INVALID"}:
            raise ReviewTransitionInvalid("DF435", "review transition is invalid")
        with self.state.transaction():
            row = self.state._connection.execute("SELECT * FROM review_items WHERE review_id=?", (review_id,)).fetchone()
            if row is None:
                raise ReviewNotFound("DF434", "review item was not found")
            if row["state"] != expected_state or row["version"] != expected_version:
                raise ReviewVersionConflict("DF436", "review item state or version is stale")
            if row["state"] in _TERMINAL:
                raise ReviewTransitionInvalid("DF435", "terminal review item cannot transition")
            new_version = expected_version + 1
            cursor = self.state._connection.execute(
                "UPDATE review_items SET state=?, claim_actor_ref=?, updated_at=?, version=? WHERE review_id=? AND state=? AND version=?",
                (new_state, claim_actor_ref, utc_now(), new_version, review_id, expected_state, expected_version),
            )
            if cursor.rowcount != 1:
                raise ReviewVersionConflict("DF436", "review item state or version is stale")
            self._append_event(review_id, new_version, event_type, new_version, new_state, actor_ref=actor_ref, reason_code=reason_code)
        return self.get_item(review_id)

    def accept_decision(
        self,
        *,
        review_id: str,
        decision_id: str,
        candidate_id: str,
        qa_result_id: str,
        expected_item_version: int,
        action: str,
        semantic_hash: str,
        edit_value_hash: str | None,
        reason_codes: Sequence[str],
        decision_evidence: ArtifactRef,
        decision_ordinal: int,
        review_package_id: str,
        review_package: ArtifactRef,
        actor_ref: str | None,
    ) -> StoredReviewItem:
        with self.state.transaction():
            self._verify_artifact_ref(decision_evidence, "DF438")
            self._verify_artifact_ref(review_package, "DF441")
            existing_decision = self.state._connection.execute(
                "SELECT * FROM review_decisions WHERE decision_id=?", (decision_id,)
            ).fetchone()
            if existing_decision is not None:
                if (
                    existing_decision["review_id"] != review_id
                    or existing_decision["semantic_hash"] != semantic_hash
                ):
                    raise ReviewRegistrationConflict("DF440", "decision retry payload conflicts")
                return self.get_item(review_id)
            row = self.state._connection.execute("SELECT * FROM review_items WHERE review_id=?", (review_id,)).fetchone()
            if row is None:
                raise ReviewNotFound("DF434", "review item was not found")
            if row["candidate_id"] != candidate_id or row["qa_result_id"] != qa_result_id:
                raise ReviewRegistrationConflict("DF438", "decision binding is invalid")
            if row["state"] not in {"OPEN", "CLAIMED"}:
                raise ReviewTransitionInvalid("DF438", "review item cannot accept a new decision")
            if row["version"] != expected_item_version:
                raise ReviewVersionConflict("DF436", "decision version is stale")
            now = utc_now()
            self.state._connection.execute(
                """INSERT INTO review_decisions(
                    decision_id, review_id, candidate_id, qa_result_id,
                    expected_item_version, action, semantic_hash, edit_value_hash,
                    reason_codes_json, decision_evidence_artifact_id,
                    decision_evidence_artifact_hash, decision_ordinal,
                    review_package_id, review_package_artifact_id,
                    review_package_artifact_hash, actor_ref, accepted_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (decision_id, review_id, candidate_id, qa_result_id, expected_item_version, action, semantic_hash, edit_value_hash, canonical_json(list(reason_codes)), decision_evidence.artifact_id, decision_evidence.content_hash, decision_ordinal, review_package_id, review_package.artifact_id, review_package.content_hash, actor_ref, now),
            )
            new_version = expected_item_version + 1
            cursor = self.state._connection.execute(
                "UPDATE review_items SET state='DECIDED', claim_actor_ref=NULL, decision_id=?, decision_evidence_artifact_id=?, decision_evidence_artifact_hash=?, updated_at=?, version=? WHERE review_id=? AND version=? AND state IN ('OPEN','CLAIMED')",
                (decision_id, decision_evidence.artifact_id, decision_evidence.content_hash, now, new_version, review_id, expected_item_version),
            )
            if cursor.rowcount != 1:
                raise ReviewVersionConflict("DF436", "decision state changed concurrently")
            self._append_event(review_id, new_version, "DECISION_ACCEPTED", new_version, "DECIDED", decision_id=decision_id, actor_ref=actor_ref)
        return self.get_item(review_id)

    def accept_decisions(self, requests: Sequence[dict[str, Any]]) -> tuple[StoredReviewItem, ...]:
        """Atomically accept a manual file's new decisions.

        Exact retries are read-only; every new decision and its audit event is
        committed together or none of them is visible.
        """
        if not requests:
            return ()
        seen: set[str] = set()
        review_ids: list[str] = []
        with self.state.transaction():
            for request in requests:
                review_ids.append(request["review_id"])
                decision_id = request["decision_id"]
                if decision_id in seen:
                    raise ReviewRepositoryError("DF442", "decision file contains a duplicate decision")
                seen.add(decision_id)
                existing = self.state._connection.execute(
                    "SELECT review_id, semantic_hash FROM review_decisions WHERE decision_id=?",
                    (decision_id,),
                ).fetchone()
                if existing is not None:
                    if existing["review_id"] != request["review_id"] or existing["semantic_hash"] != request["semantic_hash"]:
                        raise ReviewRegistrationConflict("DF440", "decision retry payload conflicts")
                    continue
                row = self.state._connection.execute(
                    "SELECT * FROM review_items WHERE review_id=?", (request["review_id"],)
                ).fetchone()
                if row is None:
                    raise ReviewNotFound("DF434", "review item was not found")
                if row["candidate_id"] != request["candidate_id"] or row["qa_result_id"] != request["qa_result_id"]:
                    raise ReviewRegistrationConflict("DF438", "decision binding is invalid")
                if row["state"] not in {"OPEN", "CLAIMED"}:
                    raise ReviewTransitionInvalid("DF439", "review item already has a different terminal decision")
                if row["version"] != request["expected_item_version"]:
                    raise ReviewVersionConflict("DF444", "decision version is stale")
                for artifact, code in (
                    (request["decision_evidence_artifact"], "DF438"),
                    (request["review_package_artifact"], "DF441"),
                ):
                    indexed = self.state._connection.execute(
                        "SELECT content_hash FROM artifacts WHERE artifact_id=?",
                        (artifact.artifact_id,),
                    ).fetchone()
                    if indexed is not None and indexed["content_hash"] != artifact.content_hash:
                        raise ReviewRepositoryError(code, "review Artifact hash evidence is invalid")
                self.state._register_artifact_in_transaction(request["decision_evidence_artifact"])
                self.state._register_artifact_in_transaction(request["review_package_artifact"])
                now = utc_now()
                self.state._connection.execute(
                    """INSERT INTO review_decisions(
                        decision_id, review_id, candidate_id, qa_result_id,
                        expected_item_version, action, semantic_hash, edit_value_hash,
                        reason_codes_json, decision_evidence_artifact_id,
                        decision_evidence_artifact_hash, decision_ordinal,
                        review_package_id, review_package_artifact_id,
                        review_package_artifact_hash, actor_ref, accepted_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        request["decision_id"], request["review_id"], request["candidate_id"], request["qa_result_id"],
                        request["expected_item_version"], request["action"], request["semantic_hash"], request["edit_value_hash"],
                        canonical_json(list(request["reason_codes"])), request["decision_evidence_artifact"].artifact_id,
                        request["decision_evidence_artifact"].content_hash, request["decision_ordinal"], request["review_package_id"],
                        request["review_package_artifact"].artifact_id, request["review_package_artifact"].content_hash,
                        request["actor_ref"], now,
                    ),
                )
                new_version = request["expected_item_version"] + 1
                cursor = self.state._connection.execute(
                    "UPDATE review_items SET state='DECIDED', claim_actor_ref=NULL, decision_id=?, decision_evidence_artifact_id=?, decision_evidence_artifact_hash=?, updated_at=?, version=? WHERE review_id=? AND version=? AND state IN ('OPEN','CLAIMED')",
                    (request["decision_id"], request["decision_evidence_artifact"].artifact_id, request["decision_evidence_artifact"].content_hash, now, new_version, request["review_id"], request["expected_item_version"]),
                )
                if cursor.rowcount != 1:
                    raise ReviewVersionConflict("DF436", "decision state changed concurrently")
                self._append_event(request["review_id"], new_version, "DECISION_ACCEPTED", new_version, "DECIDED", decision_id=request["decision_id"], actor_ref=request["actor_ref"])
        return tuple(self.get_item(review_id) for review_id in review_ids)

    def link_replacement(
        self, review_id: str, *, expected_version: int, decision_id: str,
        replacement_candidate_id: str, artifact: ArtifactRef, actor_ref: str | None = None,
    ) -> StoredReviewItem:
        with self.state.transaction():
            self._verify_artifact_ref(artifact, "DF445")
            row = self._require_decided(review_id, expected_version, decision_id)
            if row["replacement_artifact_id"] is not None:
                if (row["replacement_candidate_id"], row["replacement_artifact_id"], row["replacement_artifact_hash"]) == (replacement_candidate_id, artifact.artifact_id, artifact.content_hash):
                    return _item(row)
                raise ReviewRegistrationConflict("DF446", "replacement binding conflicts")
            version = expected_version + 1
            cursor = self.state._connection.execute(
                "UPDATE review_items SET replacement_candidate_id=?, replacement_artifact_id=?, replacement_artifact_hash=?, updated_at=?, version=? WHERE review_id=? AND state='DECIDED' AND version=? AND decision_id=?",
                (replacement_candidate_id, artifact.artifact_id, artifact.content_hash, utc_now(), version, review_id, expected_version, decision_id),
            )
            if cursor.rowcount != 1:
                raise ReviewVersionConflict("DF436", "replacement link is stale")
            self._append_event(review_id, version, "REPLACEMENT_MATERIALIZED", version, "DECIDED", decision_id=decision_id, related_candidate_id=replacement_candidate_id, artifact_id=artifact.artifact_id, artifact_hash=artifact.content_hash, actor_ref=actor_ref)
        return self.get_item(review_id)

    def link_reqa(
        self, review_id: str, *, expected_version: int, decision_id: str,
        replacement_candidate_id: str, reqa_result_id: str, reqa_artifact: ArtifactRef,
        accepted_artifact: ArtifactRef | None = None, actor_ref: str | None = None,
    ) -> StoredReviewItem:
        with self.state.transaction():
            self._verify_artifact_ref(reqa_artifact, "DF448")
            if accepted_artifact is not None:
                self._verify_artifact_ref(accepted_artifact, "DF448")
            row = self._require_decided(review_id, expected_version, decision_id)
            existing = (row["reqa_result_id"], row["reqa_artifact_id"], row["reqa_artifact_hash"], row["accepted_artifact_id"], row["accepted_artifact_hash"])
            incoming = (reqa_result_id, reqa_artifact.artifact_id, reqa_artifact.content_hash, accepted_artifact.artifact_id if accepted_artifact else None, accepted_artifact.content_hash if accepted_artifact else None)
            if row["reqa_artifact_id"] is not None:
                if existing == incoming:
                    return _item(row)
                raise ReviewRegistrationConflict("DF448", "re-QA link conflicts")
            version = expected_version + 1
            cursor = self.state._connection.execute(
                "UPDATE review_items SET reqa_result_id=?, reqa_artifact_id=?, reqa_artifact_hash=?, accepted_artifact_id=?, accepted_artifact_hash=?, updated_at=?, version=? WHERE review_id=? AND state='DECIDED' AND version=? AND decision_id=? AND replacement_candidate_id=?",
                (reqa_result_id, reqa_artifact.artifact_id, reqa_artifact.content_hash, accepted_artifact.artifact_id if accepted_artifact else None, accepted_artifact.content_hash if accepted_artifact else None, utc_now(), version, review_id, expected_version, decision_id, replacement_candidate_id),
            )
            if cursor.rowcount != 1:
                raise ReviewVersionConflict("DF436", "re-QA link is stale")
            self._append_event(review_id, version, "REQA_LINKED", version, "DECIDED", decision_id=decision_id, related_candidate_id=replacement_candidate_id, artifact_id=reqa_artifact.artifact_id, artifact_hash=reqa_artifact.content_hash, secondary_artifact_id=accepted_artifact.artifact_id if accepted_artifact else None, secondary_artifact_hash=accepted_artifact.content_hash if accepted_artifact else None, actor_ref=actor_ref)
        return self.get_item(review_id)

    def events(self, review_id: str) -> tuple[ReviewEvent, ...]:
        rows = self.state._connection.execute("SELECT * FROM review_events WHERE review_id=? ORDER BY event_seq", (review_id,)).fetchall()
        return tuple(_event(row) for row in rows)

    list_events = events

    def events_page(self, review_id: str, *, limit: int = 100) -> tuple[ReviewEvent, ...]:
        if not 1 <= limit <= 100:
            raise ValueError("review event page limit is outside its fixed bound")
        rows = self.state._connection.execute(
            "SELECT * FROM review_events WHERE review_id=? ORDER BY event_seq DESC LIMIT ?",
            (review_id, limit),
        ).fetchall()
        return tuple(_event(row) for row in reversed(rows))

    def decision(self, decision_id: str) -> StoredDecision:
        row = self.state._connection.execute("SELECT * FROM review_decisions WHERE decision_id=?", (decision_id,)).fetchone()
        if row is None:
            raise ReviewNotFound("DF438", "decision was not found")
        try:
            reasons = tuple(json.loads(row["reason_codes_json"]))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ReviewRepositoryError("DF447", "review audit data is invalid") from exc
        return StoredDecision(
            decision_id=row["decision_id"], review_id=row["review_id"], candidate_id=row["candidate_id"], qa_result_id=row["qa_result_id"], expected_item_version=row["expected_item_version"], action=row["action"], semantic_hash=row["semantic_hash"], edit_value_hash=row["edit_value_hash"], reason_codes=reasons, decision_evidence_artifact_id=row["decision_evidence_artifact_id"], decision_evidence_artifact_hash=row["decision_evidence_artifact_hash"], decision_ordinal=row["decision_ordinal"], review_package_id=row["review_package_id"], review_package_artifact_id=row["review_package_artifact_id"], review_package_artifact_hash=row["review_package_artifact_hash"], actor_ref=row["actor_ref"], accepted_at=row["accepted_at"]
        )

    def _require_decided(self, review_id: str, version: int, decision_id: str) -> Any:
        row = self.state._connection.execute("SELECT * FROM review_items WHERE review_id=?", (review_id,)).fetchone()
        if row is None:
            raise ReviewNotFound("DF434", "review item was not found")
        if row["state"] != "DECIDED" or row["version"] != version or row["decision_id"] != decision_id:
            raise ReviewVersionConflict("DF436", "review item state or version is stale")
        return row

    def _verify_artifact_ref(self, ref: ArtifactRef, code: str) -> None:
        row = self.state._connection.execute(
            "SELECT content_hash FROM artifacts WHERE artifact_id=?", (ref.artifact_id,)
        ).fetchone()
        if row is None or row["content_hash"] != ref.content_hash:
            raise ReviewRepositoryError(code, "review Artifact hash evidence is invalid")

    def _append_event(self, review_id: str, event_seq: int, event_type: str, item_version: int, state_after: str, *, decision_id: str | None = None, related_candidate_id: str | None = None, artifact_id: str | None = None, artifact_hash: str | None = None, secondary_artifact_id: str | None = None, secondary_artifact_hash: str | None = None, reason_code: str | None = None, actor_ref: str | None = None) -> None:
        if event_type not in _EVENTS or event_seq != item_version:
            raise ReviewRepositoryError("DF447", "review audit event is invalid")
        self.state._connection.execute(
            """INSERT INTO review_events(
                review_id,event_seq,event_type,item_version,state_after,decision_id,
                related_candidate_id,artifact_id,artifact_hash,secondary_artifact_id,
                secondary_artifact_hash,reason_code,actor_ref,created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (review_id, event_seq, event_type, item_version, state_after, decision_id, related_candidate_id, artifact_id, artifact_hash, secondary_artifact_id, secondary_artifact_hash, reason_code, actor_ref, utc_now()),
        )


SQLiteReviewRepository = ReviewRepository


def _item(row: Any) -> StoredReviewItem:
    return StoredReviewItem(
        review_id=row["review_id"], selection_id=row["selection_id"], candidate_id=row["candidate_id"], candidate_artifact_id=row["candidate_artifact_id"], candidate_artifact_hash=row["candidate_artifact_hash"], qa_result_id=row["qa_result_id"], qa_artifact_id=row["qa_artifact_id"], qa_artifact_hash=row["qa_artifact_hash"], selection_artifact_id=row["selection_artifact_id"], selection_artifact_hash=row["selection_artifact_hash"], qa_status=row["qa_status"], state=row["state"], claim_actor_ref=row["claim_actor_ref"], decision_id=row["decision_id"], decision_evidence_artifact_id=row["decision_evidence_artifact_id"], decision_evidence_artifact_hash=row["decision_evidence_artifact_hash"], replacement_candidate_id=row["replacement_candidate_id"], replacement_artifact_id=row["replacement_artifact_id"], replacement_artifact_hash=row["replacement_artifact_hash"], reqa_result_id=row["reqa_result_id"], reqa_artifact_id=row["reqa_artifact_id"], reqa_artifact_hash=row["reqa_artifact_hash"], accepted_artifact_id=row["accepted_artifact_id"], accepted_artifact_hash=row["accepted_artifact_hash"], created_at=row["created_at"], updated_at=row["updated_at"], version=row["version"]
    )


def _event(row: Any) -> ReviewEvent:
    return ReviewEvent(
        review_id=row["review_id"], event_seq=row["event_seq"], event_type=row["event_type"], item_version=row["item_version"], state_after=row["state_after"], decision_id=row["decision_id"], related_candidate_id=row["related_candidate_id"], artifact_id=row["artifact_id"], artifact_hash=row["artifact_hash"], secondary_artifact_id=row["secondary_artifact_id"], secondary_artifact_hash=row["secondary_artifact_hash"], reason_code=row["reason_code"], actor_ref=row["actor_ref"], created_at=row["created_at"]
    )
