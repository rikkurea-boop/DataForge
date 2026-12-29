"""Unit tests for DF-133 error-cluster translation data advisor and leak guards."""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state import create_project
from dataforge_workbench.studio.translation_data_advisor import (
    ADVISOR_LEDGER_SUBDIR,
    AdvisorStateError,
    CandidateSource,
    DomainConfirmationState,
    DomainExample,
    DualMetricVerdict,
    SourceClassification,
    SplitLeakageError,
    TranslationFailureRecord,
    TranslationPair,
    advisor_ledger_path,
    assert_domain_plan_locked,
    build_translation_data_proposal,
    classify_data_source,
    cluster_translation_errors,
    confirm_domain,
    create_domain_confirmation,
    deduplicate_and_guard_splits,
    evaluate_dual_translation_metrics,
    load_advisor_proposal,
    present_domain_examples,
    reject_domain,
    save_advisor_proposal,
    separate_data_sources,
)


def _make_project(base: Path, folder: str, name: str) -> tuple[Path, str]:
    ws = base / folder
    ws.mkdir(parents=True, exist_ok=True)
    ident = create_project(
        ws,
        display_name=name,
        initializer=lambda root: init_workspace(root, persist_identity=False),
    )
    assert ident.project_id is not None
    return ws, ident.project_id


def test_error_clustering_filters_unapproved_and_holdout_without_leaking_text() -> None:
    secret_holdout_marker = "HOLDOUT_CANARY_DO_NOT_LEAK_9481"
    unapproved_marker = "UNAPPROVED_PENDING_CANARY_3319"
    synthetic_token = "ghp_" + "A" * 32

    records = [
        TranslationFailureRecord(
            case_id="c1",
            source_text="The patient received intravenous saline.",
            expected_text="Bệnh nhân được truyền nước muối tĩnh mạch.",
            actual_text="Bệnh nhân nhận nước muối.",
            error_tags=("terminology", "omission"),
            domain_hint="Medical",
            status="approved",
            split="train",
        ),
        TranslationFailureRecord(
            case_id="c2",
            source_text=f"Token leak {synthetic_token} in log message.",
            expected_text="Rò rỉ mã thông báo trong nhật ký.",
            actual_text="Rò rỉ trong nhật ký.",
            error_tags=("omission", "terminology"),
            domain_hint="medical",
            status="approved",
            split="val",
        ),
        TranslationFailureRecord(
            case_id="c3",
            source_text=unapproved_marker,
            expected_text="pending expected",
            actual_text="pending actual",
            error_tags=("style",),
            domain_hint="medical",
            status="pending",
            split="train",
        ),
        TranslationFailureRecord(
            case_id="c4",
            source_text=secret_holdout_marker,
            expected_text="holdout expected",
            actual_text="holdout actual",
            error_tags=("terminology",),
            domain_hint="secret_holdout_domain",
            status="approved",
            split="holdout",
        ),
        TranslationFailureRecord(
            case_id="c5",
            source_text="holdout unapproved text",
            expected_text="holdout expected",
            actual_text="holdout actual",
            error_tags=("style",),
            domain_hint="secret_holdout_domain",
            status="rejected",
            split="HOLDOUT",
        ),
    ]

    report = cluster_translation_errors(records)
    assert report.total_records == 5
    assert report.included_count == 2
    assert report.excluded_unapproved_count == 1
    assert report.excluded_holdout_count == 2
    assert len(report.clusters) == 1
    cluster = report.clusters[0]
    assert cluster.domain_hint == "medical"
    assert cluster.error_tags == ("omission", "terminology")
    assert cluster.case_ids == ("c1", "c2")

    serialized = json.dumps(report.to_export_dict(), ensure_ascii=False)
    assert secret_holdout_marker not in serialized
    assert "secret_holdout_domain" not in serialized
    assert unapproved_marker not in serialized
    assert synthetic_token not in serialized
    assert "[REDACTED_SECRET]" in serialized


def test_domain_confirmation_state_machine_enforces_examples_and_explicit_confirm() -> None:
    session = create_domain_confirmation("Medical Translation")
    assert session.state == DomainConfirmationState.NEEDS_EXAMPLES
    assert not session.locked

    # Cannot confirm directly from NEEDS_EXAMPLES
    with pytest.raises(AdvisorStateError):
        confirm_domain(session, user_confirmed=True, confirmed_by="reviewer")

    # Cannot present empty, unapproved, or holdout examples
    with pytest.raises(AdvisorStateError):
        present_domain_examples(session, [])
    with pytest.raises(AdvisorStateError):
        present_domain_examples(
            session,
            [
                DomainExample(
                    case_id="e-unapproved",
                    source_text="source",
                    expected_text="target",
                    approved=False,
                    split="train",
                )
            ],
        )
    with pytest.raises(AdvisorStateError):
        present_domain_examples(
            session,
            [
                DomainExample(
                    case_id="e-holdout",
                    source_text="source",
                    expected_text="target",
                    approved=True,
                    split="holdout",
                )
            ],
        )

    valid_example = DomainExample(
        case_id="e1",
        source_text="Acute renal failure",
        expected_text="Suy thận cấp",
        actual_text="Thận yếu",
        error_tags=("terminology",),
        domain_hint="medical",
        approved=True,
        split="train",
    )
    awaiting = present_domain_examples(session, [valid_example])
    assert awaiting.state == DomainConfirmationState.AWAITING_CONFIRMATION
    assert awaiting.examples_shown_to_user is True
    assert not awaiting.locked

    # Plan cannot be locked without confirmation
    with pytest.raises(AdvisorStateError):
        assert_domain_plan_locked(awaiting)
    with pytest.raises(AdvisorStateError):
        confirm_domain(awaiting, user_confirmed=False, confirmed_by="reviewer")

    # Reject returns to unlocked REJECTED state and can be re-presented with new examples
    rejected = reject_domain(awaiting, reason="Needs sharper terminology example")
    assert rejected.state == DomainConfirmationState.REJECTED
    assert not rejected.locked
    with pytest.raises(AdvisorStateError):
        confirm_domain(rejected, user_confirmed=True, confirmed_by="reviewer")

    awaiting_again = present_domain_examples(rejected, [valid_example])
    confirmed = confirm_domain(
        awaiting_again,
        user_confirmed=True,
        confirmed_by="reviewer",
        note="Domain examples verified",
    )
    assert confirmed.state == DomainConfirmationState.CONFIRMED
    assert confirmed.locked is True
    assert_domain_plan_locked(confirmed)

    # Terminal CONFIRMED state refuses invalid transitions
    with pytest.raises(AdvisorStateError):
        reject_domain(confirmed, reason="Too late")


def test_source_separation_fail_closed_classification() -> None:
    sources = [
        CandidateSource(
            source_id="src-ccby",
            name="Open Medical Glossary",
            domain="medical",
            license="CC-BY-4.0",
            opt_in=True,
            robots_or_tos_ok=True,
        ),
        CandidateSource(
            source_id="src-mit",
            name="Open Tech Strings",
            domain="software",
            license="MIT",
            opt_in=True,
            robots_or_tos_ok=True,
        ),
        CandidateSource(
            source_id="src-no-optin",
            name="CC0 Without Opt-In",
            domain="general",
            license="CC0-1.0",
            opt_in=False,
            robots_or_tos_ok=True,
        ),
        CandidateSource(
            source_id="src-no-tos",
            name="Apache Without TOS",
            domain="software",
            license="Apache-2.0",
            opt_in=True,
            robots_or_tos_ok=False,
        ),
        CandidateSource(
            source_id="src-nc",
            name="NonCommercial Corpus",
            domain="medical",
            license="CC-BY-NC-4.0",
            opt_in=True,
            robots_or_tos_ok=True,
        ),
        CandidateSource(
            source_id="src-missing-license",
            name="Unlicensed Forum",
            domain="gaming",
            license=None,
            opt_in=True,
            robots_or_tos_ok=True,
        ),
        CandidateSource(
            source_id="src-private",
            name="Internal Clinic Notes",
            domain="medical",
            license="CC0",
            opt_in=True,
            robots_or_tos_ok=True,
            private_domain=True,
        ),
        CandidateSource(
            source_id="src-proprietary",
            name="Commercial Textbook",
            domain="medical",
            license="MIT",
            opt_in=True,
            robots_or_tos_ok=True,
            proprietary=True,
        ),
        CandidateSource(
            source_id="src-user-only",
            name="Manual Upload",
            domain="legal",
            license="public-domain",
            opt_in=True,
            robots_or_tos_ok=True,
            user_supplied_only=True,
        ),
    ]

    plan = separate_data_sources(sources)
    assert [s.source_id for s in plan.permitted_collectible] == ["src-ccby", "src-mit"]
    assert all(
        s.classification == SourceClassification.PERMITTED_COLLECTIBLE
        for s in plan.permitted_collectible
    )
    user_ids = {s.source_id for s in plan.user_supplied_required}
    assert user_ids == {
        "src-no-optin",
        "src-no-tos",
        "src-nc",
        "src-missing-license",
        "src-private",
        "src-proprietary",
        "src-user-only",
    }
    by_id = {s.source_id: s for s in plan.user_supplied_required}
    assert "missing_opt_in" in by_id["src-no-optin"].reasons
    assert "missing_robots_or_tos_approval" in by_id["src-no-tos"].reasons
    assert "unapproved_license:cc-by-nc-4.0" in by_id["src-nc"].reasons
    assert "missing_license" in by_id["src-missing-license"].reasons
    assert "private_domain" in by_id["src-private"].reasons
    assert "proprietary" in by_id["src-proprietary"].reasons
    assert "user_supplied_only" in by_id["src-user-only"].reasons
    assert classify_data_source(sources[0]).classification == (
        SourceClassification.PERMITTED_COLLECTIBLE
    )


def test_dedup_quarantines_within_split_and_blocks_cross_split_leakage() -> None:
    base_source = (
        "Please administer fifty milligrams of the prescribed antibiotic twice daily after meals"
    )
    near_dup_source = (
        "Please administer fifty milligrams of the prescribed antibiotic twice daily after dinner"
    )
    nfc_text = unicodedata.normalize("NFC", "Tiến trình kiểm thử hoàn tất")
    nfd_text = unicodedata.normalize("NFD", "Tiến trình kiểm thử hoàn tất")

    report = deduplicate_and_guard_splits(
        [
            TranslationPair(
                pair_id="t1",
                source_text=base_source,
                target_text="Vui lòng dùng năm mươi miligam kháng sinh theo đơn mỗi ngày hai lần sau ăn.",
                split="train",
            ),
            TranslationPair(
                pair_id="t2",
                source_text=base_source,
                target_text="Vui lòng dùng năm mươi miligam kháng sinh theo đơn mỗi ngày hai lần sau ăn.",
                split="train",
            ),
            TranslationPair(
                pair_id="t3",
                source_text=near_dup_source,
                target_text="Vui lòng dùng năm mươi miligam kháng sinh theo đơn mỗi ngày hai lần sau bữa tối.",
                split="train",
            ),
            TranslationPair(
                pair_id="t4",
                source_text="   ",
                target_text="empty source",
                split="train",
            ),
            TranslationPair(
                pair_id="t5",
                source_text="Unicode normalization test phrase one two three",
                target_text=nfc_text,
                rejected_text=nfd_text,
                split="train",
            ),
            TranslationPair(
                pair_id="t6",
                source_text="Server restarted after configuration reload succeeded cleanly",
                target_text="Máy chủ đã khởi động lại thành công.",
                rejected_text="Máy chủ bị tắt đột ngột.",
                split="train",
            ),
            TranslationPair(
                pair_id="t7",
                source_text="Server restarted after configuration reload succeeded cleanly",
                target_text="Máy chủ bị tắt đột ngột.",
                rejected_text="Máy chủ đã khởi động lại thành công.",
                split="train",
            ),
            TranslationPair(
                pair_id="v1",
                source_text="Completely separate validation sentence covering database backup rotation",
                target_text="Câu kiểm định hoàn toàn tách biệt về luân chuyển sao lưu cơ sở dữ liệu.",
                split="val",
            ),
            TranslationPair(
                pair_id="h1",
                source_text="HOLDOUT_SECRET_SENTENCE alpha beta gamma delta epsilon zeta eta theta",
                target_text="Câu giữ lại bí mật không được phép rò rỉ.",
                split="holdout",
            ),
        ]
    )

    assert [p.pair_id for p in report.accepted_train] == ["t1", "t6"]
    assert [p.pair_id for p in report.accepted_val] == ["v1"]
    assert [p.pair_id for p in report.accepted_holdout] == ["h1"]
    assert report.reversed_pair_count == 1
    assert report.split_leakage_count == 0

    reasons = {item.pair_id: item.reason for item in report.quarantined}
    assert reasons["t2"] == "exact_duplicate"
    assert reasons["t3"] in {"near_duplicate_jaccard", "near_duplicate_simhash"}
    assert reasons["t4"] == "empty_text"
    assert reasons["t5"] == "identical_normalized_preference"
    assert reasons["t7"] == "reversed_preference_conflict"

    exported = json.dumps(report.to_export_dict(), ensure_ascii=False)
    assert "HOLDOUT_SECRET_SENTENCE" not in exported
    assert report.to_export_dict()["accepted_holdout_count"] == 1

    # Exact cross-split leak with NFD/NFC mismatch must fail closed without exposing holdout text
    holdout_secret = "Secret holdout clinical guideline sentence ninety two"
    with pytest.raises(SplitLeakageError) as exc_exact:
        deduplicate_and_guard_splits(
            [
                TranslationPair(
                    pair_id="t-leak",
                    source_text=unicodedata.normalize("NFC", f"  {holdout_secret}  "),
                    target_text="Bản dịch huấn luyện.",
                    split="train",
                ),
                TranslationPair(
                    pair_id="h-leak",
                    source_text=unicodedata.normalize("NFD", holdout_secret),
                    target_text="Bản dịch giữ lại.",
                    split="holdout",
                ),
            ]
        )
    assert isinstance(exc_exact.value, ValueError)
    assert "holdout" in str(exc_exact.value)
    assert holdout_secret not in str(exc_exact.value)

    # Near-duplicate leak against val/holdout must also fail closed
    with pytest.raises(SplitLeakageError) as exc_near:
        deduplicate_and_guard_splits(
            [
                TranslationPair(
                    pair_id="t-near",
                    source_text=base_source,
                    target_text="target one",
                    split="train",
                ),
                TranslationPair(
                    pair_id="h-near",
                    source_text=near_dup_source,
                    target_text="target two",
                    split="holdout",
                ),
            ]
        )
    assert exc_near.value.split_pair == "train/holdout"
    assert near_dup_source not in str(exc_near.value)


def test_dual_metric_evaluation_verdicts() -> None:
    # Missing general metric -> UNVERIFIED
    unverified = evaluate_dual_translation_metrics(
        domain_baseline=0.60,
        domain_candidate=0.72,
        general_baseline=0.80,
        general_candidate=None,
    )
    assert unverified.verdict == DualMetricVerdict.UNVERIFIED

    # Domain rises, general drops past 0.01 tolerance -> REGRESSION_DETECTED
    regressed = evaluate_dual_translation_metrics(
        domain_baseline=0.60,
        domain_candidate=0.75,
        general_baseline=0.80,
        general_candidate=0.785,
        max_general_regression=0.01,
    )
    assert regressed.verdict == DualMetricVerdict.REGRESSION_DETECTED

    # Domain rises, general drop right at tolerance boundary (0.01) -> IMPROVED
    improved = evaluate_dual_translation_metrics(
        domain_baseline=0.60,
        domain_candidate=0.65,
        general_baseline=0.80,
        general_candidate=0.79,
        max_general_regression=0.01,
    )
    assert improved.verdict == DualMetricVerdict.IMPROVED
    assert improved.domain_delta == pytest.approx(0.05)
    assert improved.general_delta == pytest.approx(-0.01)

    # Flat domain, general within tolerance -> NO_IMPROVEMENT
    flat = evaluate_dual_translation_metrics(
        domain_baseline=0.60,
        domain_candidate=0.60,
        general_baseline=0.80,
        general_candidate=0.795,
    )
    assert flat.verdict == DualMetricVerdict.NO_IMPROVEMENT

    # Domain drops, general holds -> WORSE
    worse = evaluate_dual_translation_metrics(
        domain_baseline=0.60,
        domain_candidate=0.58,
        general_baseline=0.80,
        general_candidate=0.80,
    )
    assert worse.verdict == DualMetricVerdict.WORSE

    # Non-finite score fails closed
    with pytest.raises(ValueError):
        evaluate_dual_translation_metrics(
            domain_baseline=math.nan,
            domain_candidate=0.60,
            general_baseline=0.80,
            general_candidate=0.80,
        )


def test_project_scoped_atomic_persistence_and_isolation(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-a", "Project Alpha")
    ws_b, pid_b = _make_project(tmp_path, "proj-b", "Project Beta")

    example = DomainExample(
        case_id="ex-1",
        source_text="Hyperkalemia warning sign",
        expected_text="Dấu hiệu cảnh báo tăng kali máu",
        approved=True,
        split="train",
    )
    session = confirm_domain(
        present_domain_examples(create_domain_confirmation("medical"), [example]),
        user_confirmed=True,
        confirmed_by="lead",
    )
    proposal = build_translation_data_proposal(
        ws_a,
        expected_project_id=pid_a,
        failure_records=[
            TranslationFailureRecord(
                case_id="ex-1",
                source_text="Hyperkalemia warning sign",
                expected_text="Dấu hiệu cảnh báo tăng kali máu",
                actual_text="Cảnh báo kali",
                error_tags=("terminology",),
                domain_hint="medical",
                status="approved",
                split="train",
            ),
            TranslationFailureRecord(
                case_id="h-secret",
                source_text="TOP_SECRET_HOLDOUT_TEXT_1234",
                expected_text="hidden",
                actual_text="hidden",
                error_tags=("terminology",),
                domain_hint="medical",
                status="approved",
                split="holdout",
            ),
        ],
        domain_confirmation=session,
        candidate_sources=[
            CandidateSource(
                source_id="s-open",
                name="Public Terms",
                domain="medical",
                license="CC0",
                opt_in=True,
                robots_or_tos_ok=True,
            ),
            CandidateSource(
                source_id="s-priv",
                name="Hospital EHR",
                domain="medical",
                private_domain=True,
            ),
        ],
        candidate_pairs=[
            TranslationPair(
                pair_id="p1",
                source_text="Hyperkalemia requires prompt electrocardiogram monitoring",
                target_text="Tăng kali máu cần theo dõi điện tâm đồ kịp thời.",
                split="train",
            ),
            TranslationPair(
                pair_id="h1",
                source_text="TOP_SECRET_HOLDOUT_PAIR_9999 distinct clinical phrasing check",
                target_text="Kiểm tra holdout riêng biệt.",
                split="holdout",
            ),
        ],
        evaluation=evaluate_dual_translation_metrics(
            domain_baseline=0.70,
            domain_candidate=0.76,
            general_baseline=0.82,
            general_candidate=0.818,
        ),
    )

    saved_path = save_advisor_proposal(ws_a, expected_project_id=pid_a, proposal=proposal)
    assert saved_path == ws_a.resolve() / ADVISOR_LEDGER_SUBDIR / f"{pid_a}.json"
    loaded = load_advisor_proposal(ws_a, expected_project_id=pid_a)
    assert loaded is not None
    assert loaded["project_id"] == pid_a
    assert loaded["evaluation"]["verdict"] == "IMPROVED"
    assert loaded["split_report"]["accepted_holdout_count"] == 1

    raw_text = saved_path.read_text(encoding="utf-8")
    assert "TOP_SECRET_HOLDOUT_TEXT_1234" not in raw_text
    assert "TOP_SECRET_HOLDOUT_PAIR_9999" not in raw_text

    # Cross-project read/write must fail closed
    with pytest.raises(ProjectGateError) as exc_mismatch:
        save_advisor_proposal(ws_b, expected_project_id=pid_b, proposal=proposal)
    assert exc_mismatch.value.code == "project_mismatch"

    with pytest.raises(ProjectGateError):
        advisor_ledger_path(ws_b, expected_project_id=pid_a)

    # Symlink target must fail closed
    target_b = advisor_ledger_path(ws_b, expected_project_id=pid_b)
    target_b.parent.mkdir(parents=True, exist_ok=True)
    target_b.symlink_to(saved_path)
    with pytest.raises(ProjectGateError):
        load_advisor_proposal(ws_b, expected_project_id=pid_b)
