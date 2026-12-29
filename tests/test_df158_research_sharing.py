"""Tests for DF-158 voluntary local-only sanitized research sharing bundles."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.memory import research_sharing as rs
from dataforge_workbench.memory.research_memory import (
    ErrorClass,
    ExperimentConditions,
    ExperimentOutcome,
    ExperimentRecord,
    ExperimentSource,
)
from dataforge_workbench.memory.research_sharing import (
    SHARE_BUNDLE_FORMAT,
    SHARE_BUNDLE_SCHEMA_VERSION,
    SHARE_EXPORT_DIR_NAME,
    SHARE_EXPORT_INDEX_NAME,
    ReceivedBundleInspection,
    RetryRecommendation,
    ShareBundlePreview,
    ShareExportError,
    ShareRedactionError,
    VerificationTier,
    build_share_preview,
    confirm_and_export_bundle,
    inspect_received_bundle,
)

# Synthetic fixtures constructed via concatenation to keep test source clean.
_FAKE_POSIX_USER = "/Users/" + "example_user/proj"
_FAKE_LINUX_USER = "/home/" + "example_dev/work"
_FAKE_WIN_USER = "C:\\Users\\" + "example_win\\proj"
_FAKE_EMAIL = "researcher" + "@" + "example.org"
_FAKE_PRIVATE_IP = "192.168." + "1.42"
_FAKE_TAILSCALE_IP = "100.64." + "12.9"
_FAKE_TS_HOST = "node-lab.tail1234." + "ts.net"
_FAKE_SK_TOKEN = "sk-" + "ExampleSyntheticToken1234567890"
_FAKE_GH_TOKEN = "ghp_" + "ExampleSynthetic1234567890abcd"
_FAKE_HF_TOKEN = "hf_" + "SyntheticToken987654"
_FAKE_UNCLOSED_KEY = "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEfakebodyonly"
_FAKE_MINISIGN_HEADER = "untrusted comment: test\nminisign encrypted " + "secret key"


def _make_record(
    record_id: str,
    *,
    outcome: ExperimentOutcome = ExperimentOutcome.BETTER,
    hypothesis: str = "Rank-16 LoRA improves F1 on clean eval set",
    hypothesis_falsified: bool = False,
    error_class: ErrorClass = ErrorClass.NONE,
    metrics: dict[str, Any] | None = None,
    hardware_label: str = "M3 Max 36GB",
    vram_mb: int | None = 36864,
    dataset_version: str = "ja-vi-v3",
    base_model_id: str = "org/qwen-7b",
    baseline_ref: str = "base-run-001",
    extra: dict[str, Any] | None = None,
    comparability_limits: tuple[str, ...] = ("Single random seed",),
    evidence_refs: tuple[str, ...] = ("eval:run-101/summary.json",),
) -> ExperimentRecord:
    return ExperimentRecord(
        record_id=record_id,
        project_id="proj-alpha",
        source=ExperimentSource.STUDIO,
        hypothesis=hypothesis,
        outcome=outcome,
        method_tags=("lora", "r16"),
        conditions=ExperimentConditions(
            hardware_label=hardware_label,
            vram_mb=vram_mb,
            dataset_version=dataset_version,
            base_model_id=base_model_id,
            baseline_ref=baseline_ref,
            extra=extra or {},
        ),
        metrics=metrics if metrics is not None else {"f1": 0.84, "loss": 0.31, "converged": True},
        error_class=error_class,
        hypothesis_falsified=hypothesis_falsified,
        evidence_refs=evidence_refs,
        recorded_at="2026-12-01T10:00:00Z",
        agent_id="agent-local",
        comparability_limits=comparability_limits,
    )


def test_negative_worse_result_sharing_preserves_scientific_fields(tmp_path: Path) -> None:
    worse_rec = _make_record(
        "exp-worse-01",
        outcome=ExperimentOutcome.WORSE,
        hypothesis="Dropping warmup degrades convergence on noisy subtitles",
        hypothesis_falsified=True,
        metrics={"f1": 0.61, "loss": 0.88, "regressed": True, "notes": "drop-non-numeric"},
        comparability_limits=("Tested only on short clips",),
    )

    preview_a = build_share_preview(
        [worse_rec],
        control_summaries={"exp-worse-01": "warmup=10% cosine schedule baseline"},
        limitations={"exp-worse-01": ("Not repeated at lr=1e-5",)},
    )
    preview_b = build_share_preview(
        [worse_rec],
        control_summaries={"exp-worse-01": "warmup=10% cosine schedule baseline"},
        limitations={"exp-worse-01": ("Not repeated at lr=1e-5",)},
    )

    assert preview_a.preview_digest == preview_b.preview_digest
    assert preview_a.contains_negative_results is True
    assert preview_a.verification_tiers == (VerificationTier.AUTHOR_REPORTED.value,)
    assert len(preview_a.records) == 1
    shared = preview_a.records[0]
    assert shared["outcome"] == ExperimentOutcome.WORSE.value
    assert shared["hypothesis_falsified"] is True
    assert shared["control_summary"] == "warmup=10% cosine schedule baseline"
    assert shared["metrics"] == {"f1": 0.61, "loss": 0.88, "regressed": True}
    assert shared["limitations"] == ["Tested only on short clips", "Not repeated at lr=1e-5"]
    assert shared["verification_tier"] == VerificationTier.AUTHOR_REPORTED.value
    assert "project_id" not in shared
    assert "agent_id" not in shared

    res = confirm_and_export_bundle(
        tmp_path,
        preview_a,
        confirmed=True,
        expected_digest=preview_a.preview_digest,
        actor_kind="human",
    )
    assert res.exported is True
    assert res.bundle_path is not None and res.bundle_path.exists()
    loaded = json.loads(res.bundle_path.read_text(encoding="utf-8"))
    assert loaded["bundle_sha256"] == preview_a.preview_digest
    assert loaded["records"][0]["outcome"] == "WORSE"


def test_cancel_or_decline_writes_zero_files(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    rec = _make_record("exp-cancel-01")
    preview = build_share_preview([rec])

    result = confirm_and_export_bundle(
        workspace,
        preview,
        confirmed=False,
        expected_digest=preview.preview_digest,
        actor_kind="human",
    )

    assert result.exported is False
    assert result.status == "cancelled"
    assert result.bundle_path is None
    assert result.exported_record_ids == ()
    assert list(workspace.rglob("*")) == []


def test_single_record_selection_exports_only_that_record(tmp_path: Path) -> None:
    rec_a = _make_record("exp-a")
    rec_b = _make_record("exp-b", outcome=ExperimentOutcome.WORSE, hypothesis_falsified=True)
    # Build preview with only rec_b even though project has multiple records.
    preview = build_share_preview([rec_b])
    assert preview.selected_record_ids == ("exp-b",)

    res = confirm_and_export_bundle(
        tmp_path,
        preview,
        confirmed=True,
        expected_digest=preview.preview_digest,
        actor_kind="human",
    )
    assert res.exported_record_ids == ("exp-b",)
    assert res.bundle_path is not None
    bundle = json.loads(res.bundle_path.read_text(encoding="utf-8"))
    assert [r["record_id"] for r in bundle["records"]] == ["exp-b"]
    index = json.loads((tmp_path / SHARE_EXPORT_DIR_NAME / SHARE_EXPORT_INDEX_NAME).read_text(encoding="utf-8"))
    assert len(index["exports"]) == 1
    assert index["exports"][0]["record_ids"] == ["exp-b"]
    assert rec_a.record_id not in res.bundle_path.read_text(encoding="utf-8")


def test_digest_mismatch_and_tampered_preview_rejected(tmp_path: Path) -> None:
    rec = _make_record("exp-digest-01")
    preview = build_share_preview([rec])

    with pytest.raises(ShareExportError, match="digest mismatch"):
        confirm_and_export_bundle(
            tmp_path,
            preview,
            confirmed=True,
            expected_digest="0" * 64,
            actor_kind="human",
        )
    assert list(tmp_path.rglob("*")) == []

    tampered_preview = ShareBundlePreview(
        schema_version=preview.schema_version,
        bundle_format=preview.bundle_format,
        selected_record_ids=preview.selected_record_ids,
        include_fields=preview.include_fields,
        redactions_applied=preview.redactions_applied,
        contains_negative_results=preview.contains_negative_results,
        verification_tiers=preview.verification_tiers,
        preview_digest=preview.preview_digest,
        canonical_payload_json=preview.canonical_payload_json.replace("0.84", "0.99"),
    )
    with pytest.raises(ShareExportError, match="integrity check"):
        confirm_and_export_bundle(
            tmp_path,
            tampered_preview,
            confirmed=True,
            expected_digest=preview.preview_digest,
            actor_kind="human",
        )
    assert list(tmp_path.rglob("*")) == []


@pytest.mark.parametrize("actor", ["agent", "assistant", "system", "auto", "", "HUMAN"])
def test_non_human_actor_export_rejected(tmp_path: Path, actor: str) -> None:
    preview = build_share_preview([_make_record("exp-actor-01")])
    with pytest.raises(ShareExportError, match="human"):
        confirm_and_export_bundle(
            tmp_path,
            preview,
            confirmed=True,
            expected_digest=preview.preview_digest,
            actor_kind=actor,
        )
    assert list(tmp_path.rglob("*")) == []


def test_export_dir_escape_and_symlink_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    preview = build_share_preview([_make_record("exp-safe-01")])

    with pytest.raises(ShareExportError, match="inside the workspace"):
        confirm_and_export_bundle(
            workspace,
            preview,
            confirmed=True,
            expected_digest=preview.preview_digest,
            actor_kind="human",
            export_dir=outside,
        )

    mem_dir = workspace / "memory"
    mem_dir.mkdir()
    link_dir = mem_dir / "share_exports"
    link_dir.symlink_to(outside)
    with pytest.raises((ShareExportError, ValueError)):
        confirm_and_export_bundle(
            workspace,
            preview,
            confirmed=True,
            expected_digest=preview.preview_digest,
            actor_kind="human",
        )


def test_strips_secrets_paths_emails_ips_holdout_and_raw_rows() -> None:
    raw_record: dict[str, Any] = {
        "record_id": "exp-dirty-01",
        "source": "studio",
        "hypothesis": (
            f"Run at {_FAKE_POSIX_USER} and {_FAKE_LINUX_USER} and {_FAKE_WIN_USER} "
            f"by {_FAKE_EMAIL} on {_FAKE_PRIVATE_IP}, {_FAKE_TAILSCALE_IP}, {_FAKE_TS_HOST} "
            f"using {_FAKE_SK_TOKEN} {_FAKE_GH_TOKEN} {_FAKE_HF_TOKEN}"
        ),
        "outcome": "WORSE",
        "hypothesis_falsified": True,
        "conditions": {
            "hardware_label": f"host {_FAKE_PRIVATE_IP}",
            "vram_mb": 24576,
            "dataset_version": "v2",
            "base_model_id": "org/qwen-7b",
            "api_key": _FAKE_SK_TOKEN,
            "extra": {"model_family": "qwen", "dataset_domain": "subtitles", "eval_metric": "f1"},
        },
        "metrics": {
            "f1": 0.72,
            "ok": False,
            "api_key": 123,
            "raw_rows": [{"text": "private row"}],
            "note": _FAKE_EMAIL,
        },
        "raw_dataset_rows": [{"input": "secret training sample"}],
        "holdout_texts": ["never share this holdout"],
        "transcript": "full private chat transcript",
        "evidence_refs": [
            f"{_FAKE_POSIX_USER}/run.log",
            "holdout/eval_split.jsonl",
            "eval:clean/summary.json",
        ],
        "limitations": [f"Contact {_FAKE_EMAIL} at {_FAKE_TS_HOST}"],
    }

    preview = build_share_preview([raw_record])
    serialized = preview.canonical_payload_json

    for forbidden in (
        _FAKE_POSIX_USER,
        _FAKE_LINUX_USER,
        _FAKE_WIN_USER,
        _FAKE_EMAIL,
        _FAKE_PRIVATE_IP,
        _FAKE_TAILSCALE_IP,
        _FAKE_TS_HOST,
        _FAKE_SK_TOKEN,
        _FAKE_GH_TOKEN,
        _FAKE_HF_TOKEN,
        "private row",
        "secret training sample",
        "never share this holdout",
        "full private chat transcript",
        "holdout/eval_split.jsonl",
    ):
        assert forbidden not in serialized

    rec = preview.records[0]
    assert rec["metrics"] == {"f1": 0.72, "ok": False}
    assert rec["evidence_refs"] == ["[REDACTED_PATH]", "eval:clean/summary.json"]
    assert "local_path" in preview.redactions_applied
    assert "email" in preview.redactions_applied
    assert "private_ip" in preview.redactions_applied
    assert "secret_token" in preview.redactions_applied
    assert "stripped_sensitive_key" in preview.redactions_applied


def test_fail_closed_on_memory_dump_disallowed_fields_and_unredactable_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dump = {
        "schema_version": 1,
        "records": [],
        "proposals": [],
        "seen_proposal_keys": ["a::b"],
    }
    with pytest.raises(ShareRedactionError, match="memory dump"):
        build_share_preview(dump)  # type: ignore[arg-type]
    with pytest.raises(ShareRedactionError, match="memory dump"):
        build_share_preview([dump])

    rec = _make_record("exp-clean-01")
    with pytest.raises(ShareRedactionError, match="not permitted"):
        build_share_preview([rec], include_fields=("conditions", "holdout_texts"))

    with pytest.raises(ShareRedactionError, match="Unclosed private key"):
        build_share_preview([{"record_id": "exp-k1", "outcome": "WORSE", "hypothesis": _FAKE_UNCLOSED_KEY}])

    with pytest.raises(ShareRedactionError, match="Minisign"):
        build_share_preview([{"record_id": "exp-k2", "outcome": "WORSE", "hypothesis": _FAKE_MINISIGN_HEADER}])

    # Simulate a redaction bug that leaves a residual secret behind -> must fail closed.
    monkeypatch.setattr(rs, "_redact_text", lambda text, _cats: text)
    leaky = {
        "record_id": "exp-leaky",
        "outcome": "NO_IMPROVEMENT",
        "hypothesis": f"token leaked {_FAKE_SK_TOKEN}",
    }
    with pytest.raises(ShareRedactionError, match="Residual sensitive pattern"):
        build_share_preview([leaky])


def test_receiver_inspection_conditions_match_and_verification_tier_distinction(tmp_path: Path) -> None:
    rec = _make_record(
        "exp-repro-01",
        hardware_label="RTX 4090 24GB",
        vram_mb=24576,
        dataset_version="ja-vi-v3",
        base_model_id="org/qwen-7b",
        extra={"model_family": "qwen", "dataset_domain": "subtitles", "eval_metric": "f1"},
        metrics={"f1": 0.86, "loss": 0.28},
    )

    repro_preview = build_share_preview(
        [rec],
        verification_tiers={"exp-repro-01": VerificationTier.INDEPENDENT_REPRODUCED},
    )
    export_res = confirm_and_export_bundle(
        tmp_path,
        repro_preview,
        confirmed=True,
        expected_digest=repro_preview.preview_digest,
        actor_kind="human",
    )
    assert export_res.bundle_path is not None
    repro_bundle = json.loads(export_res.bundle_path.read_text(encoding="utf-8"))

    local_match = {
        "hardware_label": "RTX 4090 24GB",
        "vram_mb": 24576,
        "dataset_version": "ja-vi-v3",
        "base_model_id": "org/qwen-7b",
        "model_family": "qwen",
        "dataset_domain": "subtitles",
        "eval_metric": "f1",
    }
    inspected_repro = inspect_received_bundle(repro_bundle, local_conditions=local_match)
    assert inspected_repro.valid is True
    assert inspected_repro.checksum_valid is True
    assert inspected_repro.author_reported_only is False
    assert inspected_repro.condition_mismatches == ()
    assert inspected_repro.retry_recommendation == RetryRecommendation.CONDITIONS_MATCH
    assert inspected_repro.auto_execute is False

    # Same conditions, but AUTHOR_REPORTED tier -> warns & suggests reproduce first.
    author_preview = build_share_preview([rec])
    inspected_author = inspect_received_bundle(
        author_preview.to_bundle_dict(),
        local_conditions=local_match,
    )
    assert inspected_author.valid is True
    assert inspected_author.author_reported_only is True
    assert inspected_author.retry_recommendation == RetryRecommendation.SUGGEST_REPRODUCE_FIRST
    assert any("AUTHOR_REPORTED" in w for w in inspected_author.warnings)
    assert any(m["field"] == "verification_tier" for m in inspected_author.condition_mismatches)
    assert inspected_author.auto_execute is False


def test_receiver_inspection_mismatch_detection_and_not_applicable() -> None:
    rec = _make_record(
        "exp-src-01",
        hardware_label="RTX 4090 24GB",
        vram_mb=24576,
        dataset_version="ja-vi-v3",
        base_model_id="org/qwen-7b",
        extra={"model_family": "qwen", "dataset_domain": "subtitles", "eval_metric": "f1"},
        metrics={"f1": 0.85},
    )
    bundle = build_share_preview(
        [rec],
        verification_tiers={"exp-src-01": VerificationTier.INDEPENDENT_REPRODUCED},
    ).to_bundle_dict()

    # Hardware + eval_metric mismatch -> SUGGEST_REPRODUCE_FIRST.
    diff_hw = inspect_received_bundle(
        bundle,
        local_conditions={
            "hardware_label": "M3 Max 36GB",
            "vram_mb": 36864,
            "dataset_version": "ja-vi-v3",
            "base_model_id": "org/qwen-7b",
            "model_family": "qwen",
            "dataset_domain": "subtitles",
            "eval_metric": "bleu",
        },
    )
    assert diff_hw.valid is True
    assert diff_hw.retry_recommendation == RetryRecommendation.SUGGEST_REPRODUCE_FIRST
    fields_hw = {m["field"] for m in diff_hw.condition_mismatches}
    assert {"hardware", "eval_metric"}.issubset(fields_hw)
    assert diff_hw.auto_execute is False

    # Model family + dataset domain mismatch -> NOT_APPLICABLE.
    diff_domain = inspect_received_bundle(
        bundle,
        local_conditions={
            "hardware_label": "RTX 4090 24GB",
            "model_family": "whisper",
            "dataset_domain": "medical-imaging",
            "eval_metric": "wer",
        },
    )
    assert diff_domain.valid is True
    assert diff_domain.retry_recommendation == RetryRecommendation.NOT_APPLICABLE
    fields_domain = {m["field"] for m in diff_domain.condition_mismatches}
    assert {"model_family", "dataset_domain", "eval_metric"}.issubset(fields_domain)
    assert diff_domain.auto_execute is False


def test_tampered_bundle_and_invalid_structures_rejected() -> None:
    rec = _make_record("exp-tamper-01")
    bundle = build_share_preview([rec]).to_bundle_dict()

    tampered_metric = json.loads(json.dumps(bundle))
    tampered_metric["records"][0]["metrics"]["f1"] = 0.99
    res_metric = inspect_received_bundle(tampered_metric, local_conditions={})
    assert res_metric.valid is False
    assert res_metric.checksum_valid is False
    assert res_metric.retry_recommendation == RetryRecommendation.INVALID_BUNDLE
    assert res_metric.auto_execute is False

    missing_sha = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    res_missing = inspect_received_bundle(missing_sha, local_conditions={})
    assert res_missing.valid is False
    assert res_missing.retry_recommendation == RetryRecommendation.INVALID_BUNDLE

    bad_schema = json.loads(json.dumps(bundle))
    bad_schema["schema_version"] = SHARE_BUNDLE_SCHEMA_VERSION + 99
    res_schema = inspect_received_bundle(bad_schema, local_conditions={})
    assert res_schema.valid is False
    assert res_schema.retry_recommendation == RetryRecommendation.INVALID_BUNDLE
    assert bad_schema["bundle_format"] == SHARE_BUNDLE_FORMAT

    with pytest.raises(ValueError, match="auto_execute"):
        ReceivedBundleInspection(
            valid=True,
            checksum_valid=True,
            bundle_sha256="a" * 64,
            record_ids=("exp-1",),
            verification_tiers=(VerificationTier.INDEPENDENT_REPRODUCED.value,),
            author_reported_only=False,
            negative_result_count=0,
            condition_mismatches=(),
            warnings=(),
            validation_errors=(),
            record_assessments=(),
            retry_recommendation=RetryRecommendation.CONDITIONS_MATCH,
            auto_execute=True,
        )


def test_module_has_zero_network_imports() -> None:
    source_path = Path(rs.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    forbidden_modules = {"urllib", "http", "socket", "ssl", "requests", "httpx", "aiohttp"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert imported.isdisjoint(forbidden_modules)
