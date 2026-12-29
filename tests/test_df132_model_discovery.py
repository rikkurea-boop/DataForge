"""Unit tests for DF-132 (R11): model discovery, freshness, license, hardware fit, provenance & offline honesty."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dataforge_workbench.impact.hardware_matrix import HardwareCapabilityRecord
from dataforge_workbench.impact.verification_scope import build_verification_scope
from dataforge_workbench.studio.huggingface import HuggingFaceHubClient
from dataforge_workbench.studio.model_discovery import (
    ModelCandidate,
    TargetHostProfile,
    classify_freshness,
    classify_license,
    compare_against_baseline,
    discover_models,
    evaluate_candidate,
    evaluate_hardware_fit,
    evaluate_provenance,
    load_discovery_cache,
    save_discovery_cache,
)

GIB = 1024**3
SHA_A = "a" * 40
SHA_B = "b" * 40
DIGEST_1 = "1" * 64
DIGEST_2 = "2" * 64
NOW = datetime(2026, 12, 28, 12, 0, 0, tzinfo=UTC)


def _iso(delta_hours: float = 0.0) -> str:
    return (NOW + timedelta(hours=delta_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_scope(
    *,
    model_id: str = "org/model-a",
    model_sha256: str = DIGEST_1,
    split: str = "dev",
    verdict: str = "PASS",
    sample_count: int = 200,
) -> dict:
    evidence_refs = (
        [{"id": "eval-1", "kind": "eval_report", "sha256": hashlib.sha256(b"ok").hexdigest()}]
        if verdict == "PASS"
        else []
    )
    return build_verification_scope(
        method="paired_eval",
        inputs=[{"role": "dev_set", "path_or_id": f"ds/{split}.jsonl", "sha256": DIGEST_2}],
        versions={
            "app_version": "1.4.1",
            "model_id": model_id,
            "model_sha256": model_sha256,
            "dataset_version": "2026.12",
            "evaluator_version": "1.0.0",
        },
        assumptions=["same_prompt_template"],
        sample_count=sample_count,
        split=split,
        holdout_isolated=True,
        not_checked=["held_out_private_test"],
        verdict=verdict,
        evidence_refs=evidence_refs,
    )


def _base_host(*, vram_gb: int | None = 12, ram_gb: int | None = 32, unified: bool = False) -> TargetHostProfile:
    return TargetHostProfile(
        host_id="workstation-1",
        vram_bytes=None if vram_gb is None else vram_gb * GIB,
        ram_bytes=None if ram_gb is None else ram_gb * GIB,
        unified_memory=unified,
        context_tokens=4096,
        runtime_version="llama.cpp-b4000",
        concurrent_slots=1,
        kv_cache_dtype="f16",
    )


# ---------------------------------------------------------------------------
# Freshness & timestamps
# ---------------------------------------------------------------------------


def test_freshness_fresh_stale_and_unknown():
    fresh = classify_freshness(_iso(-12), now=NOW, max_age_hours=168)
    assert fresh["freshness"] == "fresh"
    assert fresh["age_hours"] == 12.0
    assert fresh["offline"] is False
    assert fresh["warnings"] == []

    stale = classify_freshness(_iso(-200), now=NOW, max_age_hours=168)
    assert stale["freshness"] == "stale"
    assert stale["age_hours"] == 200.0
    assert "catalog_stale" in stale["warnings"]

    missing = classify_freshness(None, now=NOW)
    assert missing["freshness"] == "unknown"
    assert missing["age_hours"] is None
    assert "checked_at_missing_or_invalid" in missing["warnings"]

    naive = classify_freshness("2026-12-28T10:00:00", now=NOW)
    assert naive["freshness"] == "unknown"

    future = classify_freshness(_iso(+5), now=NOW)
    assert future["freshness"] == "unknown"
    assert "checked_at_in_future" in future["warnings"]


def test_freshness_offline_never_claims_fresh():
    recent_offline = classify_freshness(_iso(-1), now=NOW, max_age_hours=168, offline=True)
    assert recent_offline["freshness"] == "stale"
    assert recent_offline["offline"] is True
    assert "offline_mode" in recent_offline["warnings"]

    missing_offline = classify_freshness(None, now=NOW, offline=True)
    assert missing_offline["freshness"] == "unknown"
    assert missing_offline["offline"] is True


# ---------------------------------------------------------------------------
# License classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_license", "expected_category", "expected_commercial"),
    [
        ("apache-2.0", "permissive", True),
        ("MIT", "permissive", True),
        ("BSD-3-Clause", "permissive", True),
        ("cc-by-4.0", "permissive", True),
        ("cc-by-nc-4.0", "non_commercial", False),
        ("qwen-research", "non_commercial", False),
        ("research-only", "non_commercial", False),
        ("agpl-3.0", "restrictive", None),
        ("gpl-3.0", "restrictive", None),
        ("llama3.1", "restrictive", None),
        ("gemma", "restrictive", None),
        ("qwen", "restrictive", None),
        ("other", "restrictive", None),
        (None, "unknown", None),
        ("", "unknown", None),
        ("unknown", "unknown", None),
        ("acme-bespoke-1.0", "unknown", None),
        (["apache-2.0", "cc-by-nc-4.0"], "non_commercial", False),
        (["mit", "other"], "restrictive", None),
    ],
)
def test_license_classification(raw_license, expected_category, expected_commercial):
    info = classify_license(raw_license)
    assert info["license_category"] == expected_category
    assert info["commercial_use_allowed"] is expected_commercial
    if expected_category != "permissive":
        assert info["warnings"]


def test_gated_permissive_model_adds_warning_and_clears_unconditional_commercial():
    info = classify_license("apache-2.0", gated=True)
    assert info["license_category"] == "permissive"
    assert info["commercial_use_allowed"] is None
    assert "gated_model" in info["warnings"]


# ---------------------------------------------------------------------------
# Hardware fit (estimated vs measured, OOM rejection, out-of-scope params)
# ---------------------------------------------------------------------------


def test_hardware_fit_estimated_oom_and_unknown():
    host = _base_host(vram_gb=8, ram_gb=16)
    huge = ModelCandidate(repo_id="org/big-14b", size_bytes=30 * GIB, gguf_filename="big-Q4_K_M.gguf")
    fit = evaluate_hardware_fit(huge, host)
    assert fit["measurement_basis"] == "estimated"
    assert fit["fit_tier"] == "TOO_LARGE"
    assert fit["fits"] is False
    assert fit["measured_metrics"] is None
    assert "insufficient_memory_estimated" in fit["warnings"]

    small = ModelCandidate(repo_id="org/small-2b", size_bytes=2 * GIB, gguf_filename="small-Q4_K_M.gguf")
    fit_small = evaluate_hardware_fit(small, host)
    assert fit_small["measurement_basis"] == "estimated"
    assert fit_small["fit_tier"] == "FULL_GPU_FIT"
    assert fit_small["fits"] is True
    assert fit_small["quant"] == "Q4_K_M"
    assert fit_small["measured_metrics"] is None

    no_size = ModelCandidate(repo_id="org/unknown-size")
    fit_unknown = evaluate_hardware_fit(no_size, host)
    assert fit_unknown["fit_tier"] == "UNKNOWN"
    assert fit_unknown["fits"] is None

    over_scope = ModelCandidate(repo_id="org/giant-405b", size_bytes=200 * GIB, model_params_b=405.0)
    fit_scope = evaluate_hardware_fit(over_scope, host)
    assert fit_scope["fit_tier"] == "OUT_OF_SCOPE"
    assert fit_scope["fits"] is False
    assert "exceeds_max_params" in fit_scope["warnings"]


def test_hardware_fit_uses_exact_measured_record_only():
    host = _base_host(vram_gb=12, ram_gb=32)
    cand = ModelCandidate(repo_id="org/measured-7b", size_bytes=4 * GIB, gguf_sha256=DIGEST_1)
    exact_record = HardwareCapabilityRecord(
        gguf_sha256=DIGEST_1,
        runtime_version="llama.cpp-b4000",
        machine_profile="workstation-1",
        context_length=4096,
        concurrent_slots=1,
        kv_cache_dtype_requested="f16",
        kv_cache_dtype_effective="f16",
        peak_vram_gb=6.2,
        peak_process_rss_gb=7.1,
        decode_tok_per_s=42.5,
        ttft_ms=110.0,
        verification_status="measured_on_target",
    )
    fit_measured = evaluate_hardware_fit(cand, host, capability_records=[exact_record])
    assert fit_measured["measurement_basis"] == "measured"
    assert fit_measured["fit_tier"] == "FULL_GPU_FIT"
    assert fit_measured["fits"] is True
    assert fit_measured["measured_metrics"]["peak_vram_gb"] == 6.2
    assert fit_measured["measured_metrics"]["decode_tok_per_s"] == 42.5

    # Mismatched context length must refuse to extrapolate and stay "estimated".
    other_host = _base_host(vram_gb=12, ram_gb=32)
    other_host = TargetHostProfile(
        host_id=other_host.host_id,
        vram_bytes=other_host.vram_bytes,
        ram_bytes=other_host.ram_bytes,
        context_tokens=8192,
        runtime_version=other_host.runtime_version,
    )
    fit_est = evaluate_hardware_fit(cand, other_host, capability_records=[exact_record])
    assert fit_est["measurement_basis"] == "estimated"
    assert fit_est["measured_metrics"] is None


# ---------------------------------------------------------------------------
# Provenance validation
# ---------------------------------------------------------------------------


def test_provenance_levels_and_url_safety():
    verified_cand = ModelCandidate(
        repo_id="org/verified-2b",
        revision=SHA_A,
        source_url="https://huggingface.co/org/verified-2b",
        training_provenance={"base_model": "org/base-2b", "datasets": ["org/vi-mt-v2"]},
        source_verified=True,
    )
    prov = evaluate_provenance(verified_cand, revision_pinned=True)
    assert prov["trust_level"] == "verified"
    assert prov["trusted_host"] is True
    assert prov["warnings"] == []

    # Without explicit source_verified or pinned SHA, trust stays "declared".
    declared_cand = ModelCandidate(
        repo_id="org/declared-2b",
        revision="main",
        source_url="https://huggingface.co/org/declared-2b",
        training_provenance={"datasets": ["org/public-mt"]},
    )
    assert evaluate_provenance(declared_cand, revision_pinned=False)["trust_level"] == "declared"

    missing_cand = ModelCandidate(
        repo_id="org/mystery-2b",
        revision=SHA_A,
        source_url="https://huggingface.co/org/mystery-2b",
    )
    prov_missing = evaluate_provenance(missing_cand, revision_pinned=True)
    assert prov_missing["trust_level"] == "missing"
    assert "missing_training_provenance" in prov_missing["warnings"]

    insecure_cand = ModelCandidate(
        repo_id="org/http-2b",
        source_url="http://example.com/model",
        training_provenance={"datasets": ["x"]},
    )
    assert evaluate_provenance(insecure_cand, revision_pinned=False)["trust_level"] == "untrusted"

    cred_cand = ModelCandidate(
        repo_id="org/cred-2b",
        source_url="https://user:secret@huggingface.co/org/cred-2b",
        training_provenance={"datasets": ["x"]},
    )
    assert evaluate_provenance(cred_cand, revision_pinned=False)["trust_level"] == "untrusted"

    unsafe_weights = ModelCandidate(
        repo_id="org/pickle-2b",
        source_url="https://huggingface.co/org/pickle-2b",
        training_provenance={"datasets": ["x"]},
        unsafe_weight_files=("pytorch_model.bin",),
    )
    assert evaluate_provenance(unsafe_weights, revision_pinned=True)["trust_level"] == "untrusted"


# ---------------------------------------------------------------------------
# Verification scope & untested honesty + baseline comparison
# ---------------------------------------------------------------------------


def test_untested_and_tampered_scope_fail_closed():
    untested = evaluate_candidate(
        ModelCandidate(
            repo_id="org/untested-2b",
            checked_at=_iso(-1),
            eval_metrics={"metric_name": "chrF", "score": 99.9},  # unverified claim
        ),
        now=NOW,
    )
    assert untested["eval_status"] == "untested"
    assert untested["measured_metrics"] is None
    assert "candidate_untested" in untested["warnings"]

    tampered_scope = _make_scope()
    tampered_scope["sample_count"] = 9999  # breaks content_sha256
    tampered = evaluate_candidate(
        ModelCandidate(
            repo_id="org/tampered-2b",
            checked_at=_iso(-1),
            verification_scope=tampered_scope,
            eval_metrics={"metric_name": "chrF", "score": 88.0},
        ),
        now=NOW,
    )
    assert tampered["eval_status"] == "unverified"
    assert tampered["verification_error"] == "digest_mismatch"
    assert tampered["measured_metrics"] is None


def test_baseline_comparison_with_and_without_measured_scores():
    host = _base_host(vram_gb=12, ram_gb=32)
    baseline = evaluate_candidate(
        ModelCandidate(
            repo_id="org/base-2b",
            version="v1.0",
            revision=SHA_A,
            license="apache-2.0",
            size_bytes=2 * GIB,
            context_tokens=4096,
            checked_at=_iso(-2),
            verification_scope=_make_scope(model_id="org/base-2b", split="dev"),
            eval_metrics={"metric_name": "chrF", "score": 50.0},
        ),
        host=host,
        now=NOW,
    )
    cand_measured = evaluate_candidate(
        ModelCandidate(
            repo_id="org/cand-4b",
            version="v2.0",
            revision=SHA_B,
            license="cc-by-nc-4.0",
            size_bytes=3 * GIB,
            context_tokens=8192,
            checked_at=_iso(-1),
            verification_scope=_make_scope(model_id="org/cand-4b", split="dev"),
            eval_metrics={"metric_name": "chrF", "score": 54.5},
        ),
        host=host,
        now=NOW,
    )
    comp = compare_against_baseline(cand_measured, baseline)
    assert comp["size_bytes_delta"] == GIB
    assert comp["size_ratio"] == 1.5
    assert comp["context_tokens_delta"] == 4096
    assert comp["license_changed"] is True
    assert comp["license_regression"] is True
    assert comp["score_status"] == "measured_delta"
    assert comp["measured_score_delta"] == 4.5
    assert comp["metric_name"] == "chrF"
    assert comp["split"] == "dev"

    cand_untested = evaluate_candidate(
        ModelCandidate(repo_id="org/cand-untested", size_bytes=2 * GIB, license="apache-2.0"),
        host=host,
        now=NOW,
    )
    comp_untested = compare_against_baseline(cand_untested, baseline)
    assert comp_untested["score_status"] == "not_measured"
    assert comp_untested["measured_score_delta"] is None
    assert comp_untested["score_reason"] == "candidate_untested"

    cand_other_split = evaluate_candidate(
        ModelCandidate(
            repo_id="org/cand-other-split",
            verification_scope=_make_scope(model_id="org/cand-other-split", split="dev-v2"),
            eval_metrics={"metric_name": "chrF", "score": 60.0},
        ),
        host=host,
        now=NOW,
    )
    comp_split = compare_against_baseline(cand_other_split, baseline)
    assert comp_split["score_status"] == "not_measured"
    assert comp_split["score_reason"] == "split_mismatch"


# ---------------------------------------------------------------------------
# End-to-end discovery, filtering, offline cache fallback, and HF search hook
# ---------------------------------------------------------------------------


def test_discover_models_filters_and_limits_conclusion_scope():
    host = _base_host(vram_gb=8, ram_gb=16)
    candidates = [
        {
            "repo_id": "org/good-2b",
            "revision": SHA_A,
            "license": "apache-2.0",
            "size_bytes": 2 * GIB,
            "context_tokens": 4096,
            "checked_at": _iso(-2),
            "released_at": _iso(-24 * 10),
            "training_provenance": {"base_model": "org/base", "datasets": ["org/vi"]},
            "source_verified": True,
            "verification_scope": _make_scope(model_id="org/good-2b"),
            "eval_metrics": {"metric_name": "chrF", "score": 56.0},
        },
        {
            "repo_id": "org/oom-32b",
            "revision": SHA_B,
            "license": "apache-2.0",
            "size_bytes": 25 * GIB,
            "checked_at": _iso(-2),
            "training_provenance": {"datasets": ["org/vi"]},
        },
        {
            "repo_id": "org/nocomm-2b",
            "revision": SHA_B,
            "license": "cc-by-nc-4.0",
            "size_bytes": 2 * GIB,
            "checked_at": _iso(-2),
            "training_provenance": {"datasets": ["org/vi"]},
        },
        {
            "repo_id": "org/noprovenance-2b",
            "revision": SHA_B,
            "license": "mit",
            "size_bytes": 2 * GIB,
            "checked_at": _iso(-2),
        },
    ]
    report = discover_models(
        candidates,
        baseline=candidates[0],
        host=host,
        now=NOW,
        require_permissive_license=True,
        require_provenance=True,
    )
    assert report["offline"] is False
    assert report["freshness"] == "fresh"
    assert [row["repo_id"] for row in report["recommended"]] == ["org/good-2b"]
    filtered = {row["repo_id"]: row["filter_reasons"] for row in report["filtered_out"]}
    assert "too_large_for_host" in filtered["org/oom-32b"]
    assert "license_non_commercial" in filtered["org/nocomm-2b"]
    assert "missing_training_provenance" in filtered["org/noprovenance-2b"]
    assert report["conclusion_scope"]["tested_count"] == 1
    assert report["conclusion_scope"]["untested_count"] == 3
    assert "limited strictly to 1 verified-tested candidate(s)" in report["conclusion_scope"]["statement"]


def test_discover_models_offline_fallback_and_cache(tmp_path: Path):
    cache_file = tmp_path / "discovery_cache.json"
    saved = save_discovery_cache(
        cache_file,
        [
            {
                "repo_id": "org/cached-2b",
                "revision": SHA_A,
                "license": "apache-2.0",
                "size_bytes": 2 * GIB,
                "verification_scope": _make_scope(model_id="org/cached-2b"),
                "eval_metrics": {"metric_name": "chrF", "score": 55.0},
            }
        ],
        checked_at=_iso(-48),
    )
    assert saved["count"] == 1
    loaded = load_discovery_cache(cache_file)
    assert loaded["checked_at"] == _iso(-48)
    assert loaded["entries"][0]["checked_at"] == _iso(-48)

    def broken_fetcher():
        raise OSError("network unreachable")

    report = discover_models(
        fetcher=broken_fetcher,
        cached_catalog_path=cache_file,
        host=_base_host(vram_gb=8, ram_gb=16),
        now=NOW,
    )
    assert report["offline"] is True
    assert report["source_mode"] == "offline_cache"
    assert report["offline_reason"] == "registry_unavailable:OSError"
    assert report["freshness"] == "stale"
    entry = report["all_evaluations"][0]
    assert entry["offline"] is True
    assert entry["freshness"] == "stale"
    assert entry["age_hours"] == 48.0
    assert entry["eval_status"] == "untested"
    assert entry["measured_metrics"] is None
    assert "Offline fallback active" in report["conclusion_scope"]["statement"]


def test_hf_search_includes_checked_at_and_last_modified():
    class _Resp(io.BytesIO):
        status = 200

        def __init__(self, body: bytes) -> None:
            super().__init__(body)
            self.headers: dict[str, str] = {}

    def opener(_request):
        return _Resp(
            json.dumps(
                [
                    {
                        "id": "org/Qwen2.5-2B-GGUF",
                        "sha": SHA_A,
                        "lastModified": "2026-12-20T08:30:00.000Z",
                        "cardData": {"license": "apache-2.0"},
                        "siblings": [{"rfilename": "model-Q4_K_M.gguf", "size": 2 * GIB}],
                    }
                ]
            ).encode("utf-8")
        )

    payload = HuggingFaceHubClient(opener=opener).search("Qwen", safetensors_only=False)
    assert payload["checked_at"]
    item = payload["results"][0]
    assert item["checked_at"] == payload["checked_at"]
    assert item["last_modified"] == "2026-12-20T08:30:00.000Z"

    # Round-trip seamlessly into ModelCandidate / evaluate_candidate.
    evaluated = evaluate_candidate(ModelCandidate.from_mapping(item), host=_base_host(vram_gb=8, ram_gb=16))
    assert evaluated["repo_id"] == "org/Qwen2.5-2B-GGUF"
    assert evaluated["license_category"] == "permissive"
    assert evaluated["revision_pinned"] is True
    assert evaluated["hardware_fit"]["measurement_basis"] == "estimated"
    assert evaluated["eval_status"] == "untested"
