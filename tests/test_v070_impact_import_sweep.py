"""Forge Impact imports, persistence, and LoRA sweep regression tests."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import stat
import zipfile
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from dataforge_workbench.impact import (
    ImpactArtifact,
    ImpactComparison,
    ImpactError,
    ImpactEvalRun,
    ImpactEvalSample,
    ImpactStore,
    LoraSweepRecord,
    canonical_sha256_json,
    import_external_artifact,
    run_lora_scale_sweep,
)

_BASE_MODEL = "example/base"
_REVISION = "0123456789abcdef" * 2 + "01234567"


@pytest.fixture
def workspace(tmp_path):
    return tmp_path / "workspace"


@pytest.fixture
def store(workspace):
    with ImpactStore.for_workspace(workspace) as opened:
        yield opened


def _model_bundle(root: Path, config_name, config, *, payload=b"\0\0\0\0"):
    root.mkdir()
    (root / config_name).write_text(json.dumps(config), encoding="utf-8")
    header = b'{"weights":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    (root / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + payload)
    return root


def _checkpoint(root, *, model_id=_BASE_MODEL, revision=None):
    return _model_bundle(root, "config.json", {"_name_or_path": model_id, "_commit_hash": revision})


def _adapter(root, **overrides):
    config = {
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "target_modules": ["q_proj", "v_proj"],
        "base_model_name_or_path": _BASE_MODEL,
        **overrides,
    }
    return _model_bundle(root, "adapter_config.json", config)


@pytest.mark.parametrize("kind", [None, "hf_merged_export"])
def test_hf_import_is_content_addressed(store, tmp_path, kind):
    root = _checkpoint(tmp_path / "model", revision=_REVISION)
    artifact = import_external_artifact(store, root, artifact_kind=kind, model_family="vlm")
    assert artifact.artifact_kind == (kind or "hf_checkpoint")
    assert artifact.model_family == "vlm"
    assert artifact.model_id == _BASE_MODEL
    assert artifact.model_revision == _REVISION
    assert artifact.artifact_id == f"imp_art_{artifact.content_digest[:16]}"
    assert len(artifact.content_digest) == 64
    assert import_external_artifact(store, root, artifact_kind=kind, model_family="vlm") == artifact
    assert store.find_artifact_by_digest(artifact.content_digest) == artifact
    assert store.list_artifacts() == [artifact]
    assert ImpactArtifact.from_dict(json.loads(json.dumps(artifact.to_dict()))) == artifact
    with pytest.raises(FrozenInstanceError):
        artifact.lora_scale = 1.5


def test_zip_import_hashes_members_independently_of_entry_order_and_compression(store, tmp_path):
    root = _adapter(tmp_path / "model")
    archive = tmp_path / "adapter.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for file in sorted(root.iterdir(), reverse=True):
            zipped.write(file, file.name)
    from_zip = import_external_artifact(store, archive)
    from_directory = import_external_artifact(store, root)
    assert from_zip == from_directory
    assert from_zip.artifact_kind == "peft_lora_adapter"
    assert (from_zip.lora_r, from_zip.lora_alpha) == (4, 8)
    assert from_zip.target_modules == ("q_proj", "v_proj")
    assert from_zip.base_model_name_or_path == _BASE_MODEL


def test_zip_import_accepts_wrapper_directory(store, tmp_path):
    root = _adapter(tmp_path / "model")
    archive = tmp_path / "adapter.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for file in root.iterdir():
            zipped.write(file, f"release/{file.name}")
    artifact = import_external_artifact(store, archive)
    assert artifact.artifact_kind == "peft_lora_adapter"


@pytest.mark.parametrize(
    ("filename", "text", "config", "trainer"),
    [
        ("README.md", "Fine-tuned with Unsloth.", {}, "unsloth"),
        ("axolotl_config.yml", "base_model: example/base", {}, "axolotl"),
        ("training_args.json", "{}", {"framework": "LLaMA-Factory"}, "llama_factory"),
    ],
)
def test_adapter_trainer_detection(store, tmp_path, filename, text, config, trainer):
    root = _adapter(tmp_path / "adapter", **config)
    (root / filename).write_text(text, encoding="utf-8")
    assert import_external_artifact(store, root).trainer_source == trainer


def test_explicit_trainer_takes_precedence(store, tmp_path):
    root = _adapter(tmp_path / "adapter", unsloth_version="0.1")
    assert import_external_artifact(store, root, trainer_source="trl").trainer_source == "trl"


def test_gguf_import_validates_magic_and_hashes_stream(store, tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"not a GGUF")
    with pytest.raises(ImpactError, match="GGUF magic"):
        import_external_artifact(store, model)
    data = b"GGUF" + b"chunked payload" * 90_000
    model.write_bytes(data)
    artifact = import_external_artifact(store, model)
    assert artifact.artifact_kind == "gguf_export"
    assert artifact.content_digest == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("suffix", [".bin", ".pt", ".pth"])
@pytest.mark.parametrize("container", ["file", "directory", "zip"])
def test_pickle_only_is_rejected(store, tmp_path, suffix, container):
    weight_name = "model" + suffix
    if container == "file":
        source = tmp_path / weight_name
        source.write_bytes(b"pickle")
    elif container == "directory":
        source = tmp_path / "model"
        source.mkdir()
        (source / "config.json").write_text("{}", encoding="utf-8")
        (source / weight_name).write_bytes(b"pickle")
    else:
        source = tmp_path / "model.zip"
        with zipfile.ZipFile(source, "w") as zipped:
            zipped.writestr("adapter_config.json", "{}")
            zipped.writestr(weight_name, b"pickle")

    with pytest.raises(ImpactError, match="Pickle-only") as error:
        import_external_artifact(store, source)
    assert error.value.code == "DF701"
    assert store.list_artifacts() == []


def test_mixed_bundle_can_be_registered_with_safetensors(store, tmp_path):
    source = _checkpoint(tmp_path / "model")
    (source / "training_args.bin").write_bytes(b"opaque training metadata")
    assert import_external_artifact(store, source).artifact_kind == "hf_checkpoint"


@pytest.mark.parametrize("unsafe_name", ["../outside", "/outside", "model/../../outside", r"model\..\..\outside"])
def test_zip_slip_is_rejected(store, tmp_path, unsafe_name):
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("config.json", "{}")
        zipped.writestr("model.safetensors", b"weights")
        zipped.writestr(unsafe_name, "cannot escape")
    with pytest.raises(ImpactError, match="Unsafe external relative path") as error:
        import_external_artifact(store, archive)
    assert error.value.code == "DF701"
    assert store.list_artifacts() == []


def test_zip_symlink_is_rejected(store, tmp_path):
    archive = tmp_path / "model.zip"
    member = zipfile.ZipInfo("model.safetensors")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("config.json", "{}")
        zipped.writestr(member, "../outside")
    with pytest.raises(ImpactError, match="Special archive members"):
        import_external_artifact(store, archive)


@pytest.mark.parametrize("location", ["source", "ancestor", "file-entry", "directory-entry"])
def test_symlink_escape_is_rejected(store, tmp_path, location):
    outside = _checkpoint(tmp_path / "outside")
    root = _checkpoint(tmp_path / "model")
    try:
        if location == "source":
            source = root / "linked-model"
            source.symlink_to(outside, target_is_directory=True)
        elif location == "ancestor":
            link = root / "linked-model"
            link.symlink_to(outside, target_is_directory=True)
            source = link / "model.safetensors"
        elif location == "file-entry":
            (root / "escape").symlink_to(outside / "config.json")
            source = root
        else:
            (root / "escape").symlink_to(outside, target_is_directory=True)
            source = root
    except (NotImplementedError, OSError):
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ImpactError, match="[Ss]ymlink") as error:
        import_external_artifact(store, source)
    assert error.value.code == "DF701"
    assert store.list_artifacts() == []


def test_import_rejects_missing_path_and_invalid_options(store, tmp_path):
    with pytest.raises(ImpactError, match="Cannot import"):
        import_external_artifact(store, tmp_path / "missing")
    root = _checkpoint(tmp_path / "model")
    with pytest.raises(ImpactError, match="model family"):
        import_external_artifact(store, root, model_family="embedding")
    with pytest.raises(ImpactError, match="does not match"):
        import_external_artifact(store, root, artifact_kind="peft_lora_adapter")
    assert store.list_artifacts() == []


def test_adapter_cannot_link_to_a_different_base_model(store, tmp_path):
    base = import_external_artifact(store, _checkpoint(tmp_path / "base", model_id="example/different"))
    root = _adapter(tmp_path / "adapter")
    with pytest.raises(ImpactError, match="identity mismatch"):
        import_external_artifact(store, root, base_artifact_id=base.artifact_id)
    assert store.list_artifacts() == [base]


def test_adapter_rejects_ambiguous_revision_metadata(store, tmp_path):
    root = _adapter(tmp_path / "adapter", revision=_REVISION)
    config = root / "adapter_config.json"
    content = config.read_text(encoding="utf-8")
    config.write_text(content[:-1] + ', "revision": "main"}', encoding="utf-8")
    with pytest.raises(ImpactError, match="Duplicate JSON key"):
        import_external_artifact(store, root)


@pytest.mark.parametrize("revision", [None, "main", "a" * 39, "A" * 40, "g" * 40])
def test_adapter_requires_full_commit_pin_in_strict_mode(store, tmp_path, revision):
    base = import_external_artifact(store, _checkpoint(tmp_path / "base", revision=_REVISION))
    root = _adapter(tmp_path / "adapter", revision=revision)
    with pytest.raises(ImpactError, match="40-character.*Commit-SHA"):
        import_external_artifact(store, root, base_artifact_id=base.artifact_id, allow_unpinned_base=False)
    assert store.list_artifacts() == [base]
    assert import_external_artifact(store, root, base_artifact_id=base.artifact_id).base_revision == revision


def test_standalone_adapter_honors_strict_revision_policy(store, tmp_path):
    root = _adapter(tmp_path / "adapter", revision="main")
    with pytest.raises(ImpactError, match="Commit-SHA"):
        import_external_artifact(store, root, allow_unpinned_base=False)


@pytest.mark.parametrize("base_revision", [None, "1" * 40, _REVISION])
def test_adapter_strict_mode_checks_linked_checkpoint_revision(store, tmp_path, base_revision):
    base = import_external_artifact(store, _checkpoint(tmp_path / "base", revision=base_revision))
    root = _adapter(tmp_path / "adapter", revision=_REVISION)
    if base_revision == _REVISION:
        adapter = import_external_artifact(
            store, root, base_artifact_id=base.artifact_id, allow_unpinned_base=False,
        )
        assert adapter.base_artifact_id == base.artifact_id
        assert adapter.base_revision == _REVISION
    else:
        with pytest.raises(ImpactError, match="Commit-SHA|revision mismatch"):
            import_external_artifact(store, root, base_artifact_id=base.artifact_id, allow_unpinned_base=False)


def test_reimport_invalidates_prior_evals_for_changed_source_and_tracks_aliases(store, tmp_path):
    original_path = _checkpoint(tmp_path / "original")
    alias_path = _checkpoint(tmp_path / "alias")
    original = import_external_artifact(store, original_path)
    assert import_external_artifact(store, alias_path) == original
    old_run = store.save_eval_run(ImpactEvalRun("old", original.artifact_id))

    with (alias_path / "model.safetensors").open("ab") as file:
        file.write(b"changed")
    updated = import_external_artifact(store, alias_path)
    assert updated.artifact_id != original.artifact_id
    assert store.get_eval_run("old") == replace(old_run, stale=True, stale_reason="artifact_content_changed")

    current_run = store.save_eval_run(ImpactEvalRun("current", updated.artifact_id))
    assert import_external_artifact(store, alias_path) == updated
    assert store.get_eval_run("current") == current_run


def test_store_reopens_and_preserves_samples_and_comparisons(workspace, tmp_path):
    with ImpactStore.for_workspace(workspace) as store:
        artifact = import_external_artifact(store, _checkpoint(tmp_path / "model"))
        baseline = store.save_eval_run(ImpactEvalRun("baseline", artifact.artifact_id))
        samples = [ImpactEvalSample("z", passed=True), ImpactEvalSample("a", score=0.5)]
        candidate = store.save_eval_run(ImpactEvalRun("candidate", artifact.artifact_id), iter(samples))
        comparison = store.save_comparison(ImpactComparison("comparison", baseline.eval_id, candidate.eval_id))
        assert [row["name"] for row in store.state_repo.migration_rows()] == ["0001_forge_impact"]

    assert (workspace / "studio" / "impact.sqlite").is_file()
    with ImpactStore.for_workspace(workspace) as store:
        assert store.get_artifact(artifact.artifact_id) == artifact
        assert store.get_eval_run(candidate.eval_id) == candidate
        assert store.get_eval_samples(candidate.eval_id) == samples
        assert store.get_comparison(comparison.comparison_id) == comparison
        assert store.list_comparisons(baseline.eval_id, candidate.eval_id) == [comparison]
        assert store.list_comparisons(candidate.eval_id, baseline.eval_id) == []
        assert {run.eval_id for run in store.list_eval_runs(artifact.artifact_id)} == {"baseline", "candidate"}

    for record in [baseline, *samples, comparison]:
        assert type(record).from_dict(json.loads(json.dumps(record.to_dict()))) == record


def test_save_eval_run_rolls_back_run_and_samples_on_duplicate(store, tmp_path):
    artifact = import_external_artifact(store, _checkpoint(tmp_path / "model"))
    run = ImpactEvalRun("duplicate", artifact.artifact_id)
    sample = ImpactEvalSample("same")
    with pytest.raises(sqlite3.IntegrityError):
        store.save_eval_run(run, [sample, sample])
    assert store.get_eval_run(run.eval_id) is None
    assert store.get_eval_samples(run.eval_id) == []


def test_sweep_persists_results_and_invalidates_evals_without_modifying_source(store, tmp_path):
    root = _adapter(tmp_path / "adapter")
    artifact = import_external_artifact(store, root)
    run = store.save_eval_run(ImpactEvalRun("eval", artifact.artifact_id))
    input_digest = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in root.iterdir()}
    seen = []

    def evaluator(configured, scale, enabled):
        assert configured.artifact_id == artifact.artifact_id
        assert (configured.lora_scale, configured.adapter_enabled) == (scale, enabled)
        seen.append((scale, enabled))
        return {"metric": scale + 1}

    sweep = run_lora_scale_sweep(store, artifact.artifact_id, scales=(0, 0.5, 1.5), evaluator=evaluator)
    assert [point.effective_scale for point in sweep.points] == [0, 1, 3]
    assert [point.result for point in sweep.points] == [{"metric": 1}, {"metric": 1.5}, {"metric": 2.5}]
    assert seen == [(0, True), (0.5, True), (1.5, True)]
    assert store.get_eval_run("eval") == replace(run, stale=True, stale_reason="lora_parameter_changed")
    configured = store.get_artifact(artifact.artifact_id)
    assert configured.lora_scale == 1.5
    assert configured.content_digest == artifact.content_digest
    assert store.list_lora_sweeps(artifact.artifact_id) == [sweep]
    assert LoraSweepRecord.from_dict(json.loads(json.dumps(sweep.to_dict()))) == sweep
    assert {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in root.iterdir()} == input_digest


def test_adapter_toggle_stales_evals_even_when_scale_is_unchanged(store, tmp_path):
    artifact = import_external_artifact(store, _adapter(tmp_path / "adapter"))
    run = store.save_eval_run(ImpactEvalRun("eval", artifact.artifact_id))
    run_lora_scale_sweep(store, artifact.artifact_id, scales=[1.0])
    assert store.get_eval_run("eval") == run

    sweep = run_lora_scale_sweep(store, artifact.artifact_id, scales=[1.0], enabled=False)
    assert sweep.points[0].effective_scale == 0
    assert store.get_artifact(artifact.artifact_id).adapter_enabled is False
    assert store.get_eval_run("eval").stale_reason == "lora_parameter_changed"


@pytest.mark.parametrize("scales", [[], [-1], [float("nan")], [float("inf")], [False], ["1"], [1] * 33])
def test_sweep_rejects_invalid_scales_before_calling_evaluator(store, tmp_path, scales):
    artifact = import_external_artifact(store, _adapter(tmp_path / "adapter"))
    with pytest.raises(ImpactError):
        run_lora_scale_sweep(
            store, artifact.artifact_id, scales=scales, evaluator=lambda *_: pytest.fail("invalid sweep evaluated"),
        )
    assert store.get_artifact(artifact.artifact_id) == artifact
    assert store.list_lora_sweeps() == []


def test_sweep_rejects_non_lora_artifact(store, tmp_path):
    artifact = import_external_artifact(store, _checkpoint(tmp_path / "checkpoint"))
    with pytest.raises(ImpactError, match="PEFT LoRA adapter"):
        run_lora_scale_sweep(store, artifact.artifact_id, scales=[1])


@pytest.mark.parametrize("failure", ["evaluator", "persistence"])
def test_sweep_failure_preserves_prior_state_and_eval_freshness(store, tmp_path, failure):
    artifact = import_external_artifact(store, _adapter(tmp_path / "adapter"))
    run = store.save_eval_run(ImpactEvalRun("eval", artifact.artifact_id))

    def evaluator(_configured, scale, _enabled):
        if failure == "evaluator" and scale == 2.0:
            raise ValueError("Evaluator failed")
        return float("nan")

    with pytest.raises(ValueError, match="Evaluator failed|Out of range float"):
        run_lora_scale_sweep(store, artifact.artifact_id, scales=[0, 2], evaluator=evaluator)
    assert store.get_artifact(artifact.artifact_id) == artifact
    assert store.get_eval_run("eval") == run
    assert store.list_lora_sweeps() == []


def test_canonical_sha256_json_is_sorted_ascii_compact_and_rejects_nan():
    expected = hashlib.sha256(br'{"a":1,"z":"\u00e9"}').hexdigest()
    assert canonical_sha256_json({"z": "é", "a": 1}) == expected
    with pytest.raises(ValueError):
        canonical_sha256_json({"score": float("nan")})
