"""Tests for v0.5.0 Multimodal Foundation (bundles, recipes, transport, readonly mounts)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import threading
import wave
from pathlib import Path

import pytest

from dataforge_workbench.state import MigrationChecksumError, SQLiteStateRepository
from dataforge_workbench.studio import (
    BUNDLE_SCHEMA_VERSION,
    DecodeBudget,
    LocalDirectoryChunkSink,
    MultimodalBundleStore,
    MultimodalSample,
    RecipeCapabilities,
    SshHostConfig,
    SshResumableChunkSink,
    StudioError,
    StudioService,
    build_default_recipe_registry,
    cleanup_readonly_view,
    run_local_script,
    transfer_bundle_resumable,
    verify_output_manifest,
)
from dataforge_workbench.studio.local import StudioRunCancelled
from dataforge_workbench.studio.recipes import OutputManifestSpec


def _make_png_bytes(width: int, height: int, payload: bytes = b"px") -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00" + payload


def _make_wav_file(path: Path, *, sample_rate: int = 16000, duration_s: float = 0.25) -> None:
    frame_count = int(sample_rate * duration_s)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frame_count)


def test_studio_migration_isolation_and_checksum_fail_closed(tmp_path: Path) -> None:
    # Track B migrations remain strictly untouched.
    track_b = sorted(
        path.name for path in Path("src/dataforge_workbench/state/migrations").glob("*.sql")
    )
    assert track_b == [
        "0001_initial.sql",
        "0002_source_materializations.sql",
        "0003_external_teacher.sql",
        "0004_review_repair.sql",
        "0005_multiworker.sql",
        "0006_dataset_display_names.sql",
        "0007_m8_task_counts.sql",
    ]

    ws = tmp_path / "ws"
    with MultimodalBundleStore.for_workspace(ws) as store:
        assert {
            "schema_migrations",
            "multimodal_assets",
            "multimodal_bundles",
            "multimodal_bundle_assets",
            "multimodal_bundle_commits",
        } <= store.state_repo.table_names()

    # Reopen is idempotent.
    with MultimodalBundleStore.for_workspace(ws) as reopened:
        rows = reopened.state_repo.migration_rows()
        assert [(r["version"], r["name"]) for r in rows] == [
            (1, "0001_multimodal_bundles"),
            (2, "0002_bundle_2pc_state"),
            (3, "0003_multimodal_lineage"),
        ]

    # Tampered migration checksum fails closed.
    tampered_dir = tmp_path / "tampered_migrations"
    tampered_dir.mkdir()
    orig_sql = Path("src/dataforge_workbench/studio/migrations/0001_multimodal_bundles.sql").read_text(encoding="utf-8")
    (tampered_dir / "0001_multimodal_bundles.sql").write_text(orig_sql + "\n-- tampered\n", encoding="utf-8")
    with pytest.raises(MigrationChecksumError):
        SQLiteStateRepository(ws / "studio" / "multimodal.sqlite", migrations_dir=tampered_dir)


def test_asset_registration_decode_budgets_and_symlink_rejection(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    ok_png = raw_dir / "ok.png"
    ok_png.write_bytes(_make_png_bytes(64, 64))
    huge_png = raw_dir / "huge_dims.png"
    huge_png.write_bytes(_make_png_bytes(5000, 5000))
    ok_wav = raw_dir / "clip.wav"
    _make_wav_file(ok_wav, duration_s=0.2)
    long_wav = raw_dir / "long.wav"
    _make_wav_file(long_wav, sample_rate=1000, duration_s=10.0)
    big_blob = raw_dir / "big.bin"
    big_blob.write_bytes(b"a" * 4096)

    with MultimodalBundleStore.for_workspace(ws) as store:
        rec1 = store.register_asset(ok_png, media_type="image/png", metadata={"width": 64, "height": 64})
        rec2 = store.register_asset(ok_png, media_type="image/png", metadata={"width": 64, "height": 64})
        assert rec1.asset_digest == rec2.asset_digest
        assert rec1.artifact_id == rec2.artifact_id

        with pytest.raises(StudioError, match="max_image_pixels"):
            store.register_asset(huge_png, media_type="image/png")

        wav_rec = store.register_asset(ok_wav, media_type="audio/wav")
        assert wav_rec.media_type == "audio/wav"

        with pytest.raises(StudioError, match="max_audio_duration_ms"):
            store.register_asset(long_wav, media_type="audio/wav", budget=DecodeBudget(max_audio_duration_ms=2_000))

        with pytest.raises(StudioError, match="max_asset_bytes"):
            store.register_asset(big_blob, media_type="application/octet-stream", budget=DecodeBudget(max_asset_bytes=1024))

        if hasattr(os, "symlink"):
            sym = raw_dir / "link.png"
            sym.symlink_to(ok_png)
            with pytest.raises(StudioError, match="Unsafe or unreadable"):
                store.register_asset(sym, media_type="image/png")


def test_bundle_split_leakage_safety_verification_and_readonly_view(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    img_a = raw_dir / "a.png"
    img_a.write_bytes(_make_png_bytes(32, 32, b"alpha"))
    img_a_crop = raw_dir / "a_crop.png"
    img_a_crop.write_bytes(_make_png_bytes(16, 16, b"alpha-crop"))
    img_b = raw_dir / "b.png"
    img_b.write_bytes(_make_png_bytes(32, 32, b"beta"))

    with MultimodalBundleStore.for_workspace(ws) as store:
        rec_a = store.register_asset(img_a, media_type="image/png")
        rec_a_crop = store.register_asset(
            img_a_crop,
            media_type="image/png",
            parent_digest=rec_a.asset_digest,
            transform_fingerprint="center-crop:16x16",
        )
        rec_b = store.register_asset(img_b, media_type="image/png")

        # 1. Leakage via split_group
        with pytest.raises(StudioError, match="split_group"):
            store.build_bundle(
                [
                    MultimodalSample(
                        sample_id="s1",
                        split="train",
                        split_group="doc-1",
                        messages=(
                            {"role": "user", "content": [{"type": "image", "rel_path": "images/a.png", "asset_digest": rec_a.asset_digest}, {"type": "text", "text": "Hi"}]},
                            {"role": "assistant", "content": "Hello"},
                        ),
                    ),
                    MultimodalSample(
                        sample_id="s2",
                        split="val",
                        split_group="doc-1",
                        messages=(
                            {"role": "user", "content": [{"type": "image", "rel_path": "images/b.png", "asset_digest": rec_b.asset_digest}, {"type": "text", "text": "Hi"}]},
                            {"role": "assistant", "content": "World"},
                        ),
                    ),
                ],
                modality="vlm",
            )

        # 2. Leakage via identical asset_digest under different split_group
        with pytest.raises(StudioError, match="asset_digest"):
            store.build_bundle(
                [
                    MultimodalSample(
                        sample_id="s1",
                        split="train",
                        split_group="g1",
                        messages=({"role": "user", "content": [{"type": "image", "rel_path": "images/a1.png", "asset_digest": rec_a.asset_digest}]},),
                    ),
                    MultimodalSample(
                        sample_id="s2",
                        split="test",
                        split_group="g2",
                        messages=({"role": "user", "content": [{"type": "image", "rel_path": "images/a2.png", "asset_digest": rec_a.asset_digest}]},),
                    ),
                ],
                modality="vlm",
            )

        # 3. Leakage across derivative parent_digest lineage
        with pytest.raises(StudioError, match="derivative lineage"):
            store.build_bundle(
                [
                    MultimodalSample(
                        sample_id="s1",
                        split="train",
                        split_group="g-orig",
                        messages=({"role": "user", "content": [{"type": "image", "rel_path": "images/a.png", "asset_digest": rec_a.asset_digest}]},),
                    ),
                    MultimodalSample(
                        sample_id="s2",
                        split="val",
                        split_group="g-crop",
                        messages=({"role": "user", "content": [{"type": "image", "rel_path": "images/a_crop.png", "asset_digest": rec_a_crop.asset_digest}]},),
                    ),
                ],
                modality="vlm",
            )

        # 4. Path safety & case-folding collision & reserved shards/
        with pytest.raises(StudioError, match="Unsafe"):
            MultimodalSample(
                sample_id="bad",
                split="train",
                split_group="g",
                messages=({"role": "user", "content": "hi"},),
                asset_refs=((rec_a.asset_digest, "../escape.png"),),
            )
        with pytest.raises(StudioError, match="reserved"):
            MultimodalSample(
                sample_id="bad2",
                split="train",
                split_group="g",
                messages=({"role": "user", "content": "hi"},),
                asset_refs=((rec_a.asset_digest, "shards/fake.png"),),
            )

        # 5. Valid multi-shard bundle build + deterministic digest + verify + readonly hardlink view
        samples = [
            MultimodalSample(
                sample_id="s1",
                split="train",
                split_group="g1",
                messages=(
                    {"role": "user", "content": [{"type": "image", "rel_path": "images/a.png", "asset_digest": rec_a.asset_digest}, {"type": "text", "text": "Q1"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "A1"}]},
                ),
            ),
            MultimodalSample(
                sample_id="s2",
                split="train",
                split_group="g1",
                messages=(
                    {"role": "user", "content": [{"type": "image", "rel_path": "images/a_crop.png", "asset_digest": rec_a_crop.asset_digest}, {"type": "text", "text": "Q2"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "A2"}]},
                ),
            ),
            MultimodalSample(
                sample_id="s3",
                split="val",
                split_group="g2",
                messages=(
                    {"role": "user", "content": [{"type": "image", "rel_path": "images/b.png", "asset_digest": rec_b.asset_digest}, {"type": "text", "text": "Q3"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "A3"}]},
                ),
            ),
        ]
        manifest = store.build_bundle(samples, modality="vlm", max_samples_per_shard=2)
        assert manifest.schema_version == BUNDLE_SCHEMA_VERSION
        assert len(manifest.shards) == 2
        assert manifest.split_counts == {"train": 2, "val": 1, "test": 0}
        assert store.build_bundle(samples, modality="vlm", max_samples_per_shard=2).bundle_digest == manifest.bundle_digest
        assert store.verify_bundle(manifest.bundle_id)["ok"] is True

        view_dir = tmp_path / "view"
        try:
            mounted = store.materialize_readonly_view(manifest.bundle_id, view_dir)
            assert (mounted / "manifest.json").is_file()
            assert (mounted / "shards" / "shard-00000.jsonl").is_file()
            mounted_img = mounted / "images" / "a.png"
            assert mounted_img.read_bytes() == img_a.read_bytes()
            if os.name != "nt":
                # Isolated read-only copy: separate inode from canonical ArtifactStore object.
                canonical_path = store.artifact_store._path_for_id(rec_a.artifact_id)
                assert mounted_img.stat().st_ino != canonical_path.stat().st_ino
                assert stat.S_IMODE(mounted_img.stat().st_mode) == 0o444
                with pytest.raises(PermissionError):
                    mounted_img.write_bytes(b"mutate")
                with pytest.raises(PermissionError):
                    (mounted / "rogue.txt").write_text("no", encoding="utf-8")
        finally:
            cleanup_readonly_view(view_dir)
            assert not view_dir.exists()

        # Verify tampering with an artifact object fails closed cleanly.
        shard_obj = store.artifact_store._path_for_id(manifest.shards[0].artifact_id)
        if os.name != "nt":
            os.chmod(shard_obj, 0o600)
        shard_obj.write_bytes(b"corrupted shard bytes\n")
        with pytest.raises(StudioError, match="mismatch"):
            store.verify_bundle(manifest.bundle_id)


def test_recipe_compiler_vlm_trl_default_lgpl_gate_and_output_manifest(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    img = raw_dir / "sample.png"
    img.write_bytes(_make_png_bytes(48, 48))

    with MultimodalBundleStore.for_workspace(ws) as store:
        asset = store.register_asset(img, media_type="image/png")
        manifest = store.build_bundle(
            [
                MultimodalSample(
                    sample_id="vlm-1",
                    split="train",
                    split_group="g1",
                    messages=(
                        {"role": "user", "content": [{"type": "image", "rel_path": "images/sample.png", "asset_digest": asset.asset_digest}, {"type": "text", "text": "Caption"}]},
                        {"role": "assistant", "content": [{"type": "text", "text": "A tiny box"}]},
                    ),
                )
            ],
            modality="vlm",
        )

    registry = build_default_recipe_registry()
    with pytest.raises(StudioError, match="Preview-only"):
        registry.compile(
            task="vlm_sft",
            model_family="qwen_vl",
            bundle=manifest,
            capabilities=RecipeCapabilities(execution_mode="local_mlx", has_mlx=True),
            options={"base_model": "Qwen/Qwen2.5-VL-3B-Instruct", "output_name": "vlm_run"},
        )

    # Even when unsloth is installed, default allow_unsloth_lgpl=False keeps Apache-2.0 TRL baseline active.
    plan_default = registry.compile(
        task="vlm_sft",
        model_family="qwen_vl",
        bundle=manifest,
        capabilities=RecipeCapabilities(execution_mode="local", has_cuda=True, packages={"unsloth": "2026.1"}),
        options={
            "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "model_revision": "0" * 40,
            "output_name": "vlm_run",
            "readonly_view_dir": tmp_path / "bundle_view",
        },
    )
    assert plan_default.recipe_id == "vlm.trl_sft.v1"
    assert plan_default.options["use_unsloth"] is False
    assert plan_default.options["trust_remote_code"] is False
    assert plan_default.allow_network is False
    assert plan_default.notebook_dict is not None
    ast.parse(plan_default.script_text)

    # Identical compilation inputs yield identical deterministic plan_digest.
    plan_repeat = registry.compile(
        task="vlm_sft",
        model_family="qwen_vl",
        bundle=manifest,
        capabilities=RecipeCapabilities(execution_mode="local", has_cuda=True, packages={"unsloth": "2026.1"}),
        options={
            "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "model_revision": "0" * 40,
            "output_name": "vlm_run",
            "readonly_view_dir": tmp_path / "bundle_view",
        },
    )
    assert plan_default.plan_digest == plan_repeat.plan_digest

    # Explicit opt-in enables Unsloth flag when installed.
    plan_unsloth = registry.compile(
        task="vlm_sft",
        model_family="qwen_vl",
        bundle=manifest,
        capabilities=RecipeCapabilities(
            execution_mode="local",
            has_cuda=True,
            packages={"unsloth": "2026.1"},
            allow_unsloth_lgpl=True,
        ),
        options={"base_model": "Qwen/Qwen2.5-VL-3B-Instruct", "output_name": "vlm_run"},
    )
    assert plan_unsloth.options["use_unsloth"] is True

    # Verify output_manifest fail-closed checks.
    out_dir = tmp_path / "out_adapter"
    out_dir.mkdir()
    cfg_bytes = b'{"peft_type": "LORA"}\n'
    weights_bytes = b"safetensors-placeholder"
    (out_dir / "adapter_config.json").write_bytes(cfg_bytes)
    (out_dir / "adapter_model.safetensors").write_bytes(weights_bytes)
    spec = OutputManifestSpec(required_files=("adapter_config.json", "adapter_model.safetensors"))
    (out_dir / "output_manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "rel_path": "adapter_config.json",
                        "sha256": f"sha256:{hashlib.sha256(cfg_bytes).hexdigest()}",
                        "byte_size": len(cfg_bytes),
                    },
                    {
                        "rel_path": "adapter_model.safetensors",
                        "sha256": f"sha256:{hashlib.sha256(weights_bytes).hexdigest()}",
                        "byte_size": len(weights_bytes),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    verified = verify_output_manifest(out_dir, spec)
    assert verified["verified"] is True

    (out_dir / "adapter_model.safetensors").write_bytes(b"tampered")
    with pytest.raises(StudioError, match="integrity mismatch"):
        verify_output_manifest(out_dir, spec)


def test_resumable_multimb_transport_crash_recovery_cancel_and_ssh_sink(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    samples: list[MultimodalSample] = []
    expected_digests: dict[str, bytes] = {}
    with MultimodalBundleStore.for_workspace(ws) as store:
        for idx in range(3):
            payload = bytes([65 + idx]) * (1024 * 1024 + 123_456)  # ~1.12 MiB per asset (~3.36 MiB total)
            img_path = raw_dir / f"asset_{idx}.bin"
            img_path.write_bytes(payload)
            rec = store.register_asset(img_path, media_type="application/octet-stream")
            rel = f"assets/asset_{idx}.bin"
            expected_digests[rel] = payload
            samples.append(
                MultimodalSample(
                    sample_id=f"s-{idx}",
                    split="train" if idx < 2 else "val",
                    split_group=f"grp-{idx}",
                    messages=({"role": "user", "content": f"row {idx}"},),
                    asset_refs=((rec.asset_digest, rel),),
                )
            )
        manifest = store.build_bundle(samples, modality="vlm")

        # 1. Simulated interruption mid-way through second asset after first asset finished.
        dest_root = tmp_path / "remote_dest"
        written_chunks = 0

        def _fail_mid_transfer(rel_path: str, offset: int, _size: int) -> None:
            nonlocal written_chunks
            written_chunks += 1
            if rel_path == "assets/asset_1.bin" and offset > 0:
                raise RuntimeError("simulated network drop")

        crashing_sink = LocalDirectoryChunkSink(dest_root, on_chunk_written=_fail_mid_transfer)
        with pytest.raises(RuntimeError, match="simulated network drop"):
            transfer_bundle_resumable(store, manifest.bundle_id, crashing_sink, chunk_bytes=256 * 1024)

        assert (dest_root / ".staging" / manifest.bundle_id).is_dir()
        assert not (dest_root / "bundles" / manifest.bundle_id).exists()

        # 2. Resume cleanly from exact staged offsets and skip already-complete files.
        resuming_sink = LocalDirectoryChunkSink(dest_root)
        res = transfer_bundle_resumable(store, manifest.bundle_id, resuming_sink, chunk_bytes=256 * 1024)
        assert res.verified is True
        assert res.files_skipped >= 2  # shard + asset_0 skipped completely
        assert res.resumed_bytes > 1024 * 1024
        assert res.bytes_transferred < sum(len(v) for v in expected_digests.values())
        published = Path(res.published_location)
        assert published == dest_root / "bundles" / manifest.bundle_id
        for rel, raw_bytes in expected_digests.items():
            assert (published / rel).read_bytes() == raw_bytes

        # 3. Cancel mid-transfer leaves final destination unpublished.
        cancel_root = tmp_path / "cancel_dest"
        cancel_ev = threading.Event()

        def _cancel_on_chunk(rel_path: str, _offset: int, _size: int) -> None:
            if rel_path == "assets/asset_0.bin":
                cancel_ev.set()

        cancel_sink = LocalDirectoryChunkSink(cancel_root, on_chunk_written=_cancel_on_chunk)
        with pytest.raises(StudioRunCancelled):
            transfer_bundle_resumable(
                store,
                manifest.bundle_id,
                cancel_sink,
                chunk_bytes=256 * 1024,
                cancel_event=cancel_ev,
            )
        assert not (cancel_root / "bundles" / manifest.bundle_id).exists()

        # 4. SshResumableChunkSink contract check against stateful virtual remote root.
        virtual_remote = tmp_path / "ssh_virtual_remote"
        virtual_remote.mkdir()

        def _fake_ssh_run(cmd, *, input=b"", capture_output=True, env=None, timeout=120, check=False):
            import json
            first_nl = input.find(b"\n")
            header = json.loads(input[:first_nl].decode("utf-8"))
            body = input[first_nl + 1:]
            header["base"] = str(virtual_remote)
            patched_input = json.dumps(header).encode("utf-8") + b"\n" + body
            remote_cmd = cmd[-1]
            import shlex
            tokens = shlex.split(remote_cmd)
            script_src = tokens[2]
            proc = subprocess.run(
                [sys.executable, "-c", script_src],
                cwd=virtual_remote,
                input=patched_input,
                capture_output=True,
                check=False,
            )
            return proc

        ssh_host = SshHostConfig(hostname="gpu.example.org", username="trainer", remote_work_dir="/workspace")
        ssh_sink = SshResumableChunkSink(
            ssh_host,
            key_path=tmp_path / "dummy.key",
            remote_base_dir="/workspace",
            run_cmd=_fake_ssh_run,
        )
        ssh_res = transfer_bundle_resumable(store, manifest.bundle_id, ssh_sink, chunk_bytes=512 * 1024)
        assert ssh_res.verified is True
        for rel, raw_bytes in expected_digests.items():
            assert (virtual_remote / "bundles" / manifest.bundle_id / rel).read_bytes() == raw_bytes

        # 5. SshResumableChunkSink interrupted mid-file + resume check.
        ssh_resume_host = SshHostConfig(hostname="gpu.example.org", username="trainer", remote_work_dir="/workspace")
        ssh_resume_root = tmp_path / "ssh_virtual_resume"
        ssh_resume_root.mkdir()
        dropped_once = {"flag": False}

        def _drop_once_ssh_run(cmd, *, input=b"", capture_output=True, env=None, timeout=120, check=False):
            import json
            import shlex
            first_nl = input.find(b"\n")
            header = json.loads(input[:first_nl].decode("utf-8"))
            body = input[first_nl + 1:]
            script_src, script_args = header["code"], header["args"]
            if "sys.stdin.buffer.read" in script_src and not dropped_once["flag"] and int(script_args[1]) > 0:
                dropped_once["flag"] = True
                raise StudioError("DF099", "simulated ssh drop")
            header["base"] = str(ssh_resume_root)
            patched_input = json.dumps(header).encode("utf-8") + b"\n" + body
            tokens = shlex.split(cmd[-1])
            return subprocess.run(
                [sys.executable, "-c", tokens[2]],
                cwd=ssh_resume_root,
                input=patched_input,
                capture_output=True,
                check=False,
            )

        resumable_ssh_sink = SshResumableChunkSink(
            ssh_resume_host,
            key_path=tmp_path / "dummy.key",
            remote_base_dir="/workspace",
            run_cmd=_drop_once_ssh_run,
        )
        with pytest.raises(StudioError, match="simulated ssh drop"):
            transfer_bundle_resumable(store, manifest.bundle_id, resumable_ssh_sink, chunk_bytes=512 * 1024)
        assert not (ssh_resume_root / "bundles" / manifest.bundle_id).exists()
        resumed_ssh = transfer_bundle_resumable(store, manifest.bundle_id, resumable_ssh_sink, chunk_bytes=512 * 1024)
        assert resumed_ssh.verified is True
        assert resumed_ssh.resumed_bytes >= 512 * 1024


@pytest.mark.usefixtures("local_worker_on_windows")
def test_run_local_script_mounts_readonly_bundle_without_copy_and_wires_service_recipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    img = raw_dir / "photo.png"
    img.write_bytes(_make_png_bytes(32, 32, b"sensor"))

    with MultimodalBundleStore.for_workspace(ws) as store:
        asset = store.register_asset(img, media_type="image/png")
        manifest = store.build_bundle(
            [
                MultimodalSample(
                    sample_id="local-1",
                    split="train",
                    split_group="g-local",
                    messages=(
                        {"role": "user", "content": [{"type": "image", "rel_path": "images/photo.png", "asset_digest": asset.asset_digest}]},
                        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                    ),
                )
            ],
            modality="vlm",
        )
        view_dir = tmp_path / "readonly_mount"
        mounted = store.materialize_readonly_view(manifest.bundle_id, view_dir)

    work_dir = tmp_path / "local_work"
    probe_script = """
import json, os
from pathlib import Path

root = Path(os.environ["DATAFORGE_BUNDLE_ROOT"])
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
img_bytes = (root / "images" / "photo.png").read_bytes()
write_blocked = False
if os.name != "nt":
    try:
        (root / "images" / "photo.png").write_bytes(b"hacked")
    except OSError:
        write_blocked = True
print("DATAFORGE_EVENT:" + json.dumps({
    "stage": "verified_mount",
    "bundle_id": manifest["bundle_id"],
    "img_len": len(img_bytes),
    "write_blocked": write_blocked,
}), flush=True)
"""
    try:
        res = run_local_script(
            script=probe_script,
            work_dir=work_dir,
            uploads=(),
            python_executable=sys.executable,
            allow_network=False,
            readonly_mount_dirs=[mounted],
        )
    finally:
        cleanup_readonly_view(mounted)

    ev = next(e for e in res["events"] if e.get("stage") == "verified_mount")
    assert ev["bundle_id"] == manifest.bundle_id
    assert ev["img_len"] == len(img.read_bytes())
    if os.name != "nt":
        assert ev["write_blocked"] is True
    # Ensure zero duplicated image files were copied into work_dir.
    assert not (work_dir / "images").exists()

    # Reject overlapping readonly_mount_dirs inside writable work_dir.
    overlap = work_dir / "nested_mount"
    overlap.mkdir(parents=True, exist_ok=True)
    with pytest.raises(StudioError, match="overlap"):
        run_local_script(
            script="print('no')",
            work_dir=work_dir,
            uploads=(),
            python_executable=sys.executable,
            readonly_mount_dirs=[overlap],
        )

    # Verify StudioService compiles text launch through RecipeRegistry preserving recipe metadata.
    monkeypatch.setenv("DATAFORGE_ALLOW_FILE_VAULT_FALLBACK", "1")
    svc = StudioService(
        tmp_path / "svc_ws",
        local_runner=lambda **kw: {
            "events": [{"stage": "training_completed", "train_loss": 0.11, "train_rows": 1}],
            "downloaded_artifacts": {},
            "local_compute": True,
        },
    )
    launch = svc.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        records=[{"prompt": "hi", "response": "hello"}],
        execution_mode="local",
    )
    summary = launch["run"]["config_summary"]
    assert summary["recipe_id"] == "text.causal.v1"
    assert summary["recipe_version"] == "1.0.0"
    assert summary["plan_digest"].startswith("sha256:")


def _write_valid_vlm_adapter_outputs(
    download_dir: Path,
    *,
    bundle_digest: str,
    plan_digest: str,
    tamper_digest: bool = False,
) -> None:
    download_dir.mkdir(parents=True, exist_ok=True)
    cfg_bytes = b'{"peft_type":"LORA","r":16}\n'
    weights_bytes = b"safetensors-vlm-adapter"
    (download_dir / "adapter_config.json").write_bytes(cfg_bytes)
    (download_dir / "adapter_model.safetensors").write_bytes(weights_bytes)
    manifest = {
        "recipe_id": "vlm.trl_sft.v1",
        "recipe_version": "1.0.0",
        "bundle_digest": bundle_digest,
        "plan_digest": "sha256:" + ("f" * 64) if tamper_digest else plan_digest,
        "files": [
            {
                "rel_path": "adapter_config.json",
                "sha256": f"sha256:{hashlib.sha256(cfg_bytes).hexdigest()}",
                "byte_size": len(cfg_bytes),
            },
            {
                "rel_path": "adapter_model.safetensors",
                "sha256": f"sha256:{hashlib.sha256(weights_bytes).hexdigest()}",
                "byte_size": len(weights_bytes),
            },
        ],
    }
    (download_dir / "output_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_studio_service_vlm_bundles_recipes_and_fail_closed_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATAFORGE_ALLOW_FILE_VAULT_FALLBACK", "1")
    ws = tmp_path / "ws"
    img = tmp_path / "chart.png"
    img.write_bytes(_make_png_bytes(64, 64, b"chart"))

    captured_local: list[dict[str, object]] = []
    emit_mode = {"kind": "valid"}

    def fake_local_runner(**kw):
        captured_local.append(kw)
        mounts = kw.get("readonly_mount_dirs") or ()
        assert len(mounts) == 1
        mount_dir = Path(mounts[0])
        assert (mount_dir / "manifest.json").is_file()
        assert (mount_dir / "images" / "chart.png").is_file()
        # Extract plan_digest embedded in compiled script.
        plan_line = next(
            line for line in kw["script"].splitlines() if line.startswith("PLAN_DIGEST = ")
        )
        plan_digest = ast.literal_eval(plan_line.split(" = ", 1)[1])
        manifest_data = json.loads((mount_dir / "manifest.json").read_text(encoding="utf-8"))
        dl_dir = Path(kw["download_dir"])
        dl_dir.mkdir(parents=True, exist_ok=True)
        if emit_mode["kind"] == "valid":
            _write_valid_vlm_adapter_outputs(
                dl_dir,
                bundle_digest=manifest_data["bundle_digest"],
                plan_digest=plan_digest,
            )
        elif emit_mode["kind"] == "wrong_plan_digest":
            _write_valid_vlm_adapter_outputs(
                dl_dir,
                bundle_digest=manifest_data["bundle_digest"],
                plan_digest=plan_digest,
                tamper_digest=True,
            )
        # "missing_manifest" intentionally leaves download_dir without output_manifest.json.
        return {
            "events": [{"stage": "training_completed", "train_rows": 1, "train_loss": 0.08}],
            "downloaded_artifacts": {},
            "local_compute": True,
        }

    svc = StudioService(ws, local_runner=fake_local_runner)

    # 1. Listing recipes exposes Apache-2.0 VLM baseline metadata.
    recipes_resp = svc.recipes_list()
    assert recipes_resp["count"] >= 4
    vlm_recipe = next(r for r in recipes_resp["recipes"] if r["recipe_id"] == "vlm.trl_sft.v1")
    assert vlm_recipe["baseline"] == "apache-2.0-trl-peft"
    assert vlm_recipe["local_mlx_status"] == "preview_only"
    assert vlm_recipe["allow_unsloth_lgpl_default"] is False

    # 2. Register asset & build bundle via StudioService.
    asset_resp = svc.bundles_register_asset(
        source_path=str(img),
        media_type="image/png",
        metadata={"source": "unit-test"},
        rights={"license": "CC-BY-4.0"},
    )
    digest = asset_resp["asset"]["asset_digest"]

    built = svc.bundles_build(
        modality="vlm",
        samples=[
            {
                "sample_id": "v1",
                "split": "train",
                "split_group": "doc-a",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "rel_path": "images/chart.png", "asset_digest": digest},
                            {"type": "text", "text": "Summarize chart"},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "Rising trend."}]},
                ],
            }
        ],
    )
    bundle_id = built["bundle"]["bundle_id"]
    assert bundle_id.startswith("mmb-")
    listed = svc.bundles_list(modality="vlm")
    assert [b["bundle_id"] for b in listed["bundles"]] == [bundle_id]
    fetched = svc.bundles_get(bundle_id=bundle_id, verify=True)
    assert fetched["verification"]["ok"] is True

    # 3. Preview-only rejection on local_mlx before launch.
    with pytest.raises(StudioError, match="Preview-only"):
        svc.vlm_finetune_launch(
            bundle_id=bundle_id,
            base_model="Qwen/Qwen2.5-VL-3B-Instruct",
            execution_mode="local_mlx",
        )

    # 4. notebook_fallback compiles .ipynb and deterministic plan_digest without live runner.
    nb_launch = svc.vlm_finetune_launch(
        bundle_id=bundle_id,
        base_model="Qwen/Qwen2.5-VL-3B-Instruct",
        output_name="vlm_nb",
        execution_mode="notebook_fallback",
    )
    assert nb_launch["run"]["status"] == "ready_for_colab_notebook"
    assert nb_launch["plan_digest"].startswith("sha256:")
    assert Path(nb_launch["run"]["artifacts"]["notebook_path"]).is_file()

    # 5. Local synchronous launch mounts read-only view, cleans it up, and verifies output_manifest.json.
    local_ok = svc.vlm_finetune_launch(
        bundle_id=bundle_id,
        base_model="Qwen/Qwen2.5-VL-3B-Instruct",
        output_name="vlm_ok",
        execution_mode="local",
    )
    assert local_ok["run"]["status"] == "completed"
    assert local_ok["run"]["config_summary"]["verified_output_manifest"]["verified"] is True
    assert local_ok["run"]["config_summary"]["allow_unsloth_lgpl"] is False
    # Mounted read-only view directory must be cleaned up after run completes.
    assert not Path(captured_local[-1]["readonly_mount_dirs"][0]).exists()

    # 6. Missing output_manifest.json fails closed and records run status='failed'.
    emit_mode["kind"] = "missing_manifest"
    with pytest.raises(StudioError, match="output manifest"):
        svc.vlm_finetune_launch(
            bundle_id=bundle_id,
            base_model="Qwen/Qwen2.5-VL-3B-Instruct",
            output_name="vlm_missing_manifest",
            execution_mode="local",
        )
    failed_runs = [r for r in svc.runs_list()["runs"] if r["status"] == "failed"]
    assert len(failed_runs) == 1
    assert "Missing required output manifest" in (failed_runs[0].get("error") or "")
    assert not Path(captured_local[-1]["readonly_mount_dirs"][0]).exists()

    # 7. Tampered plan_digest in output_manifest.json fails closed.
    emit_mode["kind"] = "wrong_plan_digest"
    with pytest.raises(StudioError, match="plan_digest mismatch"):
        svc.vlm_finetune_launch(
            bundle_id=bundle_id,
            base_model="Qwen/Qwen2.5-VL-3B-Instruct",
            output_name="vlm_bad_plan",
            execution_mode="local",
        )


def test_studio_service_vlm_ssh_remote_stages_bundle_before_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataforge_workbench.studio.service as studio_service_mod
    from dataforge_workbench.studio.transport import TransferResult

    monkeypatch.setenv("DATAFORGE_ALLOW_FILE_VAULT_FALLBACK", "1")
    ws = tmp_path / "ws_ssh"
    img = tmp_path / "doc.png"
    img.write_bytes(_make_png_bytes(48, 48, b"doc"))

    stage_calls: list[dict[str, object]] = []
    ssh_runs: list[dict[str, object]] = []

    def fake_stage_bundle_over_ssh(host, *, vault, bundle_store, bundle_id, cancel_event=None, **_kw):
        stage_calls.append({"hostname": host.hostname, "bundle_id": bundle_id})
        manifest = bundle_store.load_bundle(bundle_id)
        return TransferResult(
            bundle_id=bundle_id,
            bundle_digest=manifest.bundle_digest,
            published_location=f"{host.remote_work_dir.rstrip('/')}/bundles/{bundle_id}",
            bytes_transferred=manifest.total_asset_bytes,
            resumed_bytes=0,
            files_total=len(manifest.shards) + len(manifest.assets) + 1,
            files_skipped=0,
            verified=True,
        )

    def fake_ssh_runner(*, host, vault, script, uploads, job_tag, download_dir, **_kw):
        import re

        assert len(stage_calls) == 1  # Bundle MUST be staged before training runs.
        staged_id = stage_calls[0]["bundle_id"]
        assert f"{host.remote_work_dir.rstrip('/')}/bundles/{staged_id}" in script
        ssh_runs.append({"job_tag": job_tag, "script": script})
        plan_line = next(
            line for line in script.splitlines() if line.startswith("PLAN_DIGEST = ")
        )
        plan_digest = ast.literal_eval(plan_line.split(" = ", 1)[1])
        m_digest = re.search(r'"bundle_digest":\s*"(sha256:[0-9a-f]{64})"', script)
        assert m_digest is not None
        bundle_digest = m_digest.group(1)
        _write_valid_vlm_adapter_outputs(
            Path(download_dir),
            bundle_digest=bundle_digest,
            plan_digest=plan_digest,
        )
        return {
            "events": [{"stage": "training_completed", "train_rows": 1, "train_loss": 0.12}],
            "downloaded_artifacts": {},
            "ssh_remote": True,
        }

    monkeypatch.setattr(studio_service_mod, "stage_bundle_over_ssh", fake_stage_bundle_over_ssh)
    svc = StudioService(ws, ssh_runner=fake_ssh_runner)
    svc.ssh_configure(hostname="gpu.example.com", username="trainer", remote_work_dir="/workspace/df")
    asset = svc.bundles_register_asset(source_path=str(img), media_type="image/png")["asset"]
    built_ssh = svc.bundles_build(
        modality="vlm",
        samples=[
            {
                "sample_id": "s1",
                "split": "train",
                "split_group": "g1",
                "messages": [
                    {"role": "user", "content": [{"type": "image", "rel_path": "images/doc.png", "asset_digest": asset["asset_digest"]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "Invoice"}]},
                ],
            }
        ],
    )
    res = svc.vlm_finetune_launch(
        bundle_id=built_ssh["bundle"]["bundle_id"],
        base_model="Qwen/Qwen2.5-VL-3B-Instruct",
        output_name="vlm_ssh_adapter",
        execution_mode="ssh_remote",
    )
    assert len(stage_calls) == 1
    assert len(ssh_runs) == 1
    assert res["run"]["status"] == "completed"
    assert res["run"]["config_summary"]["ssh_remote"] is True
    assert res["run"]["config_summary"]["verified_output_manifest"]["verified"] is True


def test_cleanup_readonly_view_retries_transient_permission_error_and_clears_readonly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataforge_workbench.studio import bundles as studio_bundles

    view_dir = tmp_path / "ro_view"
    (view_dir / "assets").mkdir(parents=True)
    ro_file = view_dir / "assets" / "sample.bin"
    ro_file.write_bytes(b"readonly-payload")
    os.chmod(ro_file, 0o444)

    real_rmtree = shutil.rmtree
    attempts = [0]

    def flaky_rmtree(path, *args, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            handler = kwargs.get("onexc") or kwargs.get("onerror")
            if handler is not None:
                handler(lambda p: os.unlink(p), str(ro_file), PermissionError("readonly"))
            raise PermissionError("transient handle lock")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(studio_bundles.shutil, "rmtree", flaky_rmtree)
    monkeypatch.setattr(studio_bundles.time, "sleep", lambda _s: None)

    cleanup_readonly_view(view_dir)
    assert attempts[0] == 2
    assert not view_dir.exists()
