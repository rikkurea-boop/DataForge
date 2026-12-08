from __future__ import annotations

import hashlib
import io
import struct
import wave
import zlib

import pytest

from dataforge_workbench.studio import bundle_dedup as dedup
from dataforge_workbench.studio.bundles import (
    STUDIO_MIGRATIONS_DIR,
    MultimodalAssetRecord,
    MultimodalBundleManifest,
    MultimodalBundleStore,
    MultimodalSample,
)
from dataforge_workbench.studio.models import StudioError


def _digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _register(store, tmp_path, name, data=None, *, media_type="application/octet-stream", **kwargs):
    path = tmp_path / name
    path.write_bytes(data if data is not None else name.encode())
    return store.register_asset(path, media_type=media_type, **kwargs)


def _sample(name, split, asset=None, *, text=""):
    return MultimodalSample(
        sample_id=name,
        split=split,
        split_group=name,
        messages=({"role": "user", "content": text},),
        asset_refs=((asset.asset_digest, f"assets/{name}"),) if asset else (),
    )


def _chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def _png(width, height, raw, *, color=0, depth=8, palette=b""):
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, 0))
        + (_chunk(b"PLTE", palette) if palette else b"")
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _filtered_png(mode, *, offset=0):
    encoded = bytearray()
    previous = bytes(9)
    for y in range(8):
        row = bytes(230 - 20 * x - y + offset for x in range(9))
        encoded.append(mode)
        for x, pixel in enumerate(row):
            left = row[x - 1] if x else 0
            diagonal = previous[x - 1] if x else 0
            up = previous[x]
            target = left + up - diagonal
            paeth = min((left, up, diagonal), key=lambda value: abs(value - target))
            predictor = (0, left, up, (left + up) // 2, paeth)[mode]
            encoded.append((pixel - predictor) % 256)
        previous = row
    return _png(9, 8, encoded)


def _wav(*, width=2, factor=1):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, width, 8_000, 0, "NONE", "not compressed"))
        for index in range(65):
            amplitude = ((index * 11) % 21 + 1) * factor
            datum = bytes([128 + amplitude]) if width == 1 else amplitude.to_bytes(width, "little", signed=True)
            wav.writeframes(datum * 100)
    return stream.getvalue()


def test_migration_upgrades_v2_preserving_assets_and_bundle(tmp_path):
    workspace = tmp_path / "ws"
    external = _digest(b"missing")
    with MultimodalBundleStore.for_workspace(workspace) as store:
        child = _register(store, tmp_path, "legacy", parent_digest=external)
        manifest = store.build_bundle([_sample("legacy", "train", child)], modality="text")
        with store.state_repo.transaction() as conn:
            conn.execute("DROP TABLE asset_lineage_edges")
            conn.execute("DROP TABLE asset_fingerprints")
            conn.execute("DELETE FROM schema_migrations WHERE version = 3")
    with MultimodalBundleStore.for_workspace(workspace) as store:
        assert [row[0] for row in store.state_repo.migration_rows()] == [1, 2, 3]
        assert store.get_asset(child.asset_digest) == child
        assert store.resolve_transitive_lineage(child.asset_digest) == ((), (external,))
        assert store.verify_bundle(manifest.bundle_id)["ok"]
        sql = (STUDIO_MIGRATIONS_DIR / "0003_multimodal_lineage.sql").read_text()
        conn = store.state_repo._connection
        conn.executescript(sql)
        assert [tuple(row) for row in conn.execute("SELECT child_digest, parent_digest FROM asset_lineage_edges")] == [
            (child.asset_digest, external),
        ]
        assert [tuple(row) for row in conn.execute("SELECT asset_digest, lineage_unverified_root FROM asset_fingerprints")] == [
            (external, 1),
        ]
        assert store.audit_split_leakage(manifest.bundle_id)["unverified_lineage_roots"] == [external]
    with MultimodalBundleStore.for_workspace(workspace) as store:
        assert store.load_bundle(manifest.bundle_id) == manifest


def test_multi_parent_diamond_late_root_and_legacy_primary(tmp_path):
    external = _digest(b"external")
    with MultimodalBundleStore.for_workspace(tmp_path / "ws") as store:
        root = _register(store, tmp_path, "root")
        branch = _register(store, tmp_path, "branch", parent_digests=[root.asset_digest, external])
        child = _register(
            store, tmp_path, "child", parent_digest=root.asset_digest,
            parent_digests=[branch.asset_digest, root.asset_digest, branch.asset_digest],
        )
        assert child.parent_digest == root.asset_digest
        assert child.parent_digests == (root.asset_digest, branch.asset_digest)
        assert MultimodalAssetRecord.from_dict(child.to_dict()) == child
        assert store.resolve_root_lineage(child.asset_digest) == root.asset_digest
        assert store.resolve_transitive_lineage(child.asset_digest) == ((root.asset_digest,), (external,))
        lineage = store.build_bundle([_sample("derived", "train", child)], modality="text")
        assert lineage.lineage_roots == (root.asset_digest,)
        assert lineage.unverified_lineage_roots == (external,)
        assert MultimodalBundleManifest.from_dict(lineage.to_dict()) == lineage
        legacy = {key: value for key, value in lineage.to_dict().items()
                  if key not in ("lineage_roots", "unverified_lineage_roots")}
        assert MultimodalBundleManifest.from_dict(legacy).lineage_roots == ()
        new_root = _register(store, tmp_path, "external")
        assert new_root.asset_digest == external
        assert store.resolve_transitive_lineage(child.asset_digest) == (tuple(sorted((root.asset_digest, external))), ())
        assert store.audit_split_leakage(lineage.bundle_id)["unverified_lineage_roots"] == []
        assert store._fingerprint_row(external)["lineage_unverified_root"] == 0
        assert store.build_bundle([_sample("derived", "train", child)], modality="text") == lineage


def test_multi_parent_cycle_rolls_back_and_checks_legacy_column(tmp_path):
    future_digest = _digest(b"future")
    with MultimodalBundleStore.for_workspace(tmp_path / "ws") as store:
        child = _register(store, tmp_path, "child", parent_digest=future_digest)
        conn = store.state_repo._connection
        conn.execute("DELETE FROM asset_lineage_edges WHERE child_digest = ?", (child.asset_digest,))
        with pytest.raises(StudioError, match="Cycle") as exc:
            _register(store, tmp_path, "future", parent_digests=[child.asset_digest])
        assert exc.value.code == "DF618"
        assert store.get_asset(future_digest) is None
        assert store.resolve_transitive_lineage(child.asset_digest) == ((), (future_digest,))
        assert conn.execute("SELECT COUNT(*) FROM asset_lineage_edges").fetchone()[0] == 0
        with pytest.raises(StudioError, match="cannot reference the asset itself"):
            _register(store, tmp_path, "child", parent_digests=[child.asset_digest])


def test_reregister_merges_edges_and_shared_secondary_root_blocks_build(tmp_path):
    with MultimodalBundleStore.for_workspace(tmp_path / "ws") as store:
        left_root = _register(store, tmp_path, "left-root")
        right_root = _register(store, tmp_path, "right-root")
        external = _digest(b"external")
        left = _register(store, tmp_path, "left", parent_digest=left_root.asset_digest)
        right = _register(store, tmp_path, "right", parent_digest=right_root.asset_digest, parent_digests=[external])
        updated = _register(store, tmp_path, "left", parent_digests=[external, external])
        assert updated.parent_digests == (left_root.asset_digest, external)
        assert len([asset for asset in store.list_assets() if asset["asset_digest"] == left.asset_digest]) == 1
        assert store.resolve_root_lineage(right.asset_digest) == right_root.asset_digest
        with pytest.raises(StudioError, match="lineage root") as exc:
            store.build_bundle([_sample("l", "train", left), _sample("r", "test", right)], modality="text")
        assert exc.value.code == "DF618"


def test_bundle_commit_rechecks_lineage_after_concurrent_registration(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    with MultimodalBundleStore.for_workspace(workspace) as store:
        root = _register(store, tmp_path, "root")
        left = _register(store, tmp_path, "left", parent_digest=root.asset_digest)
        right = _register(store, tmp_path, "right")
        publish = store.artifact_store.publish_atomic

        def publish_with_lineage_change(temp, *, artifact_id):
            result = publish(temp, artifact_id=artifact_id)
            if artifact_id.startswith("mm-manifest:"):
                with MultimodalBundleStore.for_workspace(workspace) as other:
                    _register(other, tmp_path, "right", parent_digests=[root.asset_digest])
            return result

        monkeypatch.setattr(store.artifact_store, "publish_atomic", publish_with_lineage_change)
        with pytest.raises(StudioError, match="lineage root"):
            store.build_bundle([_sample("l", "train", left), _sample("r", "test", right)], modality="text")
        assert store.list_bundles() == []
        state, = store.state_repo._connection.execute("SELECT commit_state FROM multimodal_bundle_commits")
        assert state["commit_state"] == "aborted"


@pytest.mark.parametrize("mode", range(5))
def test_png_dhash_all_filters(mode):
    assert dedup.image_dhash(io.BytesIO(_filtered_png(mode))) == "ffffffffffffffff"


@pytest.mark.parametrize(("color", "depth", "row", "palette"), [
    (0, 1, b"\x80\x00", b""),
    (0, 16, b"\xff\xff" + b"\x00\x00" * 8, b""),
    (2, 8, b"\xff" * 3 + b"\x00" * 24, b""),
    (3, 2, b"\x40\x00\x00", b"\x00\x00\x00\xff\xff\xff"),
    (4, 8, b"\x00\x00" + b"\x00\xff" * 8, b""),
    (6, 8, b"\x00" * 4 + b"\x00\x00\x00\xff" * 8, b""),
])
def test_png_supported_color_and_depth(color, depth, row, palette):
    image = _png(9, 1, b"\0" + row, depth=depth, color=color, palette=palette)
    assert dedup.image_dhash(io.BytesIO(image)) == "8080808080808080"


def test_bounded_image_and_audio_decoding():
    assert dedup.image_dhash(io.BytesIO(_png(1, 1, b"\0" * 500_000))) is None
    assert dedup.image_dhash(io.BytesIO(_png(100_000, 100_000, b"\0"))) is None
    assert dedup.image_dhash(io.BytesIO(_filtered_png(0)), max_bytes=20) is None
    assert dedup.image_dhash(io.BytesIO(_filtered_png(0)), max_pixels=71) is None
    audio = _wav()
    assert dedup.wav_fingerprint(io.BytesIO(audio), max_bytes=100) is None
    assert dedup.wav_fingerprint(io.BytesIO(audio), max_duration_ms=50) is None
    assert dedup.wav_fingerprint(io.BytesIO(audio[:-2])) is None


def test_header_stripped_fallbacks_are_tagged_and_content_sensitive():
    def jpeg(memo, pixel):
        return b"\xff\xd8\xff\xfe\x00\x03" + memo + b"\xff\xda\x00\x02" + pixel + b"\xff\xd9"

    def gif(memo, pixel):
        return (
            b"GIF89a\x01\0\x01\0\x80\0\0" + b"\0\0\0\xff\xff\xff"
            + b"\x21\xfe\x01" + memo + b"\0"
            + b"\x2c\0\0\0\0\x01\0\x01\0\0\x02\x02" + pixel + b"\x01\0\x3b"
        )

    def webp(memo, pixel):
        def chunk(kind, value):
            return kind + struct.pack("<I", len(value)) + value + b"\0" * (len(value) % 2)

        data = b"WEBP" + chunk(b"EXIF", memo) + chunk(b"VP8L", pixel)
        return b"RIFF" + struct.pack("<I", len(data)) + data

    for fmt, make in (("jpeg", jpeg), ("gif", gif), ("webp", webp)):
        original = dedup.image_dhash(io.BytesIO(make(b"a", b"x")))
        updated = dedup.image_dhash(io.BytesIO(make(b"b", b"x")))
        changed = dedup.image_dhash(io.BytesIO(make(b"a", b"y")))
        assert original == updated and original.startswith(fmt + ":")
        assert changed and not dedup.fingerprints_match(changed, original)
        assert not dedup.fingerprints_match(original, "0000000000000000")


def test_wav_energy_text_similarity_hamming_and_temporal_overlap():
    hashes = {dedup.wav_fingerprint(io.BytesIO(_wav(width=width, factor=width))) for width in (1, 2, 3, 4)}
    assert len(hashes) == 1 and None not in hashes and len(hashes.pop()) == 16
    words = "one two three four five six seven eight nine ten eleven twelve"
    original, related = dedup.text_shingles(words), dedup.text_shingles(words.upper() + " thirteen")
    assert dedup.jaccard_similarity(original, related) == pytest.approx(10 / 11)
    assert dedup.text_shingles("CAFÉ, déjà.") == dedup.text_shingles("cafe\u0301 déjà")
    assert dedup.hamming_distance(dedup.text_simhash(original), dedup.text_simhash(original)) == 0
    assert dedup.hamming_distance(0, "3f") == 6
    assert dedup.fingerprints_match("00", "3f") and not dedup.fingerprints_match("00", "7f")
    assert dedup.temporal_overlap("a", 0, 10, "a", 10, 20)
    assert not dedup.temporal_overlap("a", 0, 10, "a", 11, 20)
    assert not dedup.temporal_overlap("a", 0, 10, "b", 0, 10)


def test_audit_within_bundle_finds_all_near_duplicate_modalities_and_overlap(tmp_path):
    source = _digest(b"master-timeline")
    text = "one two three four five six seven eight nine ten eleven twelve"
    with MultimodalBundleStore.for_workspace(tmp_path / "ws") as store:
        left_image = _register(store, tmp_path, "left.png", _filtered_png(0), media_type="image/png")
        right_image = _register(store, tmp_path, "right.png", _filtered_png(4, offset=3), media_type="image/png")
        left_audio = _register(
            store, tmp_path, "left.wav", _wav(), media_type="audio/wav",
            source_media_digest=source, segment_start_ms=0, segment_end_ms=100,
        )
        right_audio = _register(
            store, tmp_path, "right.wav", _wav(factor=2), media_type="audio/wav",
            metadata={"source_media_digest": source, "segment_start_ms": 80, "segment_end_ms": 180},
        )
        left_text = _register(store, tmp_path, "left.txt", text.encode(), media_type="text/plain")
        right_text = _register(store, tmp_path, "right.txt", (text + " thirteen").encode(), media_type="text/plain")
        samples = [
            _sample("l-image", "train", left_image), _sample("r-image", "val", right_image),
            _sample("l-audio", "train", left_audio), _sample("r-audio", "val", right_audio),
            _sample("l-text", "train", left_text), _sample("r-text", "val", right_text),
        ]
        manifest = store.build_bundle(samples, modality="vlm")
        report = store.audit_split_leakage(manifest.bundle_id)
        assert not report["clean"]
        assert {finding["type"] for finding in report["findings"]} == {
            "perceptual_near_duplicate", "audio_near_duplicate", "temporal_overlap", "text_near_duplicate",
        }
        overlap, = (finding for finding in report["findings"] if finding["type"] == "temporal_overlap")
        assert overlap["source_media_digest"] == source
        assert overlap["left_interval_ms"] == [0, 100]
        assert overlap["right_interval_ms"] == [80, 180]
        with pytest.raises(StudioError, match="Split leakage") as exc:
            store.audit_split_leakage(manifest.bundle_id, fail_on_leakage=True)
        assert exc.value.code == "DF618"
        # Emulate assets registered before fingerprint caching was introduced.
        store.state_repo._connection.execute("DELETE FROM asset_fingerprints")
        legacy_report = store.audit_split_leakage(manifest.bundle_id)
        assert {finding["type"] for finding in legacy_report["findings"]} == {
            "perceptual_near_duplicate", "audio_near_duplicate", "text_near_duplicate",
        }
        _register(store, tmp_path, "right.wav", _wav(factor=2), media_type="audio/wav")
        cached = store._fingerprint_row(right_audio.asset_digest)
        assert (cached["source_media_digest"], cached["segment_start_ms"], cached["segment_end_ms"]) == (source, 80, 180)


def test_cross_bundle_wildcard_exact_lineage_and_inline_text(tmp_path):
    with MultimodalBundleStore.for_workspace(tmp_path / "ws") as store:
        shared = _register(store, tmp_path, "shared")
        external = _digest(b"external")
        left = _register(store, tmp_path, "left", parent_digests=[external])
        right = _register(store, tmp_path, "right", parent_digests=[external])
        text = "a long training sentence with enough words for checking overlap"
        a = store.build_bundle([
            _sample("train-exact", "train", shared), _sample("train-ancestor", "train", left),
            _sample("train-text", "train", text=text),
        ], modality="text")
        b = store.build_bundle([
            _sample("test-exact", "test", shared), _sample("test-ancestor", "test", right),
            _sample("test-text", "test", text=text.upper()),
        ], modality="text")
        c = store.build_bundle([_sample("other", "train", shared)], modality="text")
        assert store.audit_split_leakage(a.bundle_id)["clean"]
        assert store.audit_split_leakage(a.bundle_id, cross_bundle_ids=[c.bundle_id])["clean"]
        report = store.audit_split_leakage(a.bundle_id, cross_bundle_ids=[b.bundle_id])
        assert report["unverified_lineage_roots"] == [external]
        assert {finding["type"] for finding in report["findings"]} == {
            "exact_digest", "shared_lineage_root", "text_near_duplicate",
        }
        wildcard = store.audit_split_leakage(a.bundle_id, cross_bundle_ids=["*"])
        assert set(wildcard["bundle_ids"]) == {a.bundle_id, b.bundle_id, c.bundle_id}
        assert len(wildcard["findings"]) == len(report["findings"]) + 1
        with pytest.raises(StudioError, match="Unknown multimodal bundle"):
            store.audit_split_leakage(a.bundle_id, cross_bundle_ids=["missing"])
