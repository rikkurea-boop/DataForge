from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
import wave
from dataclasses import astuple, replace
from pathlib import Path

import pytest

from dataforge_workbench.studio import bundles
from dataforge_workbench.studio.bundles import (
    DEFAULT_WHISPER_MAX_DURATION_MS,
    AudioSttTrainingSample,
    MultimodalBundleManifest,
    MultimodalBundleStore,
    MultimodalSample,
    _compute_bundle_digest,
    cleanup_readonly_view,
    summarize_audio_stt_training_splits,
    validate_audio_stt_training_manifest,
)
from dataforge_workbench.studio.models import StudioError


def _wav(*, frames: int = 4_000, rate: int = 16_000, value: int = 0) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<h", value) * frames)
    return stream.getvalue()


@pytest.fixture
def mounted_bundle(tmp_path: Path):
    view = tmp_path / "view"

    def mount(
        *,
        clips: tuple[bytes, ...] = (_wav(),),
        media_type: str = "audio/wav",
        modality: str = "audio_stt",
        parent: bytes | None = None,
    ) -> tuple[Path, MultimodalBundleManifest]:
        samples = []
        with MultimodalBundleStore.for_workspace(tmp_path / "workspace") as store:
            parent_digest = None
            if parent is not None:
                source = tmp_path / "parent.wav"
                source.write_bytes(parent)
                parent_digest = store.register_asset(source, media_type=media_type).asset_digest
            for index, content in enumerate(clips):
                audio = tmp_path / f"clip-{index}.wav"
                audio.write_bytes(content)
                asset = store.register_asset(audio, media_type=media_type, parent_digest=parent_digest)
                samples.append(MultimodalSample(
                    sample_id=f"sample-{index}",
                    split=("train", "val", "test")[index],
                    split_group=f"recording-{index}",
                    messages=(
                        {"role": "user", "content": [
                            {"type": "text", "text": "Transcribe"},
                            {"type": "audio", "rel_path": f"audio/{audio.name}", "asset_digest": asset.asset_digest},
                        ]},
                        {"role": "assistant", "content": [{"type": "text", "text": "Xin chào"}]},
                    ),
                    target="Chào bạn" if index == 0 else None,
                ))
            manifest = store.build_bundle(samples, modality=modality)
            store.materialize_readonly_view(manifest.bundle_id, view)
        return view, manifest

    yield mount
    cleanup_readonly_view(view)


def _replace_rows(root: Path, manifest: MultimodalBundleManifest, rows: list[dict]) -> None:
    shard, = manifest.shards
    encoded = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    shard = replace(
        shard, sha256="sha256:" + hashlib.sha256(encoded).hexdigest(),
        byte_size=len(encoded), sample_count=len(rows),
    )
    manifest = replace(manifest, shards=(shard,), bundle_digest=_compute_bundle_digest(
        schema_version=manifest.schema_version,
        modality=manifest.modality,
        shards=(shard,),
        assets=manifest.assets,
        split_counts=manifest.split_counts,
        total_asset_bytes=manifest.total_asset_bytes,
    ))
    (root / shard.rel_path).chmod(0o600)
    (root / shard.rel_path).write_bytes(encoded)
    (root / "manifest.json").chmod(0o600)
    (root / "manifest.json").write_text(json.dumps(manifest.to_dict()), encoding="utf-8")


def _rows(root: Path, manifest: MultimodalBundleManifest) -> list[dict]:
    return [
        json.loads(line)
        for line in (root / manifest.shards[0].rel_path).read_text(encoding="utf-8").splitlines()
    ]


def test_training_samples_preserve_splits_transcripts_and_lineage(mounted_bundle) -> None:
    root, manifest = mounted_bundle(clips=(_wav(), _wav(value=1), _wav(value=2)))
    rows = _rows(root, manifest)
    for index, row in enumerate(rows):
        row["source_dataset_id"] = f"dataset-{index}"
    _replace_rows(root, manifest, rows)
    samples = validate_audio_stt_training_manifest(root / "manifest.json", max_duration_ms=250)
    first_asset = manifest.assets[0]
    assert samples[0] == AudioSttTrainingSample(
        sample_id="sample-0",
        audio_path=root / first_asset.rel_path,
        transcript="Chào bạn",
        split="train",
        group_id="recording-0",
        asset_id=first_asset.artifact_id,
        sha256=first_asset.asset_digest,
        duration_ms=250,
        source_dataset_id="dataset-0",
    )
    assert [(s.transcript, s.split, s.group_id, s.source_dataset_id) for s in samples[1:]] == [
        ("Xin chào", "val", "recording-1", "dataset-1"),
        ("Xin chào", "test", "recording-2", "dataset-2"),
    ]
    assert summarize_audio_stt_training_splits(samples) == {"train": 1, "val": 1, "test": 1}
    raw = json.loads((root / "manifest.json").read_bytes())
    assert validate_audio_stt_training_manifest({**raw, "bundle_root": root}) == samples
    with pytest.raises(StudioError, match="max_duration_ms=249") as err:
        validate_audio_stt_training_manifest(root, max_duration_ms=249)
    assert err.value.code == "DF618"


def test_multimodal_sample_keeps_its_six_field_tuple() -> None:
    sample = MultimodalSample("sample", "train", "group", ({"role": "user", "content": "Transcribe"},))
    assert astuple(sample) == ("sample", "train", "group", sample.messages, None, ())


def test_eval_label_is_preserved_for_canonical_validation_split(mounted_bundle) -> None:
    root, manifest = mounted_bundle(clips=(_wav(), _wav(value=1)))
    rows = _rows(root, manifest)
    rows.append({**rows[1], "sample_id": "eval-copy", "split": "eval"})
    _replace_rows(root, manifest, rows)
    samples = validate_audio_stt_training_manifest(root)
    assert summarize_audio_stt_training_splits(samples) == {"train": 1, "val": 1, "eval": 1}


def _with_wav_field(offset: int, fmt: str, value: int, clip: bytes | None = None) -> bytes:
    patched = bytearray(_wav() if clip is None else clip)
    struct.pack_into(fmt, patched, offset, value)
    return bytes(patched)


_MISALIGNED_WAV = _with_wav_field(4, "<I", 8_037, _with_wav_field(40, "<I", 8_001) + b"\0")
_DUPLICATE_FMT_WAV = _with_wav_field(4, "<I", 8_060, _wav()[:36] + _with_wav_field(34, "<H", 12)[12:])


@pytest.mark.parametrize(
    "clip",
    [
        b"RIFF\xff\xff\xff\xffWAVE", _wav()[:-2], _wav(frames=0), _wav(rate=8_000),
        _with_wav_field(20, "<H", 3), _with_wav_field(22, "<H", 2),
        _with_wav_field(28, "<I", 16_000), _with_wav_field(32, "<H", 1),
        _with_wav_field(34, "<H", 12), _MISALIGNED_WAV, _DUPLICATE_FMT_WAV,
    ],
    ids=[
        "bad-header", "truncated", "empty", "wrong-rate", "not-pcm", "not-mono",
        "wrong-byte-rate", "wrong-block-align", "12-bit", "misaligned-data", "duplicate-fmt",
    ],
)
def test_strict_training_rejects_invalid_or_unnormalized_wav(mounted_bundle, clip: bytes) -> None:
    root, _ = mounted_bundle(clips=(clip,))
    with pytest.raises(StudioError, match="normalized WAV") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"


def test_strict_wav_allows_an_ancillary_chunk_before_fmt(mounted_bundle) -> None:
    wav = _wav()
    junk = b"JUNK\x01\0\0\0x\0"
    clip = _with_wav_field(4, "<I", len(wav) + len(junk) - 8, wav[:12] + junk + wav[12:])
    root, _ = mounted_bundle(clips=(clip,))
    assert validate_audio_stt_training_manifest(root)[0].duration_ms == 250


def test_whisper_duration_limit_is_checked_before_rounding(mounted_bundle) -> None:
    root, _ = mounted_bundle(clips=(_wav(frames=480_000), _wav(frames=480_008)))
    with pytest.raises(StudioError, match="sample-1.*max_duration_ms=30000") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"
    with pytest.raises(StudioError, match="sample-1"):
        validate_audio_stt_training_manifest(root, max_duration_ms=DEFAULT_WHISPER_MAX_DURATION_MS)
    assert [s.duration_ms for s in validate_audio_stt_training_manifest(root, max_duration_ms=None)] == [30_000, 30_000]
    assert len(validate_audio_stt_training_manifest(root, max_duration_ms=30_001)) == 2


# FFmpeg-encoded silence with STREAMINFO, Vorbis comment, and one audio frame.
_FLAC = bytes.fromhex(
    "664c6143000000220140014000000000029503e800f00000014000000000000000000000000000000000"
    "8400000e0600000066666d70656700000000fff8750800013f5f00000013ab"
)
_FLAC_UNKNOWN_SAMPLES = _FLAC[:21] + bytes([_FLAC[21] & 0xF0]) + b"\0" * 4 + _FLAC[26:]
_FLAC_STREAMINFO_ONLY = (
    _FLAC[:4] + b"\x80" + _FLAC_UNKNOWN_SAMPLES[5:25] + b"\x01" + _FLAC[26:42]
)
_FLAC_PADDING = b"\x01\x01\0\x01" + bytes(65_537)
_OGG = bytes.fromhex(
    "4f676753000200000000000000000000000000000000492af6a001134f7075734865616401013801803e0000000000"
    "4f6767530000000000000000000000000000010000004995be54012e4f707573546167730600000066666d70656701"
    "00000014000000656e636f6465723d4c617663206c69626f7075734f6767530004f804000000000000000000000200"
    "00001938eb77020303b8fffeb8fffe"
)
_MP3 = base64.b64decode(
    "SUQzBAAAAAAACgAAAAAAAAAAAAD/8zjEAAAAA0gAAAAATEFNRTQuMFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVTEFNRTQuMFVVVVVV"
    "VVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/8zjEXwAAA0gAAAAAVVVVVVVVVVVV"
    "VVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV"
    "VVVVVVVVVVVVVVX/8zjEoAAAA0gAAAAAVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV"
    "VVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVU="
)
# LAME-encoded 128 kbps free-format silence with three complete frames.
_FREE_FORMAT_MP3 = (
    bytes.fromhex("fffb00c40003c00001a40000002000003480000004")
    + b"LAME4.0" + b"\x55" * 275 + b"LAME4.0" + b"\x55" * 107
    + (
        bytes.fromhex("fffb02c43903c00001a40000002000003480000004")
        + b"\x55" * 283 + b"LAME4.0" + b"\x55" * 107
    ) * 2
)
_FREE_FORMAT_MPEG1_STEREO_HEADER = bytes.fromhex("fffb0000")
_M4A = base64.b64decode(
    "AAAAIGZ0eXBNNEEgAAACAE00QSBpc282aXNvbWlzbzIAAAKEbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAA+gAAAAAAAAQAAAQAA"
    "AAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAA"
    "Aat0cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAEBAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAA"
    "AAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAFHbWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAAA+gAAAAABVxAAAAAAALWhkbHIAAAAA"
    "AAAAAHNvdW4AAAAAAAAAAAAAAABTb3VuZEhhbmRsZXIAAAAA8m1pbmYAAAAQc21oZAAAAAAAAAAAAAAAJGRpbmYAAAAcZHJlZgAA"
    "AAAAAAABAAAADHVybCAAAAABAAAAtnN0YmwAAABqc3RzZAAAAAAAAAABAAAAWm1wNGEAAAAAAAAAAQAAAAAAAAAAAAEAEAAAAAA+"
    "gAAAAAAANmVzZHMAAAAAA4CAgCUAAQAEgICAF0AVAAAAAAENiAABDYgFgICABRQIVuUABoCAgAECAAAAEHN0dHMAAAAAAAAAAAAA"
    "ABBzdHNjAAAAAAAAAAAAAAAUc3RzegAAAAAAAAAAAAAAAAAAABBzdGNvAAAAAAAAAAAAAAAobXZleAAAACB0cmV4AAAAAAAAAAEA"
    "AAABAAAAAAAAAAAAAAAAAAAAPXVkdGEAAAA1bWV0YQAAAAAAAAAhaGRscgAAAAAAAAAAbWRpcmFwcGwAAAAAAAAAAAAAAAAIaWxz"
    "dAAAAHRtb29mAAAAEG1maGQAAAAAAAAAAQAAAFx0cmFmAAAAJHRmaGQAAAA5AAAAAQAAAAAAAAKkAAAEAAAAAAQCAAAAAAAAFHRm"
    "ZHQBAAAAAAAAAAAAAAAAAAAcdHJ1bgAAAQEAAAACAAAAfAAABAAAAAFAAAAAEG1kYXQBGCAHARggBwAAAENtZnJhAAAAK3RmcmEB"
    "AAAAAAAAAQAAAAAAAAABAAAAAAAAAAAAAAAAAAACpAEBAQAAABBtZnJvAAAAAAAAAEM="
)
# FFmpeg-encoded fragmented MP4 with a single video frame and no audio track.
_VIDEO_MP4 = base64.b64decode(
    "AAAAIGZ0eXBpc29tAAACAGlzb21pc282aXNvMm1wNDEAAAMrbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAAAAAAQAA"
    "AQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAgAAAi50cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAA"
    "AAAAAAABAAAAAAAAAAAAAAAAAABAAAAAABAAAAAQAAAAAAHKbWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAAABVxAAA"
    "AAAALWhkbHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABdW1pbmYAAAAUdm1oZAAAAAEAAAAAAAAA"
    "AAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAAATVzdGJsAAAA6XN0c2QAAAAAAAAAAQAAANltcDR2AAAA"
    "AAAAAAEAAAAAAAAAAAAAAAAAAAAAABAAEABIAAAASAAAAAAAAAABEkxhdmM2My4xLjEwMSBtcGVnNAAAAAAAAAAAAAAAAAAA"
    "GP//AAAAX2VzZHMAAAAAA4CAgE4AAQAEgICAQCARAAAAAAMNQAADDUAFgICALgAAAbABAAABtYkTAAABAAAAASAAxI2IAA0A"
    "hAIUYwAAAbJMYXZjNjMuMS4xMDEGgICAAQIAAAAQcGFzcAAAAAEAAAABAAAAFGJ0cnQAAAAAAAMNQAADDUAAAAAQc3R0cwAA"
    "AAAAAAAAAAAAEHN0c2MAAAAAAAAAAAAAABRzdHN6AAAAAAAAAAAAAAAAAAAAEHN0Y28AAAAAAAAAAAAAAChtdmV4AAAAIHRy"
    "ZXgAAAAAAAAAAQAAAAEAAAAAAAAAAAAAAAAAAABhdWR0YQAAAFltZXRhAAAAAAAAACFoZGxyAAAAAAAAAABtZGlyYXBwbAAA"
    "AAAAAAAAAAAAACxpbHN0AAAAJKl0b28AAAAcZGF0YQAAAAEAAAAATGF2ZjYzLjEuMTAxAAAAcG1vb2YAAAAQbWZoZAAAAAAA"
    "AAABAAAAWHRyYWYAAAAkdGZoZAAAADkAAAABAAAAAAAAA0sAAEAAAAAAEQEBAAAAAAAUdGZkdAEAAAAAAAAAAAAAAAAAABh0"
    "cnVuAAAABQAAAAEAAAB4AgAAAAAAABltZGF0AAABswAQBwAAAbYWBRgj234AAABDbWZyYQAAACt0ZnJhAQAAAAAAAAEAAAAA"
    "AAAAAQAAAAAAAAAAAAAAAAAAA0sBAQEAAAAQbWZybwAAAAAAAABD"
)


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _mp4_with_stsd_entry(entry: bytes) -> bytes:
    stsd = _mp4_box(b"stsd", struct.pack(">II", 0, 1) + entry)
    hdlr = _mp4_box(b"hdlr", bytes(8) + b"soun")
    minf = _mp4_box(b"minf", _mp4_box(b"stbl", stsd))
    moov = _mp4_box(b"moov", _mp4_box(b"trak", _mp4_box(b"mdia", hdlr + minf)))
    return _M4A[:32] + moov + _mp4_box(b"mdat", b"\x01")


def _pad_fragmented_mp4(clip: bytes, padding: bytes, *, in_moov: bool = False) -> bytes:
    moov_end = 32 + int.from_bytes(clip[32:36], "big")
    # Relocate the fragment's absolute base offset and omit the old seek index.
    fragment = bytearray(clip[moov_end:clip.rindex(b"mfra") - 4])
    struct.pack_into(">Q", fragment, fragment.index(b"tfhd") + 12, moov_end + len(padding))
    moov = _mp4_box(b"moov", padding + clip[40:moov_end]) if in_moov else padding + clip[32:moov_end]
    return clip[:32] + moov + fragment


_LARGE_MP4_FREE_BOX = _mp4_box(b"free", bytes(65_536))


@pytest.mark.parametrize(("clip", "media_type"), [
    pytest.param(_FLAC, "audio/flac", id="flac-with-frame-and-known-sample-count"),
    (_OGG, "audio/ogg"),
    pytest.param(_FLAC_UNKNOWN_SAMPLES, "audio/flac", id="flac-with-frame-and-unknown-sample-count"),
    pytest.param(_FLAC[:42] + _FLAC_PADDING + _FLAC[42:], "audio/flac", id="known-sample-flac-with-large-padding"),
    pytest.param(
        _FLAC_UNKNOWN_SAMPLES[:42] + _FLAC_PADDING + _FLAC_UNKNOWN_SAMPLES[42:],
        "audio/flac", id="unknown-sample-flac-with-large-padding",
    ),
    pytest.param(_MP3[20:128], "audio/mpeg", id="one-complete-mpeg-frame"),
    (_MP3, "audio/mpeg"),
    pytest.param(
        _MP3[:6] + b"\0\x04\0\0" + b"\0" * 65_536 + _MP3[20:128],
        "audio/mpeg", id="mpeg-frame-after-large-id3",
    ),
    pytest.param(_FREE_FORMAT_MP3, "audio/mpeg", id="free-format-mpeg"),
    pytest.param(
        (b"\xff\xff\x00\x40" + bytes(28)) * 3,
        "audio/mpeg", id="free-format-mpeg1-layer-i-joint-stereo",
    ),
    pytest.param(
        _MP3[:6] + b"\0\x04\0\0" + bytes(65_536) + _FREE_FORMAT_MP3,
        "audio/mpeg", id="free-format-mpeg-after-large-id3",
    ),
    (_M4A, "audio/mp4"),
    pytest.param(
        _pad_fragmented_mp4(_M4A, _LARGE_MP4_FREE_BOX, in_moov=True),
        "audio/mp4", id="aac-marker-after-first-moov-chunk",
    ),
    pytest.param(
        _pad_fragmented_mp4(_M4A, _mp4_box(b"free", bytes(248)) * 260),
        "audio/mp4", id="aac-moov-after-260-free-boxes",
    ),
])
def test_relaxed_training_allows_valid_audio_headers_without_a_duration_limit(mounted_bundle, clip, media_type) -> None:
    root, _ = mounted_bundle(clips=(clip,), media_type=media_type)
    assert validate_audio_stt_training_manifest(root, require_wav=False, max_duration_ms=None)[0].duration_ms is None
    with pytest.raises(StudioError, match="audio duration is unknown"):
        validate_audio_stt_training_manifest(root, require_wav=False, max_duration_ms=250)


def test_relaxed_training_allows_flac_with_maximal_padding(mounted_bundle) -> None:
    padding = b"\x01\xff\xff\xff" + bytes(16_777_215)
    clip = _FLAC[:42] + padding + _FLAC[42:]
    root, _ = mounted_bundle(clips=(clip,), media_type="audio/flac")
    assert len(validate_audio_stt_training_manifest(root, require_wav=False, max_duration_ms=None)) == 1


@pytest.mark.parametrize("clip", [
    b"plain text disguised as audio", b"fLaC", _FLAC[:41], b"OggS", b"ID3\0",
    b"\xff\xf3\x38\xc4", b"\xff\xff\xff\xff\0", b"ftyp", _M4A[:16], b"RIFF\x04\0\0\0WAVE",
    pytest.param(_MP3[20:25], id="five-byte-mpeg-stub"),
    pytest.param(_MP3[20:127], id="mpeg-frame-short-by-one-byte"),
    pytest.param(b"\xff\xff\x10\x00" + bytes(28), id="indexed-mpeg1-layer-i-stereo-frame-too-short"),
    pytest.param(_MP3[:6] + b"\0" * 4, id="empty-id3"),
    pytest.param(_MP3[:6] + b"\0" * 4 + _MP3[20:], id="empty-id3-before-frame"),
    pytest.param(_MP3[:20], id="id3-only"),
    pytest.param(_MP3[:5] + b"\x01" + _MP3[6:], id="reserved-id3-flag"),
    pytest.param(_MP3[:9] + b"\x8a" + _MP3[10:], id="invalid-id3-size-byte"),
    pytest.param(_FREE_FORMAT_MP3[:5], id="five-byte-free-format-mpeg-stub"),
    pytest.param(_FREE_FORMAT_MP3[:417], id="single-free-format-mpeg-frame"),
    pytest.param(_FREE_FORMAT_MP3[:417 + 36], id="free-format-mpeg-truncated-second-frame"),
    pytest.param(_FREE_FORMAT_MP3[:23] + _FREE_FORMAT_MP3[417:421] + b"\0", id="free-format-sync-before-byte-24"),
    pytest.param(
        _FREE_FORMAT_MPEG1_STEREO_HEADER + bytes(20) + _FREE_FORMAT_MPEG1_STEREO_HEADER,
        id="28-byte-free-format-mpeg1-stereo-stub",
    ),
    pytest.param(
        _FREE_FORMAT_MPEG1_STEREO_HEADER + bytes(36) + _FREE_FORMAT_MPEG1_STEREO_HEADER + bytes(31),
        id="free-format-mpeg1-stereo-second-frame-short-by-one-byte",
    ),
    pytest.param(
        _FREE_FORMAT_MPEG1_STEREO_HEADER + bytes(36) + bytes.fromhex("fffa0000") + bytes(33),
        id="free-format-mpeg1-layer-iii-second-frame-with-truncated-crc-protected-payload",
    ),
    pytest.param(
        (bytes.fromhex("ffff0000") + bytes(16)) * 2,
        id="free-format-mpeg1-layer-i-stereo-frames-too-short",
    ),
    pytest.param(
        (b"\xff\xff\x00\x40" + bytes(18)) * 2,
        id="free-format-mpeg1-layer-i-joint-stereo-22-byte-frames",
    ),
    pytest.param(_MP3[:22] + b"\x08" + _MP3[23:], id="free-format-mpeg-with-nonmatching-sync"),
    pytest.param(_M4A[:32], id="ftyp-only"),
    pytest.param(_M4A[:8] + b"\0" * 4 + _M4A[12:], id="invalid-ftyp-brand"),
    pytest.param(_M4A[:676], id="mp4-with-moov-but-no-mdat"),
    pytest.param(_M4A[:792] + b"\0\0\0\x08mdat", id="mp4-empty-mdat"),
    pytest.param(_M4A[:807], id="mp4-truncated-mdat"),
    pytest.param(_M4A.replace(b"soun", b"vide").replace(b"mp4a", b"avc1"), id="mp4-no-audio-marker"),
    pytest.param(
        _pad_fragmented_mp4(_VIDEO_MP4, _LARGE_MP4_FREE_BOX, in_moov=True),
        id="video-only-mp4-with-large-moov",
    ),
    pytest.param(
        _pad_fragmented_mp4(_VIDEO_MP4, _mp4_box(b"free", bytes(65_536) + b"sounmp4a"), in_moov=True),
        id="video-only-mp4-with-audio-markers-in-large-moov-padding",
    ),
    pytest.param(
        _M4A.replace(b"stsd\0\0\0\0\0\0\0\x01", b"stsd" + bytes(8), 1),
        id="mp4-audio-handler-with-empty-stsd",
    ),
    pytest.param(_mp4_with_stsd_entry(b""), id="mp4-stsd-missing-declared-entry"),
    pytest.param(_mp4_with_stsd_entry(_mp4_box(b"mp4a", b"")), id="mp4-stsd-header-only-mp4a"),
    pytest.param(_mp4_with_stsd_entry(_mp4_box(b"avc1", bytes(78))), id="mp4-video-entry-in-audio-track"),
    pytest.param(
        _mp4_with_stsd_entry(struct.pack(">I4s", 16, b"mp4a")),
        id="mp4-stsd-entry-overruns-box",
    ),
    pytest.param(b"fLaC\x80\0\0\x22" + b"\0" * 34, id="zeroed-flac-streaminfo"),
    pytest.param(_FLAC_STREAMINFO_ONLY, id="flac-streaminfo-claims-one-sample-without-frame"),
    pytest.param(_FLAC_UNKNOWN_SAMPLES[:60] + b"\0" * 13, id="flac-no-samples-and-no-frame"),
    pytest.param(
        _FLAC_UNKNOWN_SAMPLES[:67] + bytes([_FLAC[67] ^ 1]) + _FLAC[68:],
        id="flac-unknown-sample-count-and-invalid-frame-header-crc",
    ),
    pytest.param(
        # Explicit 16-bit block size of 65,536 with a matching header CRC-8.
        _FLAC[:60] + bytes.fromhex("fff8750800ffffd3") + _FLAC[68:],
        id="flac-forbidden-65536-sample-block",
    ),
    pytest.param(_OGG[:28] + b"\x80theora" + _OGG[36:], id="ogg-non-audio-identification"),
    pytest.param(_OGG[:46], id="ogg-truncated-first-page"),
    pytest.param(
        # Recomputed page checksum for a single eight-byte packet.
        _OGG[:22] + bytes.fromhex("a7a0b562") + b"\x01\x08OpusHead",
        id="ogg-opus-identification-packet-too-short",
    ),
    pytest.param(
        # Recomputed page checksum for a 19-byte OpusHead with mapping family 1.
        _OGG[:22] + bytes.fromhex("fe3737a4") + _OGG[26:46] + b"\x01" + _OGG[47:],
        id="ogg-opus-missing-channel-mapping-table",
    ),
    pytest.param(
        # Recomputed page checksum for three output channels with mapping family 0.
        _OGG[:22] + bytes.fromhex("307716a5") + _OGG[26:37] + b"\x03" + _OGG[38:],
        id="ogg-opus-family-zero-three-channels",
    ),
    pytest.param(
        # Recomputed page checksum for an unterminated 255-byte segment.
        _OGG[:22] + bytes.fromhex("4a1711df") + b"\x01\xff" + _OGG[28:47].ljust(255, b"\0"),
        id="ogg-opus-identification-packet-unterminated",
    ),
])
def test_relaxed_training_rejects_fake_or_incomplete_audio_headers(mounted_bundle, clip) -> None:
    root, _ = mounted_bundle(clips=(clip,), media_type="audio/flac")
    with pytest.raises(StudioError, match="audio container header|valid WAV") as err:
        validate_audio_stt_training_manifest(root, require_wav=False, max_duration_ms=None)
    assert err.value.code == "DF618"


def test_training_rejects_other_modality(mounted_bundle) -> None:
    root, _ = mounted_bundle(modality="vlm")
    with pytest.raises(StudioError, match="modality='audio_stt'") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("no-audio", "exactly one audio part"),
        ("duplicate", "exactly one audio part"),
        ("image", "unsupported media part.*image"),
        ("video", "unsupported media part.*video"),
        ("escape", "Unsafe external relative path"),
        ("unlisted", "missing from the manifest"),
        ("blank-target", "transcript"),
        ("blank-assistant", "transcript"),
    ],
)
def test_training_rejects_invalid_row(mounted_bundle, mutation: str, error: str) -> None:
    root, manifest = mounted_bundle()
    rows = _rows(root, manifest)
    row = rows[0]
    prompt, audio = row["messages"][0]["content"]
    if mutation == "no-audio":
        row["messages"][0]["content"] = [prompt]
    elif mutation == "duplicate":
        row["messages"][0]["content"].append(audio)
    elif mutation in {"image", "video"}:
        row["messages"][0]["content"].append({**audio, "type": mutation})
    elif mutation in {"escape", "unlisted"}:
        audio["rel_path"] = "../outside.wav" if mutation == "escape" else "audio/elsewhere.wav"
    elif mutation == "blank-target":
        row["target"] = " \t"
    else:
        row.pop("target")
        row["messages"][1]["content"] = " \t"
    _replace_rows(root, manifest, rows)
    with pytest.raises(StudioError, match=error) as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"


def test_training_rejects_missing_asset_and_symlink_escape(mounted_bundle, tmp_path: Path) -> None:
    root, manifest = mounted_bundle()
    path = root / manifest.assets[0].rel_path
    path.parent.chmod(0o700)
    path.chmod(0o600)
    path.unlink()
    with pytest.raises(StudioError, match="Invalid audio asset") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"
    outside = tmp_path / "outside.wav"
    outside.write_bytes(_wav())
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(StudioError, match="escapes destination") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"


def test_training_rejects_audio_replaced_with_a_different_valid_wav(mounted_bundle) -> None:
    root, manifest = mounted_bundle()
    path = root / manifest.assets[0].rel_path
    path.chmod(0o600)
    path.write_bytes(_wav(value=1))
    with pytest.raises(StudioError, match="audio asset integrity mismatch") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"


@pytest.mark.parametrize("duplicate_key", ["split_group", "sha256", "asset_id"])
def test_training_rejects_cross_split_leakage(mounted_bundle, duplicate_key: str) -> None:
    root, manifest = mounted_bundle(clips=(_wav(), _wav(value=1)))
    rows = _rows(root, manifest)
    if duplicate_key == "split_group":
        rows[1]["split_group"] = rows[0]["split_group"]
    else:
        first, second = manifest.assets
        if duplicate_key == "sha256":
            second = replace(second, asset_digest=first.asset_digest)
            rows[1]["messages"][0]["content"][1]["asset_digest"] = first.asset_digest
        else:
            second = replace(second, artifact_id=first.artifact_id)
        manifest = replace(manifest, assets=(first, second))
    rows[1]["split"] = "eval"
    _replace_rows(root, manifest, rows)
    with pytest.raises(StudioError, match="split leakage") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"


def test_legacy_manifest_loads_parent_digest_and_training_rejects_split_leakage(mounted_bundle) -> None:
    root, manifest = mounted_bundle(clips=(_wav(), _wav(frames=2_000)))
    raw = json.loads((root / "manifest.json").read_bytes())
    assert "digest_version" not in raw
    parent_digest = manifest.assets[0].asset_digest
    raw["assets"][1]["parent_digest"] = parent_digest
    loaded = MultimodalBundleManifest.from_dict(raw)
    assert loaded.digest_version == 1
    assert loaded.assets[1].parent_digest == parent_digest
    assert loaded.to_dict() == raw

    with pytest.raises(StudioError, match="split leakage") as err:
        validate_audio_stt_training_manifest({**raw, "bundle_root": root})
    assert err.value.code == "DF618"


@pytest.mark.parametrize("mutation", ["remove-parent", "remove-version", "downgrade-version", "remove-both"])
def test_version_two_manifest_rejects_lineage_or_version_tampering(mounted_bundle, mutation: str) -> None:
    parent = _wav(frames=8_000)
    root, manifest = mounted_bundle(parent=parent)
    raw = json.loads((root / "manifest.json").read_bytes())
    assert raw["digest_version"] == manifest.digest_version == 2
    assert manifest.assets[0].parent_digest == "sha256:" + hashlib.sha256(parent).hexdigest()
    assert MultimodalBundleManifest.from_dict(raw) == manifest

    if mutation in ("remove-parent", "remove-both"):
        del raw["assets"][0]["parent_digest"]
    if mutation in ("remove-version", "remove-both"):
        del raw["digest_version"]
    elif mutation == "downgrade-version":
        raw["digest_version"] = 1
    with pytest.raises(StudioError, match="Bundle manifest digest verification failed") as err:
        MultimodalBundleManifest.from_dict(raw)
    assert err.value.code == "DF618"


@pytest.mark.parametrize("version", [True, False, 1.0, 2.0, 0, 3, "2", None])
def test_manifest_rejects_invalid_digest_version(mounted_bundle, version) -> None:
    _, manifest = mounted_bundle()
    raw = {**manifest.to_dict(), "digest_version": version}
    with pytest.raises(StudioError, match="Unsupported bundle digest_version") as err:
        MultimodalBundleManifest.from_dict(raw)
    assert err.value.code == "DF618"


def test_training_preserves_clip_bounds_and_manifest_lineage(mounted_bundle) -> None:
    root, manifest = mounted_bundle()
    rows = _rows(root, manifest)
    rows[0]["messages"][0]["content"][1].update(clip_start_ms=0, clip_end_ms=250)
    _replace_rows(root, manifest, rows)
    raw = json.loads((root / "manifest.json").read_bytes())
    sample, = validate_audio_stt_training_manifest({**raw, "bundle_root": root, "source_dataset_id": "set"})
    assert (sample.clip_start_ms, sample.clip_end_ms, sample.source_dataset_id) == (0, 250, "set")


@pytest.mark.parametrize(("start", "end"), [(None, 20), (10, None), (-1, 20), (10, 10), (20, 10), (0, 251), (False, 20)])
def test_training_rejects_invalid_clip_bounds(mounted_bundle, start, end) -> None:
    root, manifest = mounted_bundle()
    rows = _rows(root, manifest)
    rows[0]["messages"][0]["content"][1].update(clip_start_ms=start, clip_end_ms=end)
    _replace_rows(root, manifest, rows)
    with pytest.raises(StudioError, match="clip_start_ms|clip_end_ms") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"


@pytest.mark.parametrize("require_wav", [True, False])
def test_training_rejects_clip_end_past_exact_wav_duration(mounted_bundle, require_wav) -> None:
    root, manifest = mounted_bundle(clips=(_wav(frames=15),))
    rows = _rows(root, manifest)
    rows[0]["messages"][0]["content"][1].update(clip_start_ms=0, clip_end_ms=1)
    _replace_rows(root, manifest, rows)
    with pytest.raises(StudioError, match="sample-0.*clip_end_ms") as err:
        validate_audio_stt_training_manifest(root, require_wav=require_wav)
    assert err.value.code == "DF618"


@pytest.mark.parametrize(("limit", "error"), [
    ("_MAX_AUDIO_STT_MANIFEST_BYTES", "manifest exceeds"),
    ("_MAX_AUDIO_STT_LINE_BYTES", "JSONL line exceeds"),
])
def test_training_rejects_oversized_manifest_or_line(mounted_bundle, monkeypatch, limit, error) -> None:
    root, _ = mounted_bundle()
    monkeypatch.setattr(bundles, limit, 100)
    with pytest.raises(StudioError, match=error) as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"


def test_training_rejects_asset_size_mismatch_before_hashing(mounted_bundle, monkeypatch) -> None:
    root, manifest = mounted_bundle()
    path = root / manifest.assets[0].rel_path
    path.chmod(0o600)
    path.write_bytes(_wav(frames=4_001))

    def unexpected_hash(stream):
        pytest.fail("mismatched asset was hashed")

    monkeypatch.setattr(bundles, "_stream_hash_and_size", unexpected_hash)
    with pytest.raises(StudioError, match="audio asset byte_size mismatch") as err:
        validate_audio_stt_training_manifest(root)
    assert err.value.code == "DF618"
