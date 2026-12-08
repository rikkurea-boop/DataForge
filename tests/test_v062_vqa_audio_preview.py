"""Preview bounds, PCM decoding, held-out extraction, and desktop RPC wiring."""

from __future__ import annotations

import base64
import io
import json
import wave
from pathlib import Path
from uuid import uuid4

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.__main__ import _write_message
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import (
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    parse_request,
)
from dataforge_workbench.studio import media_preview
from dataforge_workbench.studio.bundles import MultimodalBundleStore, MultimodalSample
from dataforge_workbench.studio.media_preview import (
    MAX_PREVIEW_BYTES,
    build_audio_waveform_preview,
    build_vqa_asset_preview,
    extract_held_out_samples,
    fit_bundle_previews,
)
from dataforge_workbench.studio.models import StudioError

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLttAAAAABJRU5ErkJggg=="
)
_DIGEST = "sha256:" + "a" * 64


@pytest.fixture
def store(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    init_workspace(workspace)
    with MultimodalBundleStore.for_workspace(workspace) as bundle_store:
        yield bundle_store


def _png(path: Path, size: int = len(_PNG)) -> bytes:
    data = _PNG.ljust(size, b"\0")
    path.write_bytes(data)
    return data


def _request(workspace: Path, **options: object):
    return parse_request(json.dumps({
        "protocol": PROTOCOL_VERSION, "type": "request", "id": str(uuid4()),
        "method": "studio.bundles.get",
        "payload": {"workspace": str(workspace), "bundle_id": "mmb-sample", **options},
    }).encode())


@pytest.mark.parametrize("options", [
    {"preview_asset_digest": "../secret"},
    {"preview_asset_digest": "sha256:" + "+" + "a" * 63},
    {"preview_asset_digest": "sha256:" + "a" * 63},
    {"preview_asset_digest": ""},
    {"preview_max_bytes": 0},
    {"preview_max_bytes": 262_145},
    {"preview_max_bytes": True},
    {"preview_max_bytes": 1.0},
    {"preview_max_bytes": ""},
    {"waveform_bins": 7},
    {"waveform_bins": "513"},
    {"waveform_bins": None},
    {"include_waveform": "yes"},
    {"include_waveform": ""},
    {"include_held_out_samples": 1},
    {"include_held_out_samples": "False"},
    {"unexpected": "true"},
])
def test_bundle_get_rejects_invalid_preview_fields(tmp_path, options):
    with pytest.raises(ProtocolFault) as error:
        _request(tmp_path, **options)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("numeric,flag", [(True, False), (False, True)])
def test_bundle_get_normalizes_json_scalars_and_preserves_strings(tmp_path, numeric, flag):
    request = _request(
        tmp_path, preview_asset_digest=_DIGEST, preview_max_bytes=262_144 if numeric else "262144",
        waveform_bins=8 if numeric else "8", include_waveform=flag, include_held_out_samples="true",
    )
    assert request.payload["preview_max_bytes"] == "262144"
    assert request.payload["waveform_bins"] == "8"
    assert request.payload["include_waveform"] == str(flag).lower()
    assert request.payload["include_held_out_samples"] == "true"


def test_asset_preview_observes_exact_byte_cap(store, tmp_path):
    image = tmp_path / "image.png"
    pixels = _png(image, MAX_PREVIEW_BYTES)
    asset = store.register_asset(image, media_type="image/png", metadata={"width": 1, "height": 1})
    preview = build_vqa_asset_preview(store, asset.asset_digest)
    assert preview["truncated"] is False
    assert preview["metadata"] == {"width": 1, "height": 1}
    assert base64.b64decode(preview["data_uri"].removeprefix("data:image/png;base64,")) == pixels
    assert len(json.dumps(preview).encode()) < MAX_PAYLOAD_BYTES
    lower_cap = build_vqa_asset_preview(store, asset.asset_digest, max_bytes=MAX_PREVIEW_BYTES - 1)
    assert lower_cap["truncated"] is True
    assert "data_uri" not in lower_cap
    assert "data_base64" not in lower_cap

    _png(image, MAX_PREVIEW_BYTES + 1)
    asset = store.register_asset(image, media_type="image/png")
    preview = build_vqa_asset_preview(store, asset.asset_digest, max_bytes=MAX_PREVIEW_BYTES * 2)
    assert preview["truncated"] is True
    assert preview["byte_size"] == MAX_PREVIEW_BYTES + 1
    assert preview["max_bytes"] == MAX_PREVIEW_BYTES
    assert "data_uri" not in preview
    assert "data_base64" not in preview


def test_thumbnail_refuses_link_substitution(store, tmp_path):
    image = tmp_path / "image.png"
    _png(image)
    asset = store.register_asset(image, media_type="image/png")
    artifact = store.artifact_store._path_for_id(asset.artifact_id)
    artifact.unlink()
    try:
        artifact.symlink_to(image)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Creating symlinks requires privileges on some Windows hosts")
    with pytest.raises(StudioError, match="unreadable preview asset"):
        build_vqa_asset_preview(store, asset.asset_digest)


@pytest.mark.parametrize("sample_width", [1, 2, 3, 4])
def test_waveform_peaks_are_normalized_across_stereo_chunks(store, tmp_path, sample_width):
    path = tmp_path / "speech.wav"
    full_scale = 1 << (sample_width * 8 - 1)
    frames_per_bin = 10_000

    def pcm(value):
        if sample_width == 1:
            return bytes([128 + value])
        return value.to_bytes(sample_width, "little", signed=True)

    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, sample_width, 8000, 0, "NONE", "not compressed"))
        for step in range(1, 9):
            silence = pcm(0) * (2 * frames_per_bin - 1)
            wav.writeframes(silence + pcm(-step * full_scale // 8))
    asset = store.register_asset(path, media_type="audio/wav")
    waveform = build_audio_waveform_preview(store, asset.asset_digest, bins=8)
    assert waveform["available"] is True
    assert waveform["duration_ms"] == 10_000
    assert waveform["sample_rate"] == 8000
    assert waveform["channels"] == 2
    assert waveform["peaks"] == [step / 8 for step in range(1, 9)]


def test_non_wav_degrades_with_optional_probe_results(store, tmp_path, monkeypatch):
    mp3 = tmp_path / "audio.mp3"
    mp3.write_bytes(b"ID3")
    asset = store.register_asset(mp3, media_type="audio/mpeg", metadata={"duration_ms": 123})
    monkeypatch.setattr(media_preview.shutil, "which", lambda name: None)
    monkeypatch.setattr(media_preview.importlib.util, "find_spec", lambda name: None)
    waveform = build_audio_waveform_preview(store, asset.asset_digest)
    assert waveform["available"] is False
    assert waveform["reason"] == "unsupported_wav"
    assert waveform["duration_ms"] == 123
    assert waveform["ffmpeg_available"] is False
    assert waveform["faster_whisper_available"] is False


def test_held_out_selection_bypasses_training_and_caps_sample_count(store):
    samples = [
        MultimodalSample(
            sample_id=f"sample-{index}", split="train" if index == 0 else "val" if index < 28 else "test",
            split_group=f"group-{index}",
            messages=(
                {"role": "user", "content": f"Prompt {index}"},
                {"role": "assistant", "content": "Previous reply"},
                {"role": "assistant", "content": "Final reference"},
            ),
            target="Explicit reference" if index == 1 else None,
        )
        for index in range(55)
    ]
    manifest = store.build_bundle(samples, modality="text", max_samples_per_shard=1)
    held_out = extract_held_out_samples(store, manifest, limit=100)
    assert len(held_out) == 50
    assert {sample["split"] for sample in held_out} == {"val", "test"}
    assert held_out[0]["prompt"] == "Prompt 1"
    assert held_out[0]["reference"] == "Explicit reference"
    assert held_out[1]["reference"] == "Final reference"
    assert all("output" not in sample for sample in held_out)
    assert extract_held_out_samples(store, manifest, limit=1) == held_out[:1]
    assert extract_held_out_samples(store, manifest, limit=0) == []


def test_held_out_skips_oversized_row_and_loads_next_sample(store):
    samples = [
        MultimodalSample("long", "val", "val-group", ({"role": "user", "content": "x" * 270_000},)),
        MultimodalSample("short", "test", "test-group", ({"role": "user", "content": "show me"},)),
    ]
    manifest = store.build_bundle(samples, modality="text")
    assert [sample["sample_id"] for sample in extract_held_out_samples(store, manifest)] == ["short"]


def test_bundle_response_reserves_ipc_space_for_the_manifest():
    bundle = {"notes": "x" * 800_000}
    sample = {"sample_id": "small", "reference": "a"}
    response = fit_bundle_previews({
        "bundle": bundle,
        "asset_preview": {"truncated": False, "data_uri": "x" * 349_528},
        "held_out_samples": [sample, {"sample_id": "large", "reference": "á" * 125_000}],
    }, max_bytes=MAX_PAYLOAD_BYTES - 1024)
    assert response["bundle"] == bundle
    assert response["asset_preview"] == {"truncated": True, "truncation_reason": "ipc_limit"}
    assert response["held_out_samples"] == [sample]
    frame = io.BytesIO()
    _write_message(frame, {"protocol": PROTOCOL_VERSION, "result": response})
    assert frame.tell() < MAX_PAYLOAD_BYTES


def test_bundle_get_dispatch_returns_safe_enriched_response(store, tmp_path, monkeypatch):
    monkeypatch.setenv("DATAFORGE_ALLOW_FILE_VAULT_FALLBACK", "1")
    image = tmp_path / "page.png"
    _png(image, MAX_PREVIEW_BYTES)
    asset = store.register_asset(image, media_type="image/png")
    ref = {"asset_digest": asset.asset_digest, "rel_path": "images/page.png"}
    sample = MultimodalSample(
        "page", "val", "doc",
        ({"role": "user", "content": [{"type": "image", **ref}, {"type": "text", "text": "Read it"}]},
         {"role": "assistant", "content": "Tài liệu"}),
    )
    manifest = store.build_bundle([sample], modality="vlm")
    adapter = DesktopAdapter(start_workers=False)
    try:
        request = _request(
            tmp_path / "ws", bundle_id=manifest.bundle_id, verify=True, preview_asset_digest=asset.asset_digest,
            include_held_out_samples=True, include_waveform=True,
        )
        result = adapter.dispatch(request)
        assert result["bundle"] == manifest.to_dict()
        assert result["verification"]["ok"] is True
        assert result["asset_preview"]["data_uri"].startswith("data:image/png;base64,")
        assert result["waveform_preview"]["reason"] == "not_audio"
        assert result["held_out_samples"][0]["asset_refs"] == [ref]
        assert result["held_out_samples"][0]["reference"] == "Tài liệu"
        frame = io.BytesIO()
        _write_message(frame, {"protocol": PROTOCOL_VERSION, "result": result})
        assert frame.tell() < MAX_PAYLOAD_BYTES

        unrelated = tmp_path / "unrelated.png"
        _png(unrelated)
        unrelated_asset = store.register_asset(unrelated, media_type="image/png")
        with pytest.raises(ProtocolFault) as error:
            adapter.dispatch(_request(
                tmp_path / "ws", bundle_id=manifest.bundle_id, preview_asset_digest=unrelated_asset.asset_digest,
            ))
        assert error.value.code == "DF102"
    finally:
        adapter.close()


def test_studio_service_bundles_get_forwards_preview_and_held_out_options(store, tmp_path, monkeypatch):
    from dataforge_workbench.studio.service import StudioService

    monkeypatch.setenv("DATAFORGE_ALLOW_FILE_VAULT_FALLBACK", "1")
    image = tmp_path / "svc_page.png"
    _png(image, 128)
    asset = store.register_asset(image, media_type="image/png")
    ref = {"asset_digest": asset.asset_digest, "rel_path": "images/svc_page.png"}
    sample = MultimodalSample(
        "svc-row", "test", "doc",
        ({"role": "user", "content": [{"type": "image", **ref}, {"type": "text", "text": "Inspect"}]},
         {"role": "assistant", "content": "Verified"}),
    )
    manifest = store.build_bundle([sample], modality="vlm")
    service = StudioService(tmp_path / "ws")

    plain = service.bundles_get(bundle_id=manifest.bundle_id, verify=False)
    assert "asset_preview" not in plain and "held_out_samples" not in plain

    enriched = service.bundles_get(
        bundle_id=manifest.bundle_id,
        verify=True,
        preview_asset_digest=asset.asset_digest,
        include_held_out_samples=True,
    )
    assert enriched["verification"]["ok"] is True
    assert enriched["asset_preview"]["data_uri"].startswith("data:image/png;base64,")
    assert enriched["held_out_samples"][0]["reference"] == "Verified"
