"""Offline Workbench demo. Synthetic PNG/WAV fixtures and labels, Apache-2.0."""

from __future__ import annotations

import argparse
import base64
import io
import json
import struct
import tempfile
import wave
import zlib
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.__main__ import _write_message
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.protocol import MAX_PAYLOAD_BYTES, PROTOCOL_VERSION, parse_request, read_frame
from dataforge_workbench.studio.bundles import MultimodalBundleStore, MultimodalSample
from dataforge_workbench.studio.models import has_parent_traversal
from dataforge_workbench.studio.speech_metrics import compute_sample_cer, compute_sample_wer

RIGHTS = {"license": "Apache-2.0", "source": "examples/vqa_audio/run_demo.py", "synthetic": True}
SPLITS = ("train", "val", "test")
# Saved answers, deliberately not in shard order. No model or speech recognition is involved.
ANSWERS = {"tones-test": "ba nhịp", "dots-test": "ba", "tones-val": "hai nhip", "dots-val": "hai"}


def dots(count: int) -> bytes:
    """Draw one, two or three colored disks on a dark 160 × 96 RGB canvas."""
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    color = (b"\xff\xbb\x42", b"\x36\xe2\xc2", b"\xff\x73\x87")[count - 1]
    # Keep the three compositions visually distinct for the cross-split image audit.
    centers, radius = (
        ([(80, 48)], 34), ([(46, 34), (114, 62)], 27), ([(31, 67), (80, 28), (129, 67)], 21),
    )[count - 1]
    pixels = bytearray()
    for y in range(96):
        pixels.append(0)  # unfiltered scanline
        for x in range(160):
            inside = any((x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2 for cx, cy in centers)
            pixels.extend(color if inside else b"\x12\x20\x38")
    header = struct.pack(">IIBBBBB", 160, 96, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


def tones(count: int) -> bytes:
    """One second of quiet, evenly spaced triangle-wave pulses. No recorded voice."""
    pcm = bytearray(32_000)
    for i in range(count):
        center = (i + 1) * 16_000 // (count + 1)
        for t in range(-1500, 1500):
            signal = (abs(t % 32 - 16) - 8) * (1500 - abs(t)) // 2
            struct.pack_into("<h", pcm, (center + t) * 2, signal)
    stream = io.BytesIO()
    with wave.open(stream, "wb") as out:
        out.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        out.writeframes(pcm)
    return stream.getvalue()


def build(store, media, audio):
    prefix, kind, suffix = ("tones", "audio", "wav") if audio else ("dots", "image", "png")
    samples = []
    for count, split in enumerate(SPLITS, 1):
        sample_id = f"{prefix}-{split}"
        path = media / f"{sample_id}.{suffix}"
        path.write_bytes(tones(count) if audio else dots(count))
        asset = store.register_asset(
            path, media_type=f"{kind}/{suffix}", rights=RIGHTS,
            metadata={"duration_ms": 1000} if audio else {"width": 160, "height": 96},
        )
        prompt = "Có bao nhiêu nhịp âm?" if audio else "Có bao nhiêu hình tròn?"
        label = ("một", "hai", "ba")[count - 1] + (" nhịp" if audio else "")
        parts = [
            {"type": kind, "rel_path": f"media/{path.name}", "asset_digest": asset.asset_digest},
            {"type": "text", "text": prompt},
        ]
        samples.append(MultimodalSample(
            sample_id=sample_id, split=split, split_group=sample_id, target=label,
            messages=({"role": "user", "content": parts}, {"role": "assistant", "content": label}),
        ))
    manifest = store.build_bundle(samples, modality="audio_stt" if audio else "vlm", max_samples_per_shard=1)
    store.audit_split_leakage(manifest.bundle_id, fail_on_leakage=True)
    return manifest.bundle_id


def get(adapter, workspace, bundle_id, sizes, **options):
    """Exercise the real desktop request parser and response framing, in process."""
    def frame(message):
        stream = io.BytesIO()
        _write_message(stream, message)
        sizes.append(stream.tell())  # include the 4-byte prefix in the demo budget
        if sizes[-1] > MAX_PAYLOAD_BYTES:
            raise ValueError("Demo frame exceeds 1 MiB")
        stream.seek(0)
        return read_frame(stream)

    request = parse_request(frame({
        "protocol": PROTOCOL_VERSION, "type": "request", "id": str(uuid4()),
        "method": "studio.bundles.get",
        "payload": {"workspace": str(workspace), "bundle_id": bundle_id, **options},
    }))
    response = frame({
        "protocol": PROTOCOL_VERSION, "type": "response", "id": request.request_id, "ok": True,
        "result": adapter.dispatch(request), "diagnostics": [],
    })
    return json.loads(response)["result"]


def inspect_bundle(adapter, workspace, bundle_id, audio, sizes):
    prefix = "tones" if audio else "dots"
    index = get(adapter, workspace, bundle_id, sizes, verify=True, include_held_out_samples=True)
    rows = index["held_out_samples"]
    expected = {f"{prefix}-val": "val", f"{prefix}-test": "test"}
    if len(rows) != len(expected) or {r["sample_id"]: r["split"] for r in rows} != expected:
        raise ValueError("Incorrect, duplicate or missing held-out sample IDs")
    if not index["verification"]["ok"] or "asset_preview" in index:
        raise ValueError("Expected a verified, reference-only index")

    assets = {asset["asset_digest"]: asset for asset in index["bundle"]["assets"]}
    report = {}
    for row in rows:
        key = row["sample_id"]
        [ref] = row["asset_refs"]
        asset = assets[ref["asset_digest"]]
        if asset["split"] != row["split"] or asset["split_group"] != key or asset["rel_path"] != ref["rel_path"]:
            raise ValueError("Held-out reference does not match its asset")
        result = get(adapter, workspace, bundle_id, sizes, preview_asset_digest=ref["asset_digest"],
                     preview_max_bytes=1 if audio else 262_144, include_waveform=audio, waveform_bins=128)
        preview = result["asset_preview"]
        if preview["asset_digest"] != ref["asset_digest"]:
            raise ValueError("Unexpected preview asset")
        reference, answer = row["reference"], ANSWERS[key]
        item = {"split": row["split"], "reference": reference, "saved_answer": answer}
        if audio:
            waveform = result["waveform_preview"]
            if not waveform["available"] or "data_base64" in preview or "data_uri" in preview:
                raise ValueError("Expected peaks, not the WAV payload")
            peaks = waveform["peaks"]
            item["waveform_bins"] = len(peaks)
            item["pulses"] = sum(a == 0 and b > 0 for a, b in zip([0] + peaks, peaks))
            if (waveform["asset_digest"] != ref["asset_digest"] or len(peaks) != 128
                    or waveform["sample_rate"] != 16_000 or waveform["duration_ms"] != 1000
                    or waveform["channels"] != 1 or item["pulses"] != (2 if row["split"] == "val" else 3)):
                raise ValueError("Unexpected audio preview")
            item["wer"] = compute_sample_wer(reference, answer, profile="vi_asr_v1")["wer"]
            item["cer"] = compute_sample_cer(reference, answer, profile="vi_asr_v1")["cer"]
        else:
            image = base64.b64decode(preview["data_uri"].removeprefix("data:image/png;base64,"), validate=True)
            if image != (workspace.parent / "media" / f"{key}.png").read_bytes():
                raise ValueError("Thumbnail bytes differ from the selected PNG")
            item["thumbnail_bytes"] = len(image)
            item["exact_match"] = reference == answer
        report[key] = item
    return {"bundle_id": bundle_id, "held_out": report}


def run(directory: Path) -> dict:
    if has_parent_traversal(str(directory)):
        raise ValueError("Choose a new directory without parent traversal")
    directory.mkdir(parents=True, exist_ok=False)
    workspace, media = directory / "workspace", directory / "media"
    media.mkdir()
    init_workspace(workspace)
    with MultimodalBundleStore.for_workspace(workspace) as store:
        vision, audio = build(store, media, False), build(store, media, True)
    sizes = []
    with closing(DesktopAdapter(start_workers=False)) as adapter:
        return {
            "vlm": inspect_bundle(adapter, workspace, vision, False, sizes),
            "audio_stt": inspect_bundle(adapter, workspace, audio, True, sizes),
            "largest_frame_bytes": max(sizes), "synthetic": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New directory for media and the desktop workspace")
    args = parser.parse_args()
    if args.output_dir is None:
        with tempfile.TemporaryDirectory() as root:
            result = run(Path(root) / "demo")
    else:
        try:
            result = run(args.output_dir.absolute())
        except FileExistsError:
            parser.error("Choose a new --output-dir; existing paths are never reused")
    print(json.dumps(result, indent=2, ensure_ascii=True))
