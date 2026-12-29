"""Offline end-to-end check for the generated VQA and audio example."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dataforge_workbench.desktop.protocol import MAX_PAYLOAD_BYTES
from dataforge_workbench.studio.bundles import MultimodalBundleStore
from examples.vqa_audio import run_demo


def test_workbench_example(tmp_path):
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "Thử dữ liệu"
    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(root / "examples/vqa_audio/run_demo.py"), "--output-dir", str(output)],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True, encoding="utf-8", timeout=60,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert 0 < report["largest_frame_bytes"] <= MAX_PAYLOAD_BYTES == 1_048_576
    assert "base64" not in result.stdout and str(output) not in result.stdout
    assert report["synthetic"] is True
    with MultimodalBundleStore.for_workspace(output / "workspace") as store:
        for modality, prefix in (("vlm", "dots"), ("audio_stt", "tones")):
            summary = report[modality]
            manifest = store.load_bundle(summary["bundle_id"])
            assert manifest.modality == modality
            assert manifest.split_counts == {"train": 1, "val": 1, "test": 1}
            assert len({a.asset_digest for a in manifest.assets}) == 3
            assert len({a.split_group for a in manifest.assets}) == 3
            for asset in manifest.assets:
                assert store.get_asset(asset.asset_digest).rights == run_demo.RIGHTS
            assert set(summary["held_out"]) == {f"{prefix}-val", f"{prefix}-test"}
    for sample in report["vlm"]["held_out"].values():
        assert sample["exact_match"] and 0 < sample["thumbnail_bytes"] < 262_144
    pair = report["audio_stt"]["held_out"]
    assert pair["tones-val"]["waveform_bins"] == pair["tones-test"]["waveform_bins"] == 128
    assert [pair[k]["pulses"] for k in ("tones-val", "tones-test")] == [2, 3]
    assert pair["tones-val"]["wer"] == 1 / 2
    assert pair["tones-val"]["cer"] == 1 / 8
    assert pair["tones-test"]["wer"] == pair["tones-test"]["cer"] == 0
    with pytest.raises(FileExistsError):
        run_demo.run(output)


def test_workbench_example_emits_ascii_json_under_cp1252(tmp_path):
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "demo-cp1252"
    env = {
        **os.environ,
        "PYTHONPATH": str(root / "src"),
        "PYTHONIOENCODING": "cp1252",
    }
    env.pop("PYTHONUTF8", None)
    result = subprocess.run(
        [sys.executable, str(root / "examples/vqa_audio/run_demo.py"), "--output-dir", str(output)],
        cwd=root, env=env,
        capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr.decode("cp1252", errors="replace")
    stdout_text = result.stdout.decode("ascii")
    report = json.loads(stdout_text)
    assert report["audio_stt"]["held_out"]["tones-test"]["reference"] == "ba nhịp"
    assert report["audio_stt"]["held_out"]["tones-val"]["saved_answer"] == "hai nhip"


@pytest.mark.parametrize("other", ["dots-train", "dots-val", "unknown"])
def test_held_out_rejects_wrong_ids_before_loading_media(monkeypatch, tmp_path, other):
    def wrong_ids(*args, **kwargs):
        return {"held_out_samples": [
            {"sample_id": "dots-val", "split": "val"}, {"sample_id": other, "split": "test"},
        ]}

    monkeypatch.setattr(run_demo, "get", wrong_ids)
    with pytest.raises(ValueError, match="held-out sample IDs"):
        run_demo.inspect_bundle(None, tmp_path, "mmb-example", False, [])

def test_mismatched_asset_is_rejected_before_preview(monkeypatch, tmp_path):
    def swapped_asset(*args, **kwargs):
        if "preview_asset_digest" in kwargs:
            pytest.fail("The preview must not be requested")
        ref = {"asset_digest": "other", "rel_path": "media/dots-train.png"}
        return {
            "verification": {"ok": True},
            "bundle": {"assets": [{**ref, "split": "train", "split_group": "dots-train"}]},
            "held_out_samples": [
                {"sample_id": "dots-val", "split": "val", "asset_refs": [ref]},
                {"sample_id": "dots-test", "split": "test"},
            ],
        }

    monkeypatch.setattr(run_demo, "get", swapped_asset)
    with pytest.raises(ValueError, match="reference does not match"):
        run_demo.inspect_bundle(None, tmp_path, "mmb-example", False, [])
