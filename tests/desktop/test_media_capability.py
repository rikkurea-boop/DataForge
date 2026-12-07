from __future__ import annotations

import hashlib
import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.domain.asset import SourceAsset
from dataforge_workbench.media import AudioExtractStage, FFmpegConfig, MediaSourceInput

_FORMATS = {
    ".wav": ("-c:a", "pcm_s16le"),
    ".mp3": ("-c:a", "libmp3lame"),
    ".m4a": ("-c:a", "aac"),
    ".flac": ("-c:a", "flac"),
    ".mp4": ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"),
    ".mov": ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"),
    ".mkv": ("-c:v", "ffv1", "-c:a", "pcm_s16le"),
    ".webm": (
        "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8",
        "-c:a", "libopus",
    ),
}


@pytest.mark.integration
@pytest.mark.parametrize("suffix,encoding", _FORMATS.items())
def test_advertised_media_format_reaches_canonical_audio_extract(
    tmp_path: Path, suffix: str, encoding: tuple[str, ...]
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.fail("media capability integration requires local ffmpeg and ffprobe")

    source_path = tmp_path / f"fixture{suffix}"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if suffix in {".mp4", ".mov", ".mkv", ".webm"}:
        command.extend((
            "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5:duration=0.4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4", "-shortest",
        ))
    else:
        command.extend(("-f", "lavfi", "-i", "sine=frequency=440:duration=0.2"))
    command.extend((*encoding, str(source_path)))
    completed = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")

    store = LocalArtifactStore(tmp_path / "artifacts")
    payload = source_path.read_bytes()
    assert len(payload) <= 1024 * 1024
    payload_hash = hashlib.sha256(payload).hexdigest()
    temp = store.put_temp()
    temp.write(payload)
    temp.close()
    ref = store.publish_atomic(temp, artifact_id=f"media-source:{suffix}:{payload_hash}")
    asset = SourceAsset(
        f"media-asset:{suffix}", "local", f"local://fixture{suffix}",
        "v1", ref.content_hash,
    )
    artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=len(payload),
        media_type="video/mp4" if suffix in {".mp4", ".mov"} else "application/octet-stream",
        source_asset_id=asset.id,
    )

    normalized = next(
        AudioExtractStage(store, FFmpegConfig(ffmpeg, ffprobe)).process(
            [MediaSourceInput(asset, artifact, ref)], None
        )
    )
    assert normalized.artifact.schema_id == "dataforge.media.audio.wav"
    with store.open(normalized.ref) as stream, wave.open(stream, "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
        assert audio.getnframes() > 0
