from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef

from .errors import MediaFailure

_COPY_CHUNK = 1024 * 1024
_MAX_STDOUT = 1024 * 1024
_MAX_STDERR = 64 * 1024
_HOMEBREW_BIN_DIRS = (Path("/opt/homebrew/bin"), Path("/usr/local/bin"))
# Exclude playlists and reference demuxers that can open attacker-chosen URLs/files.
_INPUT_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,wav,mp3,flac,ogg,aac,asf,avi,mpeg,mpegts,aiff,ape,amr,au,ac3,eac3,dsf"


def _resolve_executable(value: str) -> str:
    if "/" in value or "\\" in value:
        return value
    resolved = shutil.which(value)
    if resolved is not None or value not in {"ffmpeg", "ffprobe"}:
        return resolved or value
    directories = _HOMEBREW_BIN_DIRS
    if platform.machine().lower() not in {"arm64", "aarch64"}:
        directories = tuple(reversed(directories))
    for directory in directories:
        candidate = directory / value
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return value


def _safe_hash(value: object) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _run(argv: list[str], *, stdout_limit: int = _MAX_STDOUT, stderr_limit: int = _MAX_STDERR) -> tuple[int, bytes, bytes]:
    try:
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            completed = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                shell=False,
                check=False,
            )
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read(stdout_limit + 1)
            stderr = stderr_file.read(stderr_limit + 1)
    except (OSError, ValueError) as exc:
        raise MediaFailure("DF201", {}) from exc
    return completed.returncode, stdout, stderr


def _version_label(output: bytes) -> str:
    text = output.decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip()
    match = re.search(r"\b(?:ffmpeg|ffprobe) version ([^\s]+)", text)
    return match.group(1) if match else "unknown"


@dataclass(frozen=True)
class FFmpegConfig:
    ffmpeg_executable: str = "ffmpeg"
    ffprobe_executable: str = "ffprobe"
    audio_stream_index: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ffmpeg_executable", _resolve_executable(self.ffmpeg_executable))
        object.__setattr__(self, "ffprobe_executable", _resolve_executable(self.ffprobe_executable))


@dataclass(frozen=True)
class FFmpegRuntime:
    fingerprint: str
    ffmpeg_version_label: str
    ffprobe_version_label: str

    @classmethod
    def discover(cls, config: FFmpegConfig) -> FFmpegRuntime:
        ffmpeg_code, ffmpeg_out, _ = _run([config.ffmpeg_executable, "-version"])
        ffprobe_code, ffprobe_out, _ = _run([config.ffprobe_executable, "-version"])
        if ffmpeg_code != 0 or ffprobe_code != 0:
            raise MediaFailure("DF201", {})
        if len(ffmpeg_out) > _MAX_STDOUT or len(ffprobe_out) > _MAX_STDOUT:
            raise MediaFailure("DF201", {})
        normalize = lambda value: value.decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip()
        return cls(
            fingerprint=_safe_hash(
                {"ffmpeg_version_output": normalize(ffmpeg_out), "ffprobe_version_output": normalize(ffprobe_out)}
            ).replace("sha256:", "ffmpeg-runtime:sha256:", 1),
            ffmpeg_version_label=_version_label(ffmpeg_out),
            ffprobe_version_label=_version_label(ffprobe_out),
        )


def copy_artifact_to_path(store: ArtifactStore, ref: ArtifactRef, destination: Path) -> None:
    try:
        with store.open(ref) as source, destination.open("wb") as target:
            while True:
                chunk = source.read(_COPY_CHUNK)
                if not chunk:
                    return
                target.write(chunk)
    except (OSError, ValueError) as exc:
        raise MediaFailure("DF200", {}) from exc


def validate_artifact(store: ArtifactStore, artifact: Artifact, ref: ArtifactRef) -> None:
    if not artifact.artifact_id or artifact.artifact_id != ref.artifact_id:
        raise MediaFailure("DF200", {"artifact_id": artifact.artifact_id})
    try:
        if not store.exists(ref) or store.hash(ref) != ref.content_hash or store.stat(ref).size_bytes != artifact.size_bytes:
            raise MediaFailure("DF200", {"artifact_id": artifact.artifact_id})
    except (OSError, ValueError) as exc:
        raise MediaFailure("DF200", {"artifact_id": artifact.artifact_id}) from exc
    if artifact.content_hash != ref.content_hash:
        raise MediaFailure("DF200", {"artifact_id": artifact.artifact_id})


def _valid_stream_index(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def probe_audio(path: Path, config: FFmpegConfig) -> tuple[dict[str, Any], int]:
    argv = [
        config.ffprobe_executable,
        "-v",
        "error",
        "-show_entries",
        "stream=index,codec_type,codec_name,sample_rate,channels:format=duration",
        "-of",
        "json",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        _INPUT_FORMATS,
        "-i",
        str(path.resolve()),
    ]
    code, stdout, _stderr = _run(argv)
    if code != 0:
        raise MediaFailure("DF200", {})
    if len(stdout) > _MAX_STDOUT:
        raise MediaFailure("DF202", {})
    try:
        result = json.loads(stdout.decode("utf-8", errors="strict"))
        streams = result.get("streams") if isinstance(result, dict) else None
        if not isinstance(streams, list) or any(
            not isinstance(item, dict)
            or not isinstance(item.get("codec_type"), str)
            or not _valid_stream_index(item.get("index"))
            for item in streams
        ):
            raise TypeError
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise MediaFailure("DF202", {}) from exc
    audio = [item for item in streams if isinstance(item, dict) and item.get("codec_type") == "audio"]
    if not audio:
        raise MediaFailure("DF203", {"audio_stream_count": 0})
    if config.audio_stream_index is None:
        selected = min(audio, key=lambda item: int(item.get("index", 2**31 - 1)))
    else:
        selected = next((item for item in streams if item.get("index") == config.audio_stream_index), None)
        if not isinstance(selected, dict) or selected.get("codec_type") != "audio":
            raise MediaFailure("DF204", {"selected_audio_stream_index": config.audio_stream_index})
    try:
        return result, int(selected["index"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MediaFailure("DF202", {}) from exc


def normalize_audio(source: Path, target: Path, stream_index: int, config: FFmpegConfig) -> None:
    argv = [
        config.ffmpeg_executable,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        _INPUT_FORMATS,
        "-i",
        str(source.resolve()),
        "-map",
        f"0:{stream_index}",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-c:a",
        "pcm_s16le",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-f",
        "wav",
        str(target),
    ]
    code, _stdout, _stderr = _run(argv, stdout_limit=1024, stderr_limit=_MAX_STDERR)
    if code != 0:
        raise MediaFailure("DF205", {})


def validate_wav(path: Path) -> int:
    try:
        with wave.open(str(path), "rb") as stream:
            framerate = stream.getframerate()
            nframes = stream.getnframes()
            valid = (
                stream.getnchannels() == 1
                and stream.getsampwidth() == 2
                and framerate == 16000
                and stream.getcomptype() == "NONE"
                and nframes >= 0
            )
    except (OSError, wave.Error) as exc:
        raise MediaFailure("DF206", {}) from exc
    if not valid:
        raise MediaFailure("DF206", {})
    return int(round((nframes * 1000) / framerate))


def publish_file(store: ArtifactStore, path: Path, *, artifact_id: str) -> ArtifactRef:
    temp = store.put_temp()
    try:
        with path.open("rb") as source:
            while True:
                chunk = source.read(_COPY_CHUNK)
                if not chunk:
                    break
                temp.write(chunk)
        temp.close()
        return store.publish_atomic(temp, artifact_id=artifact_id)
    except Exception:
        close_quietly(temp)
        raise


def temp_directory() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="dataforge-m4-")


def close_quietly(writer: object) -> None:
    try:
        writer.discard()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return
