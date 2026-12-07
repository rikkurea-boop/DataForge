from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol

from dataforge_workbench.pipeline.signatures import compute_stage_signature

from .errors import MediaFailure


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _prefixed(prefix: str, value: object) -> str:
    return f"{prefix}:sha256:{hashlib.sha256(_canonical(value)).hexdigest()}"


@dataclass(frozen=True)
class ASRSegment:
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True)
class ASRResult:
    segments: Iterable[ASRSegment]
    language: str | None
    language_probability: float | None


class ASRBackend(Protocol):
    @property
    def backend_id(self) -> str: ...

    @property
    def runtime_fingerprint(self) -> str: ...

    @property
    def model_fingerprint(self) -> str: ...

    def transcribe(self, audio_path: Path, *, config: ASRDecodingConfig) -> ASRResult: ...


@dataclass(frozen=True)
class ASRDecodingConfig:
    language: str | None = None
    task: Literal["transcribe"] = "transcribe"
    beam_size: int = 5
    temperature: float = 0.0
    condition_on_previous_text: bool = True
    vad_filter: bool = False
    word_timestamps: bool = False

    def __post_init__(self) -> None:
        if self.task != "transcribe":
            raise ValueError("M4 only supports transcribe")
        if self.beam_size < 1 or self.temperature != 0.0 or self.vad_filter or self.word_timestamps:
            raise ValueError("unsupported M4 decoding configuration")
        if self.language is not None and not isinstance(self.language, str):
            raise ValueError("language must be a string or None")

    def identity(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FasterWhisperConfig:
    model_path: Path
    device: Literal["cpu", "cuda"]
    compute_type: str
    cpu_threads: int = 4
    gpu_memory_mb: int | None = None
    memory_mb: int = 4096

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", Path(self.model_path))
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if not self.compute_type or self.cpu_threads < 1 or self.memory_mb < 1:
            raise ValueError("invalid FasterWhisper resource configuration")
        if self.device == "cpu" and self.gpu_memory_mb is not None:
            raise ValueError("cpu mode cannot declare gpu memory")


def model_fingerprint(model_path: Path) -> str:
    root = Path(model_path)
    if not root.is_dir() or root.is_symlink():
        raise MediaFailure("DF211", {})
    entries: list[dict[str, object]] = []
    try:
        for path in sorted(root.rglob("*"), key=lambda item: unicodedata.normalize("NFC", item.relative_to(root).as_posix())):
            if path.is_symlink() or not path.is_file():
                if path.is_symlink():
                    raise MediaFailure("DF211", {})
                continue
            relative = unicodedata.normalize("NFC", path.relative_to(root).as_posix())
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    size += len(chunk)
            entries.append({"relative_path": relative, "size_bytes": size, "sha256": digest.hexdigest()})
    except (OSError, ValueError) as exc:
        raise MediaFailure("DF211", {}) from exc
    if not entries:
        raise MediaFailure("DF211", {})
    return _prefixed("asr-model", entries)


def runtime_fingerprint() -> str:
    try:
        fw = importlib.metadata.version("faster-whisper")
        ct2 = importlib.metadata.version("ctranslate2")
        pyav = importlib.metadata.version("av")
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError) as exc:
        raise MediaFailure("DF210", {}) from exc
    if not all(isinstance(version, str) and version.strip() for version in (fw, ct2, pyav)):
        raise MediaFailure("DF210", {})
    return _prefixed(
        "asr-runtime",
        {
            "backend_id": "faster-whisper",
            "faster_whisper_version": fw,
            "ctranslate2_version": ct2,
            "pyav_version": pyav,
        },
    )


class FasterWhisperBackend:
    backend_id = "faster-whisper"

    def __init__(self, config: FasterWhisperConfig):
        self.config = config
        self._model_fingerprint = model_fingerprint(config.model_path)
        self._runtime_fingerprint = runtime_fingerprint()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise MediaFailure("DF210", {}) from exc
        try:
            self._model = WhisperModel(
                str(config.model_path),
                device=config.device,
                compute_type=config.compute_type,
                cpu_threads=config.cpu_threads,
            )
        except Exception as exc:
            raise MediaFailure("DF212", {}) from exc

    @property
    def runtime_fingerprint(self) -> str:
        return self._runtime_fingerprint

    @property
    def model_fingerprint(self) -> str:
        return self._model_fingerprint

    def transcribe(self, audio_path: Path, *, config: ASRDecodingConfig) -> ASRResult:
        try:
            segments, info = self._model.transcribe(
                str(audio_path),
                language=config.language,
                task=config.task,
                beam_size=config.beam_size,
                temperature=config.temperature,
                condition_on_previous_text=config.condition_on_previous_text,
                vad_filter=config.vad_filter,
                word_timestamps=config.word_timestamps,
            )
        except Exception as exc:
            raise MediaFailure("DF212", {}) from exc

        def adapt() -> Iterator[ASRSegment]:
            try:
                for item in segments:
                    yield ASRSegment(
                        start_seconds=float(item.start),
                        end_seconds=float(item.end),
                        text=str(item.text),
                    )
            except Exception as exc:
                raise MediaFailure("DF212", {}) from exc

        language = getattr(info, "language", None)
        probability = getattr(info, "language_probability", None)
        if not isinstance(language, str) or not language:
            language = None
        if not isinstance(probability, (int, float)) or not math.isfinite(float(probability)):
            probability = None
        return ASRResult(adapt(), language, float(probability) if probability is not None else None)


def asr_identity(backend: ASRBackend, config: FasterWhisperConfig, decoding: ASRDecodingConfig) -> str:
    return _prefixed(
        "asr-config",
        {
            "backend_id": backend.backend_id,
            "runtime_fingerprint": backend.runtime_fingerprint,
            "model_fingerprint": backend.model_fingerprint,
            "device": config.device,
            "compute_type": config.compute_type,
            "decoding": decoding.identity(),
            "record_schema_version": "1",
        },
    )


def stage_signature(stage_class: str, stage_version: str, config: dict[str, object], input_hashes: list[str]) -> str:
    return compute_stage_signature(
        stage_class=stage_class,
        stage_version=stage_version,
        non_secret_config=config,
        schema_version="1",
        input_dependency_hashes=input_hashes,
    )
