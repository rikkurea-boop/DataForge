"""Optional, local-only NLLB teacher profile.

The module deliberately imports no ML runtime at import time. Model assets are
read from an explicit local root and all NLLB output semantics are included in
the existing M6 request configuration.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import platform
import re
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dataforge_workbench.domain.external_job import ExternalJob
from dataforge_workbench.teachers.models import (
    AdapterAvailability,
    AdapterFailure,
    AdapterReady,
    TeacherRequestArtifact,
    TeacherRequestConfig,
)
from dataforge_workbench.teachers.wire import canonical_json, iter_request_sections

_PACKAGES = ("torch", "transformers", "sentencepiece", "safetensors")
_CHUNK_SIZE = 1024 * 1024
_SPOOL_MEMORY_LIMIT = 1024 * 1024
_MODEL_WEIGHT = re.compile(
    r"(?:pytorch_model(?:-\d+-of-\d+)?\.bin|model(?:-\d+-of-\d+)?\.safetensors)\Z"
)
_MODEL_INDEX = {"pytorch_model.bin.index.json", "model.safetensors.index.json"}
_TOKENIZER_FILES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "sentencepiece.bpe.model",
    "sentencepiece.model",
    "spiece.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
}
_TOKENIZER_MODEL_FILES = {
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "sentencepiece.model",
    "spiece.model",
}


class _ProfileUnavailable(Exception):
    pass


class _InvalidRequest(Exception):
    pass


class _InvalidResponse(Exception):
    pass


@dataclass(frozen=True)
class NLLBSemanticConfig:
    model_id: str
    source_language: str
    target_language: str
    max_new_tokens: int = 512
    max_batch_size: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty logical identity")
        if self.model_id.startswith(("/", "\\")) or re.match(
            r"^[A-Za-z]:[\\/]", self.model_id
        ):
            raise ValueError("model_id must not be a filesystem path")
        for name in ("source_language", "target_language"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty language code")
        for name in ("max_new_tokens", "max_batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class NLLBRuntimeConfig:
    model_root: Path
    stage_memory_mb: int
    device_class: Literal["cpu"] = "cpu"

    def __post_init__(self) -> None:
        root = Path(self.model_root)
        if not root.is_absolute():
            raise ValueError("model_root must be an absolute local path")
        object.__setattr__(self, "model_root", root)
        if type(self.stage_memory_mb) is not int or self.stage_memory_mb < 1:
            raise ValueError("stage_memory_mb must be a positive integer")
        if self.device_class != "cpu":
            raise ValueError("Revision 2 supports CPU only")


def _package_versions() -> dict[str, str]:
    try:
        return {name: importlib.metadata.version(name) for name in _PACKAGES}
    except importlib.metadata.PackageNotFoundError as exc:
        raise _ProfileUnavailable from exc


def _sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    try:
        before = path.stat()
        with path.open("rb") as stream:
            while chunk := stream.read(_CHUNK_SIZE):
                digest.update(chunk)
        after = path.stat()
    except OSError as exc:
        raise _ProfileUnavailable from exc
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise _ProfileUnavailable
    return after.st_size, "sha256:" + digest.hexdigest()


def _asset_fingerprint(root: Path, *, tokenizer: bool) -> str:
    try:
        if not root.is_dir():
            raise _ProfileUnavailable
        files = sorted(
            (path for path in root.rglob("*") if path.is_file()),
            key=lambda path: path.relative_to(root).as_posix(),
        )
    except (OSError, ValueError) as exc:
        raise _ProfileUnavailable from exc

    selected: list[Path] = []
    for path in files:
        name = path.name
        if tokenizer:
            if name == "config.json" or name in _TOKENIZER_FILES:
                selected.append(path)
        elif (
            name in {"config.json", "generation_config.json"}
            or name in _MODEL_INDEX
            or _MODEL_WEIGHT.fullmatch(name)
        ):
            selected.append(path)

    names = {path.name for path in selected}
    if tokenizer:
        if not names.intersection(_TOKENIZER_MODEL_FILES):
            raise _ProfileUnavailable
    elif "config.json" not in names or not any(
        _MODEL_WEIGHT.fullmatch(name) for name in names
    ):
        raise _ProfileUnavailable

    assets = []
    for path in selected:
        size, digest = _sha256_file(path)
        assets.append(
            {
                "logical_name": path.relative_to(root).as_posix(),
                "size_bytes": size,
                "sha256": digest,
            }
        )
    manifest = {
        "schema": "dataforge.nllb-local-assets.v1",
        "kind": "tokenizer" if tokenizer else "model",
        "assets": assets,
    }
    return "sha256:" + hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()


def _architecture_class() -> str:
    machine = platform.machine().lower()
    return {"aarch64": "arm64", "amd64": "x86_64"}.get(machine, machine)


def _runtime_fingerprint(
    versions: Mapping[str, str], *, device_class: str, compute_dtype: str
) -> str:
    manifest = {
        "schema": "dataforge.nllb-runtime.v1",
        "backend": "transformers-pytorch",
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "packages": dict(sorted(versions.items())),
        "architecture": _architecture_class(),
        "device_class": device_class,
        "compute_dtype": compute_dtype,
    }
    return "sha256:" + hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()


class _TransformersRuntime:
    def __init__(self, torch: Any, tokenizer: Any, model: Any):
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = model

    def translate_batch(
        self,
        texts: Sequence[str],
        *,
        source_language: str,
        target_language: str,
        max_generated_units: int,
        omit_special_symbols: bool,
        cleanup_spaces: bool,
    ) -> Sequence[str]:
        self.tokenizer.src_lang = source_language
        encoded = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        attention_mask = encoded.get("attention_mask")
        if attention_mask is None:
            lengths = [int(encoded["input_ids"].shape[1])] * len(texts)
        else:
            lengths = [int(value) for value in attention_mask.sum(dim=1).tolist()]
        limits = [
            value
            for value in (
                getattr(self.model.config, "max_position_embeddings", None),
                getattr(self.tokenizer, "model_max_length", None),
            )
            if isinstance(value, int) and 0 < value < 10_000_000
        ]
        if limits and any(length > min(limits) for length in lengths):
            raise _InvalidRequest
        try:
            forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(target_language)
        except Exception as exc:
            raise _InvalidRequest from exc
        if (
            type(forced_bos_token_id) is not int
            or forced_bos_token_id < 0
            or forced_bos_token_id == getattr(self.tokenizer, "unk_token_id", None)
        ):
            raise _InvalidRequest
        with self.torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                forced_bos_token_id=forced_bos_token_id,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                max_new_tokens=max_generated_units,
            )
        return self.tokenizer.batch_decode(
            generated,
            skip_special_tokens=omit_special_symbols,
            clean_up_tokenization_spaces=cleanup_spaces,
        )


def _load_runtime(config: NLLBRuntimeConfig) -> _TransformersRuntime:
    try:
        torch = importlib.import_module("torch")
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(config.model_root), local_files_only=True
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(config.model_root),
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        model.to("cpu")
        model.eval()
        return _TransformersRuntime(torch, tokenizer, model)
    except Exception as exc:
        raise _ProfileUnavailable from exc


def _spooled_rows(spool: Any) -> Iterator[Mapping[str, Any]]:
    try:
        spool.seek(0)
        for raw in spool:
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise _InvalidResponse
            yield value
    finally:
        spool.close()


class NLLBLocalTeacherAdapter:
    adapter_id = "nllb-local-v1"
    provider_id = "local"
    network_required = False
    synchronous = True
    idempotency_mode = "guaranteed"
    prompt_id = "translation"
    prompt_version = "1"

    def __init__(
        self,
        semantic: NLLBSemanticConfig,
        runtime: NLLBRuntimeConfig,
    ):
        self.semantic = semantic
        self.runtime_config = runtime
        self.model_id = semantic.model_id
        self.stage_memory_mb = runtime.stage_memory_mb
        self.store = None
        self._runtime: _TransformersRuntime | None = None

    @property
    def request_config(self) -> dict[str, Any]:
        versions = _package_versions()
        return {
            "profile_id": "nllb-local-translation-v1",
            "adapter_version": "1",
            "source_language": self.semantic.source_language,
            "target_language": self.semantic.target_language,
            "model_fingerprint": _asset_fingerprint(
                self.runtime_config.model_root, tokenizer=False
            ),
            "text_processor_fingerprint": _asset_fingerprint(
                self.runtime_config.model_root, tokenizer=True
            ),
            "runtime_fingerprint": _runtime_fingerprint(
                versions,
                device_class=self.runtime_config.device_class,
                compute_dtype="float32",
            ),
            "backend": "transformers-pytorch",
            "device_class": self.runtime_config.device_class,
            "compute_dtype": "float32",
            "quantization": "none",
            "generation": {
                "do_sample": False,
                "num_beams": 1,
                "num_return_sequences": 1,
                "max_generated_units": self.semantic.max_new_tokens,
            },
            "decode": {
                "omit_special_symbols": True,
                "cleanup_spaces": False,
            },
            "input_policy": "fail-over-model-limit-v1",
            "normalization": "identity-v1",
            "batching": {
                "policy": "bounded-request-order-v1",
                "max_batch_size": self.semantic.max_batch_size,
            },
        }

    def teacher_request_config(self) -> TeacherRequestConfig:
        return TeacherRequestConfig(
            provider_id=self.provider_id,
            model_id=self.model_id,
            prompt_id=self.prompt_id,
            prompt_version=self.prompt_version,
            request_config=self.request_config,
        )

    def availability(self) -> AdapterAvailability:
        try:
            _ = self.request_config
        except Exception:  # noqa: BLE001 - expose only the existing unavailable path
            return AdapterAvailability(False, "local NLLB runtime unavailable")
        return AdapterAvailability(True)

    def _loaded_runtime(self) -> _TransformersRuntime:
        if self._runtime is None:
            self._runtime = _load_runtime(self.runtime_config)
        return self._runtime

    def submit(
        self,
        request: TeacherRequestArtifact,
        *,
        batch_identity: str,
        attempt: int,
        idempotency_key: str,
    ):
        del idempotency_key
        if (
            self.store is None
            or batch_identity != request.batch_identity
            or type(attempt) is not int
            or attempt < 1
        ):
            return AdapterFailure("DF351")

        spool = tempfile.SpooledTemporaryFile(  # noqa: SIM115 - response iterator owns its lifetime
            max_size=_SPOOL_MEMORY_LIMIT, mode="w+b"
        )
        try:
            expected_config = self.request_config
            batch: list[tuple[str, str]] = []
            request_count = 0
            saw_manifest = False

            def flush_batch() -> None:
                if not batch:
                    return
                outputs = iter(
                    self._loaded_runtime().translate_batch(
                        [text for _request_id, text in batch],
                        source_language=self.semantic.source_language,
                        target_language=self.semantic.target_language,
                        max_generated_units=expected_config["generation"][
                            "max_generated_units"
                        ],
                        omit_special_symbols=expected_config["decode"][
                            "omit_special_symbols"
                        ],
                        cleanup_spaces=expected_config["decode"]["cleanup_spaces"],
                    )
                )
                for request_id, _text in batch:
                    try:
                        output = next(outputs)
                    except StopIteration as exc:
                        raise _InvalidResponse from exc
                    if not isinstance(output, str):
                        raise _InvalidResponse
                    line = canonical_json(
                        {"request_id": request_id, "output": output, "metadata": {}}
                    )
                    spool.write((line + "\n").encode("utf-8"))
                try:
                    next(outputs)
                except StopIteration:
                    pass
                else:
                    raise _InvalidResponse
                batch.clear()

            for section, line in iter_request_sections(self.store, request.ref):
                if section == "manifest":
                    manifest = line
                    if (
                        manifest.get("batch_identity") != request.batch_identity
                        or manifest.get("expected_count") != request.expected_count
                        or manifest.get("provider_id") != self.provider_id
                        or manifest.get("model_id") != self.model_id
                        or manifest.get("prompt_id") != self.prompt_id
                        or manifest.get("prompt_version") != self.prompt_version
                        or manifest.get("request_config") != expected_config
                    ):
                        raise _InvalidRequest
                    saw_manifest = True
                    continue
                if section != "request":
                    continue
                wrapped = line.get("request")
                if not isinstance(wrapped, Mapping):
                    raise _InvalidRequest
                payload = wrapped.get("payload")
                request_id = wrapped.get("request_id")
                if (
                    not isinstance(payload, Mapping)
                    or not isinstance(payload.get("content"), str)
                    or not isinstance(request_id, str)
                    or wrapped.get("request_config") != expected_config
                    or wrapped.get("provider_id") != self.provider_id
                    or wrapped.get("model_id") != self.model_id
                    or wrapped.get("prompt_id") != self.prompt_id
                    or wrapped.get("prompt_version") != self.prompt_version
                ):
                    raise _InvalidRequest
                batch.append((request_id, payload["content"]))
                request_count += 1
                if len(batch) == self.semantic.max_batch_size:
                    flush_batch()
            if not saw_manifest or request_count != request.expected_count:
                raise _InvalidRequest
            flush_batch()
            return AdapterReady(rows=_spooled_rows(spool))
        except _InvalidResponse:
            spool.close()
            return AdapterFailure("DF353")
        except Exception:  # noqa: BLE001 - backend errors are safe only as DF351
            spool.close()
            return AdapterFailure("DF351")

    def resume_submission(
        self, job: ExternalJob, *, idempotency_key: str
    ):
        del job, idempotency_key
        return AdapterFailure("DF352")

    def poll(self, job: ExternalJob):
        del job
        return AdapterFailure("DF352")
