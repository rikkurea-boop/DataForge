"""Read-only, stdlib inspection and comparison of safetensors checkpoints.

Tensor payload memory is bounded by the chunk size. Headers, tensor catalogs
and metadata are kept separately from payloads.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import posixpath
import re
import stat
import struct
import sys
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any, BinaryIO, Self

from dataforge_workbench.security.paths import (
    external_relative_path,
    is_link_metadata,
    open_artifact,
    open_artifact_file,
    pin_artifact_directory,
)
from dataforge_workbench.security.supply_chain import safe_zip_members
from dataforge_workbench.studio.weights_codec import parse_tensor_location

_SCHEMA_VERSION = "dataforge.impact.xray.v1"
_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_HEADER_BYTES = 100 * 1024 * 1024
_MAX_TENSOR_ROWS = 100
_DTYPES = {name: struct.Struct("<" + code) for name, code in {
    "F32": "f", "F16": "e", "BF16": "H", "I8": "b", "U8": "B",
    "I16": "h", "I32": "i", "I64": "q",
}.items()}
_INDEX_NAME = "model.safetensors.index.json"
_METADATA_NAMES = (
    "adapter_config.json", "config.json", "tokenizer_config.json",
    "tokenizer.json", "special_tokens_map.json",
)
_LORA_NAME = re.compile(r"(.+)\.lora_([AB])(?:\.(?!weight$)([^.]+))?(?:\.weight)?")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def _json_object(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object,
            parse_constant=_finite_float, parse_float=_finite_float,
        )
        if b"\\u" in raw:
            _validate_unicode(value)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")  # noqa: TRY004
    return value


def _validate_unicode(value: Any) -> None:
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, list):
        for entry in value:
            _validate_unicode(entry)
    elif isinstance(value, dict):
        for key, entry in value.items():
            key.encode("utf-8")
            _validate_unicode(entry)


def _read_exact(stream: BinaryIO, length: int) -> bytes:
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("Truncated artifact data")
    return raw


def _file_state(stream: BinaryIO) -> tuple[int, int, int, int, int]:
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class _Tensor:
    name: str
    member: str
    shape: tuple[int, ...]
    dtype: str
    numel: int
    offset: int

    @property
    def nbytes(self) -> int:
        return self.numel * _DTYPES[self.dtype].size


def _tensor_header(stream: BinaryIO, size: int, member: str) -> list[_Tensor]:
    header_size = struct.unpack("<Q", _read_exact(stream, 8))[0]
    data_start = 8 + header_size
    if not 2 <= header_size <= _MAX_HEADER_BYTES or data_start > size:
        raise ValueError("Invalid safetensors header length")
    raw = _read_exact(stream, header_size)
    if not raw.startswith(b"{"):
        raise ValueError("Safetensors header must start with a JSON object")
    header = _json_object(raw, "safetensors header")
    if "__metadata__" in header:
        metadata = header.pop("__metadata__")
        if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
            raise ValueError("Invalid safetensors metadata")

    tensors = []
    payload_size = size - data_start
    for name, entry in header.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid tensor entry: {name}")  # noqa: TRY004
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _DTYPES:
            raise ValueError(f"Unsupported tensor dtype: {dtype!r}")
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError(f"Invalid tensor shape: {name}")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets):
            raise ValueError(f"Invalid tensor offsets: {name}")
        start, end = offsets
        if not 0 <= start <= end <= payload_size:
            raise ValueError(f"Tensor offsets out of bounds: {name}")
        size_per_element = _DTYPES[dtype].size
        expected, remainder = divmod(end - start, size_per_element)
        numel = 0 if 0 in shape else 1
        if numel:
            for dim in shape:
                numel *= dim
                if numel > expected:
                    break
        if numel != expected or remainder:
            raise ValueError(f"Tensor byte length mismatch: {name}")
        tensor = _Tensor(name, member, tuple(shape), dtype, numel, data_start + start)
        tensors.append(tensor)

    tensors.sort(key=lambda tensor: (tensor.offset, tensor.nbytes))
    cursor = data_start
    for tensor in tensors:
        if tensor.offset != cursor:
            raise ValueError(f"Overlapping or non-contiguous tensor offsets: {tensor.name}")
        cursor += tensor.nbytes
    if cursor != size:
        raise ValueError("Safetensors payload size does not match header")
    return tensors


def _verify_deflate(raw: BinaryIO, info: zipfile.ZipInfo, chunk_bytes: int) -> None:
    # ZipExtFile caps output at the declared size before checking CRC.
    # Verify the entire deflate stream so a forged size cannot hide extra output.
    raw.seek(info.header_offset + 26)
    name_bytes, extra_bytes = struct.unpack("<HH", _read_exact(raw, 4))
    raw.seek(name_bytes + extra_bytes, os.SEEK_CUR)
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    compressed, expanded = info.compress_size, info.file_size
    pending = b""
    crc = 0
    while not decoder.eof:
        if not pending and compressed:
            pending = _read_exact(raw, min(compressed, chunk_bytes))
            compressed -= len(pending)
        block = decoder.decompress(pending, min(expanded + 1, chunk_bytes))
        pending = decoder.unconsumed_tail
        expanded -= len(block)
        if expanded < 0:
            raise ValueError("ZIP member exceeds its declared expanded size")
        if not (block or pending or compressed or decoder.eof):
            raise ValueError("Truncated ZIP deflate stream")
        crc = zlib.crc32(block, crc)
    if expanded or compressed or pending or decoder.unused_data or crc != info.CRC:
        raise ValueError("ZIP member size or checksum mismatch")


class _Source:
    def __init__(self, root: Path, *, dir_fd: int | None = None, archive: zipfile.ZipFile | None = None):
        self.root = root
        self.dir_fd = dir_fd
        self.archive = archive
        self.members: dict[str, zipfile.ZipInfo] = {}
        self.file_states: dict[str, tuple[int, int, int, int, int]] = {}
        if archive is not None:
            for info in safe_zip_members(archive):
                if info.orig_filename != info.filename or info.flag_bits & 1:
                    raise ValueError("Invalid or encrypted ZIP member")
                if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                    raise ValueError("Unsupported ZIP compression method")
                if info.compress_type == zipfile.ZIP_STORED and info.file_size != info.compress_size:
                    raise ValueError("Stored ZIP member size mismatch")
                if not info.is_dir():
                    self.members[external_relative_path(info.filename).as_posix()] = info

    def names(self) -> set[str]:
        if self.archive is not None:
            return set(self.members)
        if self.dir_fd is not None:
            return set(os.listdir(self.dir_fd))
        return {entry.name for entry in self.root.iterdir()}

    @contextmanager
    def open(self, name: str) -> Iterator[tuple[BinaryIO, int]]:
        if self.archive is not None:
            info = self.members[name]
            with self.archive.open(info) as stream:
                yield stream, info.file_size
            return

        with ExitStack() as stack:
            if self.dir_fd is not None:
                fd = stack.enter_context(open_artifact(Path(name), root_fd=self.dir_fd))
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("Artifact must be a regular file")
                stream = stack.enter_context(os.fdopen(os.dup(fd), "rb"))
            else:
                stream = stack.enter_context(open_artifact_file(self.root / name))
            state = _file_state(stream)
            if self.file_states.setdefault(name, state) != state:
                raise ValueError(f"Artifact file changed while reading: {name}")
            yield stream, state[2]
            if _file_state(stream) != state:
                raise ValueError(f"Artifact file changed while reading: {name}")

    def read_json(self, name: str) -> dict[str, Any]:
        with self.open(name) as (stream, size):
            if size > _MAX_HEADER_BYTES:
                raise ValueError(f"JSON metadata exceeds size limit: {name}")
            return _json_object(_read_exact(stream, size), name)


def _consume(stream: BinaryIO, size: int, chunk_bytes: int, digest: Any = None) -> None:
    while size:
        raw = _read_exact(stream, min(size, chunk_bytes))
        if digest is not None:
            digest.update(raw)
        size -= len(raw)
    if stream.read(1):
        raise ValueError("Artifact size changed while reading")


def _hash_stream(stream: BinaryIO, size: int, chunk_bytes: int) -> bytes:
    digest = hashlib.sha256()
    _consume(stream, size, chunk_bytes, digest)
    return digest.digest()


def _verify_archive(archive: zipfile.ZipFile, raw: BinaryIO, chunk_bytes: int) -> None:
    for info in archive.infolist():
        # Opening checks local headers and compressed entry bounds.
        with archive.open(info) as member:
            if info.compress_type == zipfile.ZIP_STORED:
                _consume(member, info.file_size, chunk_bytes)
            else:
                _verify_deflate(raw, info, chunk_bytes)


def _directory_digest(source: _Source, names: set[str], chunk_bytes: int) -> str:
    digest = hashlib.sha256(b"dataforge.impact.xray.directory.v1\0")
    for name in sorted(names):
        encoded = name.encode("utf-8")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)
        with source.open(name) as (stream, size):
            digest.update(_hash_stream(stream, size, chunk_bytes))
    return digest.hexdigest()


def _weight_map(source: _Source) -> dict[str, str]:
    weight_map = source.read_json(_INDEX_NAME).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Checkpoint index requires a non-empty weight_map")
    result = {}
    for tensor, raw_name in weight_map.items():
        if not isinstance(raw_name, str):
            raise ValueError("Checkpoint shard name must be a string")  # noqa: TRY004
        name = external_relative_path(raw_name)
        if name.suffix.lower() != ".safetensors" or raw_name.endswith(("/", "\\")):
            raise ValueError("Checkpoint shard must be a safetensors file")
        result[tensor] = name.as_posix()
    return result


@dataclass
class _Checkpoint:
    source: _Source
    tensors: dict[str, _Tensor]
    metadata: dict[str, dict[str, Any]]
    digest: str


def _checkpoint(
    source: _Source, names: set[str], chunk_bytes: int, *,
    single: str | None = None, digest: str | None = None,
) -> _Checkpoint:
    weight_map = _weight_map(source) if digest is None and _INDEX_NAME in names else None
    if single is not None:
        shards = [single]
    elif weight_map is not None:
        shards = sorted(set(weight_map.values()))
    else:
        shards = sorted(name for name in names if name.lower().endswith(".safetensors"))
    if not shards:
        raise ValueError("No safetensors files in artifact")

    tensors = {}
    for member in shards:
        with source.open(member) as (stream, size):
            for tensor in _tensor_header(stream, size, member):
                if tensor.name in tensors:
                    raise ValueError(f"Duplicate checkpoint tensor: {tensor.name}")
                tensors[tensor.name] = tensor
    if weight_map is not None and weight_map != {name: tensor.member for name, tensor in tensors.items()}:
        raise ValueError("Checkpoint index weight_map does not match shard headers")

    metadata = {}
    included = set(shards)
    if weight_map is not None:
        included.add(_INDEX_NAME)
    metadata_root = posixpath.commonpath([str(PurePosixPath(name).parent) for name in shards])
    for name in _METADATA_NAMES:
        member = (PurePosixPath(metadata_root) / name).as_posix()
        if member not in names:
            member = name
        if member in names:
            metadata[name] = source.read_json(member)
            included.add(member)
    if digest is None:
        digest = _directory_digest(source, included, chunk_bytes)
    return _Checkpoint(source, tensors, metadata, digest)


@contextmanager
def _open_checkpoint(path: str | Path, chunk_bytes: int) -> Iterator[_Checkpoint]:
    if type(chunk_bytes) is not int or chunk_bytes < 64:
        raise ValueError("chunk_bytes must be an integer of at least 64")
    target = Path(path)
    try:
        mode = target.lstat()
        if is_link_metadata(mode):
            raise ValueError("Links are forbidden in artifact paths")
        if stat.S_ISDIR(mode.st_mode):
            with pin_artifact_directory(target) as dir_fd:
                source = _Source(target, dir_fd=dir_fd)
                yield _checkpoint(source, source.names(), chunk_bytes)
            return

        suffix = target.suffix.lower()
        if suffix == ".safetensors":
            source = _Source(target.parent)
            with source.open(target.name) as (stream, size):
                digest = _hash_stream(stream, size, chunk_bytes).hex()
            yield _checkpoint(source, source.names(), chunk_bytes, single=target.name, digest=digest)
        elif suffix == ".zip":
            with open_artifact_file(target) as stream:
                state = _file_state(stream)
                digest = _hash_stream(stream, state[2], chunk_bytes).hex()
                stream.seek(0)
                with zipfile.ZipFile(stream) as archive:
                    source = _Source(target.parent, archive=archive)
                    _verify_archive(archive, stream, chunk_bytes)
                    yield _checkpoint(source, source.names(), chunk_bytes, digest=digest)
                if _file_state(stream) != state:
                    raise ValueError("ZIP file changed while reading")
        else:
            raise ValueError("Expected a safetensors file, checkpoint directory or ZIP bundle")
    except (OSError, EOFError, RuntimeError, zipfile.BadZipFile, zlib.error) as exc:
        raise ValueError(f"Cannot read xray artifact: {exc}") from exc


class _TensorReader:
    """Keep one member open per artifact while visiting tensors in storage order."""

    def __init__(self, source: _Source, chunk_bytes: int):
        self.source = source
        self.chunk_bytes = chunk_bytes
        self.member: str | None = None
        self.handles = ExitStack()
        self.stream: BinaryIO | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self.handles.__exit__(exc_type, exc, traceback)

    def values(self, tensor: _Tensor) -> Iterator[int | float]:
        if self.member != tensor.member:
            self.handles.close()
            self.stream, _ = self.handles.enter_context(self.source.open(tensor.member))
            self.member = tensor.member
        stream = self.stream
        assert stream is not None
        if self.source.archive is None:
            stream.seek(tensor.offset)
        else:
            if tensor.offset < stream.tell():
                stream.seek(0)
            while stream.tell() < tensor.offset:
                _read_exact(stream, min(tensor.offset - stream.tell(), self.chunk_bytes))
        dtype = _DTYPES[tensor.dtype]
        chunk = self.chunk_bytes // dtype.size * dtype.size
        remaining = tensor.nbytes
        while remaining:
            raw = _read_exact(stream, min(chunk, remaining))
            remaining -= len(raw)
            if tensor.dtype == "BF16":
                for (value,) in dtype.iter_unpack(raw):
                    yield struct.unpack("<f", struct.pack("<I", value << 16))[0]
            else:
                for (value,) in dtype.iter_unpack(raw):
                    yield value


def _statistics(tensor: _Tensor, values: Iterator[int | float]) -> dict[str, Any]:
    finite = zeros = nans = infs = 0
    mean = squared = m2 = 0.0
    minimum = maximum = origin = total = 0
    correction = 0.0
    for value in values:
        if math.isnan(value):
            nans += 1
        elif math.isinf(value):
            infs += 1
        else:
            if finite == 0:
                minimum = maximum = origin = value
            minimum = min(minimum, value)
            maximum = max(maximum, value)
            finite += 1
            zeros += value == 0
            squared += value * value
            next_total = total + value
            if isinstance(value, float):
                # Preserve small terms that canceling large weights would otherwise discard.
                if abs(total) >= abs(value):
                    correction += (total - next_total) + value
                else:
                    correction += (value - next_total) + total
            total = next_total
            centered = value - origin
            delta = centered - mean
            mean += delta / finite
            m2 += delta * (centered - mean)

    return {
        "name": tensor.name, "shape": list(tensor.shape), "dtype": tensor.dtype,
        "numel": tensor.numel, "l2_norm": math.sqrt(squared),
        "rms": math.sqrt(squared / finite) if finite else None,
        "mean": total / finite + correction / finite if finite else None,
        "std": math.sqrt(max(0.0, m2 / finite)) if finite else None,
        "min": minimum if finite else None, "max": maximum if finite else None,
        "zero_fraction": zeros / tensor.numel if tensor.numel else 0.0,
        "nan_count": nans, "inf_count": infs,
    }


def _lora_modules(tensors: dict[str, _Tensor]) -> dict[tuple[str, str], dict[str, _Tensor]]:
    modules: dict[tuple[str, str], dict[str, _Tensor]] = {}
    for name, tensor in tensors.items():
        match = _LORA_NAME.fullmatch(name)
        if match:
            module, side, adapter = match.groups()
            modules.setdefault((module, adapter or ""), {})[side] = tensor
    return modules


def _lora_dimensions(pair: dict[str, _Tensor]) -> tuple[int, int, int] | None:
    a, b = pair.get("A"), pair.get("B")
    if a is None or b is None or len(a.shape) != 2 or len(b.shape) != 2:
        return None
    rank, in_features = a.shape
    out_features, b_rank = b.shape
    if rank <= 0 or b_rank != rank:
        return None
    return rank, in_features, out_features


def _lora_summary(
    config: dict[str, Any] | None, modules: dict[tuple[str, str], dict[str, _Tensor]],
    norms: dict[str, float | None],
) -> dict[str, Any] | None:
    if config is None and not modules:
        return None
    config = config or {}
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if rank is not None and (type(rank) is not int or not 0 < rank < 2**64):
        raise ValueError("Invalid adapter rank")
    if alpha is not None and (type(alpha) not in {int, float} or not 0 <= alpha <= sys.float_info.max):
        raise ValueError("Invalid adapter lora_alpha")

    pairs = []
    group_totals: dict[str, float | None] = {}
    ranks = set()
    for (module, adapter), pair in sorted(modules.items()):
        dims = _lora_dimensions(pair)
        if dims is None:
            continue
        pair_rank, inputs, outputs = dims
        ranks.add(pair_rank)
        norm_a, norm_b = norms[pair["A"].name], norms[pair["B"].name]
        scaling = alpha / (rank or pair_rank) if alpha is not None else 1.0
        bound = None if norm_a is None or norm_b is None else norm_b * norm_a * scaling
        if bound is not None and not math.isfinite(bound):
            bound = None
        row = {
            "module_name": module, "rank": pair_rank, "in_features": inputs, "out_features": outputs,
            "norm_a": norm_a, "norm_b": norm_b, "effective_delta_bound": bound,
        }
        if adapter:
            row["adapter_name"] = adapter
        pairs.append(row)
        _, _, group, _, _ = parse_tensor_location(module + ".weight")
        group_total = group_totals.get(group, 0.0)
        total = group_total + bound if group_total is not None and bound is not None else None
        group_totals[group] = total if total is not None and math.isfinite(total) else None

    if rank is None and len(ranks) == 1:
        rank = ranks.pop()
    return {
        "peft_type": config.get("peft_type", "LORA" if modules else None),
        "r": rank, "lora_alpha": alpha,
        "scaling": 1.0 if alpha is None else alpha / rank if rank else None,
        "paired_modules": pairs, "layer_group_totals": group_totals,
    }


def _special_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str):
            yield content
    elif isinstance(value, list):
        for entry in value:
            if isinstance(entry, (str, dict)):
                yield from _special_values(entry)


def _tokenizer_summary(metadata: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    config = metadata.get("tokenizer_config.json", {})
    tokenizer = metadata.get("tokenizer.json", {})
    special_map = metadata.get("special_tokens_map.json", {})
    if not any(name in metadata for name in _METADATA_NAMES[2:]):
        return None

    special = set()
    for doc in (config, special_map):
        for key, value in doc.items():
            if key.endswith(("_token", "_tokens")):
                if key == "extra_special_tokens" and isinstance(value, dict):
                    for token in value.values():
                        special.update(_special_values(token))
                else:
                    special.update(_special_values(value))
    added = tokenizer.get("added_tokens")
    decoder = config.get("added_tokens_decoder")
    for entries in (added, list(decoder.values()) if isinstance(decoder, dict) else None):
        if isinstance(entries, list):
            for token in entries:
                if isinstance(token, dict) and token.get("special") is True:
                    special.update(_special_values(token))

    model = tokenizer.get("model")
    vocab = model.get("vocab") if isinstance(model, dict) else None
    if vocab is None:
        vocab = tokenizer.get("vocab")
    if isinstance(vocab, (dict, list)):
        vocab_size = len(vocab)
    else:
        vocab_size = tokenizer.get("vocab_size", config.get("vocab_size"))
        if type(vocab_size) is not int or vocab_size < 0:
            vocab_size = None

    summary: dict[str, Any] = {"vocab_size": vocab_size, "special_tokens": sorted(special)}
    template = config.get("chat_template", tokenizer.get("chat_template"))
    if template is not None:
        if not isinstance(template, str):
            template = json.dumps(template, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        summary["chat_template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
    return summary


def inspect_model_xray(path: str | Path, *, chunk_bytes: int = _CHUNK_BYTES) -> dict[str, Any]:
    """Inspect every tensor and return up to 100 named rows plus aggregate counts.

    Norms and moments use finite values, and total_bytes counts tensor payloads.
    Directory digests cover shards, their index and recognized sidecars,
    while file digests hash the given file. ZIP supports Stored and Deflate.
    """
    with _open_checkpoint(path, chunk_bytes) as checkpoint:
        modules = _lora_modules(checkpoint.tensors)
        lora_names = {tensor.name for pair in modules.values() for tensor in pair.values()}
        norms = {}
        rows = {}
        visible = set(sorted(checkpoint.tensors)[:_MAX_TENSOR_ROWS])
        histogram: Counter[str] = Counter()
        parameters = nbytes = nan_tensors = inf_tensors = zero_tensors = 0
        with _TensorReader(checkpoint.source, chunk_bytes) as reader:
            for name, tensor in checkpoint.tensors.items():
                row = _statistics(tensor, reader.values(tensor))
                histogram[tensor.dtype] += 1
                parameters += tensor.numel
                nbytes += tensor.nbytes
                nan_tensors += row["nan_count"] > 0
                inf_tensors += row["inf_count"] > 0
                zero_tensors += row["zero_fraction"] == 1.0
                if name in lora_names:
                    norms[name] = None if row["nan_count"] or row["inf_count"] else row["l2_norm"]
                if name in visible:
                    rows[name] = row

        return {
            "schema_version": _SCHEMA_VERSION, "source_digest": checkpoint.digest,
            "tensor_count": len(checkpoint.tensors), "total_parameters": parameters, "total_bytes": nbytes,
            "dtype_histogram": dict(sorted(histogram.items())), "nan_tensor_count": nan_tensors,
            "inf_tensor_count": inf_tensors, "zero_tensor_count": zero_tensors,
            "tensors": [rows[name] for name in sorted(rows)],
            "lora_summary": _lora_summary(checkpoint.metadata.get("adapter_config.json"), modules, norms),
            "config_summary": checkpoint.metadata.get("config.json"),
            "tokenizer_summary": _tokenizer_summary(checkpoint.metadata),
        }


def _tensor_delta(left: Iterator[int | float], right: Iterator[int | float]) -> dict[str, Any]:
    delta_sq = left_sq = right_sq = dot = maximum = 0.0
    changed = nonfinite_changed = False
    for old, new in zip(left, right, strict=True):
        if not (math.isfinite(old) and math.isfinite(new)):
            if old != new and not (math.isnan(old) and math.isnan(new)):
                nonfinite_changed = True
            continue
        if old != new:
            changed = True
            # Mixed float/integer subtraction otherwise rounds neighboring I64 values to equality.
            if isinstance(new, int) and isinstance(old, float) and old.is_integer():
                diff = new - int(old)
            elif isinstance(old, int) and isinstance(new, float) and new.is_integer():
                diff = int(new) - old
            else:
                diff = new - old
            delta_sq += diff * diff
            maximum = max(maximum, abs(diff))
        left_sq += old * old
        right_sq += new * new
        dot += old * new

    if nonfinite_changed:
        return dict.fromkeys(("delta_l2_norm", "relative_delta", "cosine_similarity", "max_abs_delta")) | {
            "changed": True,
        }
    delta = math.sqrt(delta_sq)
    left_norm, right_norm = math.sqrt(left_sq), math.sqrt(right_sq)
    cosine = float(left_norm == right_norm)
    if left_norm and right_norm:
        cosine = max(-1.0, min(1.0, dot / (left_norm * right_norm)))
        if not changed:
            cosine = 1.0
    return {
        "delta_l2_norm": delta, "relative_delta": delta / (left_norm or 1.0),
        "cosine_similarity": cosine, "max_abs_delta": maximum, "changed": changed,
    }


def _config_diff(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    return {
        "added": {key: new[key] for key in sorted(new.keys() - old.keys())},
        "removed": {key: old[key] for key in sorted(old.keys() - new.keys())},
        "changed": {
            key: {"baseline": old[key], "candidate": new[key]}
            for key in sorted(old.keys() & new.keys()) if old[key] != new[key]
        },
    }


def _tokenizer_diff(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    old_size, new_size = old.get("vocab_size"), new.get("vocab_size")
    old_special, new_special = set(old.get("special_tokens", [])), set(new.get("special_tokens", []))
    return {
        "vocab_size_delta": new_size - old_size if old_size is not None and new_size is not None else None,
        "chat_template_changed": old.get("chat_template_sha256") != new.get("chat_template_sha256"),
        "added_special_tokens": sorted(new_special - old_special),
        "removed_special_tokens": sorted(old_special - new_special),
    }


def _adapter_compatibility(baseline: _Checkpoint, candidate: _Checkpoint) -> dict[str, Any] | None:
    modules = _lora_modules(candidate.tensors)
    if not modules and "adapter_config.json" not in candidate.metadata:
        return None
    matched, missing, mismatches, unpaired = [], [], [], []
    for (module, adapter), pair in sorted(modules.items()):
        label = {"module_name": module}
        if adapter:
            label["adapter_name"] = adapter
        if set(pair) != {"A", "B"}:
            unpaired.append(label)
            continue
        stem = module.removeprefix("base_model.model.")
        alternate = stem.removeprefix("model.") if stem.startswith("model.") else "model." + stem
        stems = dict.fromkeys((module, stem, alternate))
        target = next(
            (baseline.tensors[name] for prefix in stems for name in (prefix + ".weight", prefix)
             if name in baseline.tensors),
            None,
        )
        dims = _lora_dimensions(pair)
        if target is None:
            missing.append(label)
        if dims is None or (target is not None and target.shape != (dims[2], dims[1])):
            mismatches.append(label | {
                "base_shape": list(target.shape) if target is not None else None,
                "lora_a_shape": list(pair["A"].shape), "lora_b_shape": list(pair["B"].shape),
            })
        elif target is not None:
            matched.append(label)

    return {
        "compatible": bool(matched) and not (missing or mismatches or unpaired),
        "matched_modules": matched, "missing_modules": missing,
        "dimension_mismatches": mismatches, "unpaired_modules": unpaired,
    }


def diff_model_xray(
    baseline_path: str | Path, candidate_path: str | Path, *, chunk_bytes: int = _CHUNK_BYTES,
) -> dict[str, Any]:
    """Compare same-shape tensors, including tensors stored in differing dtypes.

    A zero baseline norm uses a denominator of one. Changed non-finite values
    and incompatible shapes have null numeric metrics. The changed count
    covers shared tensors, and relative aggregates use all numeric rows.
    """
    with (
        _open_checkpoint(baseline_path, chunk_bytes) as baseline,
        _open_checkpoint(candidate_path, chunk_bytes) as candidate,
        _TensorReader(baseline.source, chunk_bytes) as left,
        _TensorReader(candidate.source, chunk_bytes) as right,
    ):
        old, new = baseline.tensors, candidate.tensors
        shapes, dtypes, rows = [], [], []
        for name, a in old.items():
            b = new.get(name)
            if b is None:
                continue
            if a.dtype != b.dtype:
                dtypes.append(name)
            if a.shape != b.shape:
                shapes.append(name)
                metrics = dict.fromkeys(("delta_l2_norm", "relative_delta", "cosine_similarity", "max_abs_delta"))
                metrics["changed"] = True
            else:
                metrics = _tensor_delta(left.values(a), right.values(b))
                metrics["changed"] = metrics["changed"] or a.dtype != b.dtype
            rows.append({"name": name, **metrics})

        rows.sort(key=lambda row: row["name"])
        changed = [row for row in rows if row["changed"]]
        top = sorted(changed, key=lambda row: (
            row["relative_delta"] if row["relative_delta"] is not None else -1.0,
            row["delta_l2_norm"] if row["delta_l2_norm"] is not None else -1.0,
        ), reverse=True)[:20]
        relative = [row["relative_delta"] for row in rows if row["relative_delta"] is not None]

        return {
            "schema_version": _SCHEMA_VERSION, "baseline_digest": baseline.digest, "candidate_digest": candidate.digest,
            "added_tensors": sorted(new.keys() - old.keys()), "removed_tensors": sorted(old.keys() - new.keys()),
            "shape_changed_tensors": sorted(shapes), "dtype_changed_tensors": sorted(dtypes),
            "tensor_diffs": rows, "changed_tensor_count": len(changed),
            "max_relative_delta": max(relative, default=0.0),
            "mean_relative_delta": math.fsum(relative) / len(relative) if relative else 0.0,
            "top_changed_tensors": top,
            "config_diff": _config_diff(baseline.metadata.get("config.json", {}), candidate.metadata.get("config.json", {})),
            "tokenizer_diff": _tokenizer_diff(
                _tokenizer_summary(baseline.metadata) or {}, _tokenizer_summary(candidate.metadata) or {},
            ),
            "adapter_compatibility": _adapter_compatibility(baseline, candidate),
        }
