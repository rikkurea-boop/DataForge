"""Pure-stdlib `.safetensors`, LoRA adapter, and steering vector inspector & editor.

Per-layer norm aggregation and tensor distribution statistics are adapted from
`rockerBOO/lora-inspector-rs` (MIT), paired with interactive layer-band editing
aligned with `Extraltodeus/J-Wash` (Apache-2.0). Uses Python stdlib only so the
packaged desktop sidecar stays free of torch/numpy/safetensors runtime bloat.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from dataforge_workbench.security.supply_chain import assert_model_artifact_safe

from .models import StudioError, atomic_write_text
from .weights_codec import (
    _DTYPE_SIZES,
    _EDITABLE_FLOAT_DTYPES,
    _ENCODER_DECODER_RE,
    _MAX_EDIT_SCALE,
    _MAX_HEADER_BYTES,
    _MIN_EDIT_SCALE,
    _MODEL_LAYER_RE,
    _bf16_u16_to_float,
    _copy_file_atomic,
    _decode_float_slice,
    _encode_float_slice,
    _float_to_bf16_u16,
    _parse_safetensors_header,
    _parse_tensor_entries,
    _submodule_matches,
    _validate_scale,
    parse_tensor_location,
)
from .weights_streaming import (
    _DEFAULT_SURGERY_SUBMODULES,
    _LOCAL_NUMPY_MISSING_EXIT,
    _LOCAL_NUMPY_STREAM_WORKER,
    _NUMPY_BLOCK_BYTES,
    _STDLIB_SCALE_CHUNK_BYTES,
    _STREAM_CHUNK_BYTES,
    _apply_bias_shift_tensor,
    _apply_orthogonalize_tensor,
    _apply_scale_tensor,
    _decode_row_major_f32,
    _encode_row_major_f32,
    _resolve_checkpoint_layout,
    _resolve_external_numpy_python,
    _run_local_numpy_shard_worker,
    _safe_shard_path,
    _stream_orthogonalize_tensor,
    _stream_scale_tensor,
    _try_import_numpy,
    inspect_checkpoint_directory,
)
from .weights_streaming import (
    stream_bake_checkpoint_weights as _stream_bake_checkpoint_weights_impl,
)

__all__ = [
    "_DEFAULT_SURGERY_SUBMODULES",
    "_DTYPE_SIZES",
    "_EDITABLE_FLOAT_DTYPES",
    "_ENCODER_DECODER_RE",
    "_LOCAL_NUMPY_MISSING_EXIT",
    "_LOCAL_NUMPY_STREAM_WORKER",
    "_MAX_EDIT_SCALE",
    "_MAX_HEADER_BYTES",
    "_MIN_EDIT_SCALE",
    "_MODEL_LAYER_RE",
    "_NUMPY_BLOCK_BYTES",
    "_STDLIB_SCALE_CHUNK_BYTES",
    "_STREAM_CHUNK_BYTES",
    "_apply_bias_shift_tensor",
    "_apply_orthogonalize_tensor",
    "_apply_scale_tensor",
    "_bf16_u16_to_float",
    "_copy_file_atomic",
    "_decode_float_slice",
    "_decode_row_major_f32",
    "_encode_float_slice",
    "_encode_row_major_f32",
    "_float_to_bf16_u16",
    "_parse_safetensors_header",
    "_parse_tensor_entries",
    "_resolve_checkpoint_layout",
    "_resolve_external_numpy_python",
    "_run_local_numpy_shard_worker",
    "_safe_shard_path",
    "_stream_orthogonalize_tensor",
    "_stream_scale_tensor",
    "_submodule_matches",
    "_try_import_numpy",
    "_validate_scale",
    "edit_adapter_weights",
    "edit_steering_vector",
    "inspect_checkpoint_directory",
    "inspect_steering_vector",
    "inspect_weights_artifact",
    "parse_tensor_location",
    "stream_bake_checkpoint_weights",
]

_FULL_DECODE_NUMEL = 4096
_MAX_SAMPLE_COUNT = 2048
_TILE_DIM = 6
_WEIGHT_HIST_BINS = 12
_VECTOR_HIST_BINS = 24
_VECTOR_PROFILE_BUCKETS = 64
_MAX_INSPECT_JSON_BYTES = 750_000
_BLOCK_ORDER = {"encoder": 0, "decoder": 1, "model": 2, "other": 3}


def _validate_zip_member(member: zipfile.ZipInfo) -> str:
    raw = member.filename.replace("\\", "/")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts:
        raise StudioError("DF618", f"Unsafe zip member path in adapter archive: {member.filename}")
    return raw


def _find_safetensors_in_zip(zf: zipfile.ZipFile) -> str:
    candidates: list[tuple[int, str]] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = _validate_zip_member(info)
        if name.endswith(".safetensors"):
            priority = 0 if PurePosixPath(name).name == "adapter_model.safetensors" else 1
            candidates.append((priority, name))
    if not candidates:
        raise StudioError("DF618", "No .safetensors tensor file found inside archive")
    candidates.sort(key=lambda item: (item[0], len(item[1])))
    return candidates[0][1]


def _read_adapter_config_from_zip(zf: zipfile.ZipFile) -> dict[str, Any] | None:
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = _validate_zip_member(info)
        if PurePosixPath(name).name == "adapter_config.json":
            try:
                parsed = json.loads(zf.read(info).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _sample_floats_from_bytes(raw: bytes, dtype: str, numel: int) -> tuple[list[float], bool]:
    """Decode all floats when small, or deterministic uniform stride samples when large."""
    elem_size = _DTYPE_SIZES.get(dtype, 0)
    if numel == 0 or elem_size <= 0:
        return [], False
    if numel <= _FULL_DECODE_NUMEL:
        return _decode_float_slice(raw, dtype), False
    step = max(1, numel // _MAX_SAMPLE_COUNT)
    sampled_bytes = bytearray()
    for idx in range(0, numel, step):
        start = idx * elem_size
        end = start + elem_size
        if end > len(raw):
            break
        sampled_bytes.extend(raw[start:end])
        if len(sampled_bytes) // elem_size >= _MAX_SAMPLE_COUNT:
            break
    return _decode_float_slice(bytes(sampled_bytes), dtype), True


def _compute_histogram(values: Sequence[float], bins: int) -> list[dict[str, float | int]]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi, rel_tol=1e-12, abs_tol=1e-12):
        return [{"start": round(lo, 6), "end": round(hi, 6), "count": len(values), "norm": 1.0}]
    span = hi - lo
    counts = [0] * bins
    for v in values:
        pos = int(((v - lo) / span) * bins)
        pos = max(0, min(bins - 1, pos))
        counts[pos] += 1
    peak = max(counts) or 1
    out: list[dict[str, float | int]] = []
    for i, c in enumerate(counts):
        b_start = lo + (span * i) / bins
        b_end = lo + (span * (i + 1)) / bins
        out.append(
            {
                "start": round(b_start, 6),
                "end": round(b_end, 6),
                "count": c,
                "norm": round(c / peak, 4),
            }
        )
    return out


def _compute_2d_tile(
    raw: bytes,
    dtype: str,
    shape: Sequence[int],
    sampled_values: Sequence[float],
) -> list[list[float]]:
    if not sampled_values or not shape:
        return []
    if len(shape) == 1:
        cols = min(_TILE_DIM, len(sampled_values))
        step = max(1, len(sampled_values) // cols)
        row = []
        for c in range(cols):
            chunk = sampled_values[c * step : (c + 1) * step] or [sampled_values[-1]]
            row.append(round(sum(chunk) / len(chunk), 6))
        return [row]

    rows = int(shape[0])
    cols = 1
    for dim in shape[1:]:
        cols *= int(dim)
    if rows <= 0 or cols <= 0:
        return []
    out_r = min(_TILE_DIM, rows)
    out_c = min(_TILE_DIM, cols)
    elem_size = _DTYPE_SIZES[dtype]
    tile: list[list[float]] = []
    # Sample representative coordinates across full 2D matrix so large weights never stall.
    sub_r = max(1, min(2, rows // out_r))
    sub_c = max(1, min(2, cols // out_c))
    tile_chunk = bytearray()
    counts_per_cell: list[int] = []
    for r_bin in range(out_r):
        r_start = (r_bin * rows) // out_r
        r_end = max(r_start + 1, ((r_bin + 1) * rows) // out_r)
        r_indices = [r_start + ((k * (r_end - r_start)) // sub_r) for k in range(sub_r)]
        for c_bin in range(out_c):
            c_start = (c_bin * cols) // out_c
            c_end = max(c_start + 1, ((c_bin + 1) * cols) // out_c)
            c_indices = [c_start + ((k * (c_end - c_start)) // sub_c) for k in range(sub_c)]
            cell_count = 0
            for ri in r_indices:
                row_base = ri * cols
                for ci in c_indices:
                    pos = (row_base + ci) * elem_size
                    if pos + elem_size <= len(raw):
                        tile_chunk.extend(raw[pos : pos + elem_size])
                        cell_count += 1
            counts_per_cell.append(cell_count)

    decoded = _decode_float_slice(bytes(tile_chunk), dtype)
    cursor = 0
    cell_idx = 0
    for _r_bin in range(out_r):
        tile_row: list[float] = []
        for _c_bin in range(out_c):
            n_cell = counts_per_cell[cell_idx]
            cell_idx += 1
            if n_cell > 0:
                vals = decoded[cursor : cursor + n_cell]
                cursor += n_cell
                tile_row.append(round(sum(vals) / n_cell, 6))
            else:
                tile_row.append(0.0)
        tile.append(tile_row)
    return tile


def _summarize_tensor(name: str, entry: Mapping[str, Any], raw: bytes) -> dict[str, Any]:
    dtype = str(entry.get("dtype") or "UNKNOWN")
    raw_shape = entry.get("shape")
    if not isinstance(raw_shape, list):
        raise StudioError("DF618", f"Invalid tensor shape metadata for {name}")
    shape = [int(d) for d in raw_shape]
    numel = 1
    for dim in shape:
        numel *= dim
    block_group, layer_index, layer_key, submodule, lora_side = parse_tensor_location(name)
    base: dict[str, Any] = {
        "name": name,
        "dtype": dtype,
        "shape": shape,
        "numel": numel,
        "bytes": len(raw),
        "block_group": block_group,
        "layer_index": layer_index,
        "layer_key": layer_key,
        "submodule": submodule,
        "lora_side": lora_side,
    }
    if dtype not in _EDITABLE_FLOAT_DTYPES or numel == 0:
        return {
            **base,
            "sampled": False,
            "l2_norm": 0.0,
            "rms": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "min_val": 0.0,
            "max_val": 0.0,
            "abs_max": 0.0,
            "zero_fraction": 1.0 if numel > 0 else 0.0,
            "histogram": [],
            "tile": [],
        }

    values, sampled = _sample_floats_from_bytes(raw, dtype, numel)
    finite_vals = [v for v in values if math.isfinite(v)] or [0.0]
    n = len(finite_vals)
    mean_v = sum(finite_vals) / n
    sq_sum = sum(v * v for v in finite_vals)
    rms = math.sqrt(sq_sum / n)
    var = max(0.0, (sq_sum / n) - (mean_v * mean_v))
    std_v = math.sqrt(var)
    min_v = min(finite_vals)
    max_v = max(finite_vals)
    abs_max_v = max(abs(min_v), abs(max_v))
    zeros = sum(1 for v in finite_vals if abs(v) <= 1e-12)
    l2_norm = rms * math.sqrt(numel)
    return {
        **base,
        "sampled": sampled,
        "l2_norm": round(l2_norm, 6),
        "rms": round(rms, 6),
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "min_val": round(min_v, 6),
        "max_val": round(max_v, 6),
        "abs_max": round(abs_max_v, 6),
        "zero_fraction": round(zeros / n, 4),
        "histogram": _compute_histogram(finite_vals, _WEIGHT_HIST_BINS),
        "tile": _compute_2d_tile(raw, dtype, shape, finite_vals),
    }


def _aggregate_layers(tensors: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], str]:
    by_layer: dict[tuple[str, int | None, str], list[dict[str, Any]]] = defaultdict(list)
    submodules_seen: set[str] = set()
    groups_seen: set[str] = set()

    for t in tensors:
        by_layer[(t["block_group"], t["layer_index"], t["layer_key"])].append(t)
        submodules_seen.add(str(t["submodule"]))
        groups_seen.add(str(t["block_group"]))

    ordered_keys = sorted(
        by_layer.keys(),
        key=lambda k: (_BLOCK_ORDER.get(k[0], 99), k[1] if k[1] is not None else 10**9, k[2]),
    )
    submodules = sorted(submodules_seen)

    layers_out: list[dict[str, Any]] = []
    for block_group, layer_index, layer_key in ordered_keys:
        items = by_layer[(block_group, layer_index, layer_key)]
        sub_map: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "l2_norm": 0.0,
                "rms_sum": 0.0,
                "count": 0,
                "params": 0,
                "lora_a_norm": None,
                "lora_b_norm": None,
                "rank": None,
            }
        )
        total_sq = 0.0
        total_params = 0
        for item in items:
            sub = str(item["submodule"])
            bucket = sub_map[sub]
            norm_v = float(item["l2_norm"])
            total_sq += norm_v * norm_v
            total_params += int(item["numel"])
            bucket["l2_norm"] += norm_v * norm_v
            bucket["rms_sum"] += float(item["rms"])
            bucket["count"] += 1
            bucket["params"] += int(item["numel"])
            if item["lora_side"] == "lora_A":
                bucket["lora_a_norm"] = norm_v
                if len(item["shape"]) == 2:
                    bucket["rank"] = min(int(item["shape"][0]), int(item["shape"][1]))
            elif item["lora_side"] == "lora_B":
                bucket["lora_b_norm"] = norm_v
                if len(item["shape"]) == 2:
                    bucket["rank"] = min(int(item["shape"][0]), int(item["shape"][1]))

        sub_out: dict[str, dict[str, Any]] = {}
        eff_sq = 0.0
        for sub_name, bucket in sub_map.items():
            a_norm = bucket["lora_a_norm"]
            b_norm = bucket["lora_b_norm"]
            if a_norm is not None and b_norm is not None:
                eff_norm = a_norm * b_norm
            else:
                eff_norm = math.sqrt(bucket["l2_norm"])
            eff_sq += eff_norm * eff_norm
            sub_out[sub_name] = {
                "l2_norm": round(math.sqrt(bucket["l2_norm"]), 6),
                "effective_norm": round(eff_norm, 6),
                "rms": round(bucket["rms_sum"] / max(1, bucket["count"]), 6),
                "params": bucket["params"],
                "rank": bucket["rank"],
            }
        layers_out.append(
            {
                "layer_key": layer_key,
                "block_group": block_group,
                "layer_index": layer_index,
                "total_params": total_params,
                "l2_norm": round(math.sqrt(total_sq), 6),
                "effective_norm": round(math.sqrt(eff_sq), 6),
                "submodules": sub_out,
            }
        )

    if "encoder" in groups_seen and "decoder" in groups_seen:
        arch = "Seq2Seq Encoder-Decoder"
    elif "model" in groups_seen:
        arch = "CausalLM Decoder"
    else:
        arch = "Custom Tensor Module"
    return layers_out, submodules, arch


class _TensorView:
    """Read only the bounded samples requested by the inspector."""

    def __init__(self, stream: BinaryIO, offset: int, size: int):
        self.stream, self.offset, self.size = stream, offset, size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, key: slice) -> bytes:
        start, end, step = key.indices(self.size)
        if step != 1:
            raise ValueError("Tensor samples must be contiguous")
        self.stream.seek(self.offset + start)
        raw = self.stream.read(end - start)
        if len(raw) != end - start:
            raise StudioError("DF618", "Truncated tensor sample")
        return raw


def _inspect_safetensors_stream(
    stream: BinaryIO,
    *,
    total_bytes: int | None,
    source_path: str,
    inner_name: str,
    adapter_config: dict[str, Any] | None,
) -> dict[str, Any]:
    if isinstance(stream, zipfile.ZipExtFile):
        # Decompress once; random sampling a deflated stream repeatedly is quadratic.
        with tempfile.TemporaryFile() as spool:
            shutil.copyfileobj(stream, spool, length=1024 * 1024)
            spool.seek(0)
            return _inspect_safetensors_stream(
                spool, total_bytes=total_bytes, source_path=source_path,
                inner_name=inner_name, adapter_config=adapter_config,
            )
    header, data_start = _parse_safetensors_header(stream, total_bytes=total_bytes)
    metadata = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    parsed_entries = _parse_tensor_entries(header)

    # Read tensors in ascending byte-offset order so deflated ZipExtFile never seeks backwards.
    summaries_by_idx: dict[int, dict[str, Any]] = {}
    for orig_idx, name, entry, off0, off1 in sorted(parsed_entries, key=lambda item: (item[3], item[0])):
        size = off1 - off0
        if total_bytes is not None and data_start + off1 > total_bytes:
            raise StudioError("DF618", f"Truncated tensor payload for {name}")
        if size <= _FULL_DECODE_NUMEL * 8:
            stream.seek(data_start + off0)
            raw = stream.read(size)
            if len(raw) != size:
                raise StudioError("DF618", f"Truncated tensor payload for {name}")
        else:
            raw = _TensorView(stream, data_start + off0, size)
        summaries_by_idx[orig_idx] = _summarize_tensor(name, entry, raw)

    tensors: list[dict[str, Any]] = [summaries_by_idx[orig_idx] for orig_idx, *_rest in parsed_entries]
    dtype_counts: dict[str, int] = defaultdict(int)
    total_params = 0
    for summary in tensors:
        dtype_counts[summary["dtype"]] += 1
        total_params += int(summary["numel"])

    layers, submodules, architecture = _aggregate_layers(tensors)
    groups_seen = {str(layer.get("block_group") or "") for layer in layers}
    architecture = _resolve_architecture_label(groups_seen, adapter_config)
    file_size = Path(source_path).stat().st_size
    report = {
        "source_path": source_path,
        "tensor_file": inner_name,
        "file_bytes": int(file_size),
        "architecture_summary": architecture,
        "total_tensors": len(tensors),
        "total_params": total_params,
        "dtype_counts": dict(dtype_counts),
        "metadata": dict(metadata),
        "adapter_config": adapter_config,
        "submodules": submodules,
        "layers": layers,
        "tensors": tensors,
    }
    # Keep IPC response comfortably under Desktop protocol's 1 MiB frame cap.
    if len(json.dumps(report, separators=(",", ":"))) > _MAX_INSPECT_JSON_BYTES:
        for t in tensors:
            if t["lora_side"] == "lora_A":
                t["tile"] = []
                t["histogram"] = []
    if len(json.dumps(report, separators=(",", ":"))) > _MAX_INSPECT_JSON_BYTES:
        by_norm = sorted(range(len(tensors)), key=lambda i: float(tensors[i]["l2_norm"]), reverse=True)
        keep_detail = set(by_norm[:120])
        for idx, t in enumerate(tensors):
            if idx not in keep_detail:
                t["tile"] = []
                t["histogram"] = []
    return report


def _resolve_architecture_label(
    groups_seen: set[str],
    adapter_config: Mapping[str, Any] | None = None,
) -> str:
    task_type = str((adapter_config or {}).get("task_type") or "").strip().upper()
    if "encoder" in groups_seen and "decoder" in groups_seen:
        return "Seq2Seq Encoder-Decoder"
    if task_type == "SEQ_2_SEQ_LM":
        return "Seq2Seq LoRA Adapter"
    if "model" in groups_seen:
        return "CausalLM Decoder"
    return "Custom Tensor Module"


def _read_sibling_adapter_config(target: Path) -> dict[str, Any] | None:
    cfg_path = target.parent / "adapter_config.json"
    if not cfg_path.is_file() or cfg_path.is_symlink():
        return None
    try:
        if cfg_path.stat().st_size > 262_144:
            return None
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def inspect_weights_artifact(path: str | Path) -> dict[str, Any]:
    """Inspect a local `.safetensors` file or LoRA adapter `.zip` using stdlib only."""
    target = Path(path)
    if not target.is_file():
        raise StudioError("DF102", f"Weight file not found: {target}")
    scan_report = assert_model_artifact_safe(target)
    suffix = target.suffix.lower()
    if suffix == ".zip":
        try:
            with zipfile.ZipFile(target, "r") as zf:
                member_name = _find_safetensors_in_zip(zf)
                info = zf.getinfo(member_name)
                cfg = _read_adapter_config_from_zip(zf)
                with zf.open(info, "r") as handle:
                    report = _inspect_safetensors_stream(
                        handle,
                        total_bytes=info.file_size,
                        source_path=str(target),
                        inner_name=member_name,
                        adapter_config=cfg,
                    )
                    report["security_scan"] = scan_report
                    return report
        except zipfile.BadZipFile as exc:
            raise StudioError("DF618", f"Corrupt adapter zip archive: {exc}") from exc
    if suffix == ".safetensors":
        sibling_cfg = _read_sibling_adapter_config(target)
        with target.open("rb") as handle:
            report = _inspect_safetensors_stream(
                handle,
                total_bytes=target.stat().st_size,
                source_path=str(target),
                inner_name=target.name,
                adapter_config=sibling_cfg,
            )
            report["security_scan"] = scan_report
            return report
    raise StudioError("DF618", f"Unsupported weights file format: {target.suffix or target.name}")


def _resolve_layer_scale(
    layer_scales: Mapping[str, float],
    *,
    layer_key: str,
    layer_idx: int | None,
    block_group: str,
) -> float:
    if layer_key in layer_scales:
        return float(layer_scales[layer_key])
    if layer_idx is not None:
        idx_str = str(layer_idx)
        if idx_str in layer_scales:
            return float(layer_scales[idx_str])
        if block_group == "model":
            for cand in (f"l{idx_str}", f"L{idx_str}"):
                if cand in layer_scales:
                    return float(layer_scales[cand])
        elif block_group in {"encoder", "decoder"}:
            prefix = "E" if block_group == "encoder" else "D"
            for cand in (f"{prefix.lower()}{idx_str}", f"{prefix}{idx_str}"):
                if cand in layer_scales:
                    return float(layer_scales[cand])
    return 1.0


def _rewrite_safetensors_stream(
    stream: BinaryIO,
    output: BinaryIO,
    *,
    total_bytes: int | None,
    global_scale: float,
    layer_scales: Mapping[str, float],
    zero_modules: frozenset[str],
    edit_record: Mapping[str, Any],
    standalone: bool = True,
) -> tuple[int, int]:
    header, data_start = _parse_safetensors_header(stream, total_bytes=total_bytes)
    parsed_items = _parse_tensor_entries(header)

    from dataforge_workbench.impact.lora_sweep import (
        ImpactError,
        delta_scale_targets,
        lora_factor,
    )

    names = [item[1] for item in parsed_items]
    if global_scale == 1 and not layer_scales and not zero_modules:
        targets = set()
    elif standalone and all(name.endswith((".weight", ".bias")) and "lora_" not in name.lower() for name in names):
        # Ordinary checkpoint surgery is independent of adapter delta editing.
        targets = {name for name in names if name.endswith(".weight")}
    else:
        try:
            targets = delta_scale_targets(names)
        except ImpactError as exc:
            raise StudioError("DF618", str(exc)) from exc

    new_header: dict[str, Any] = {}
    old_meta = header.get("__metadata__")
    meta_copy: dict[str, str] = (
        {str(k): str(v) for k, v in old_meta.items()} if isinstance(old_meta, dict) else {}
    )
    meta_copy["dataforge_weight_edits"] = json.dumps(edit_record, ensure_ascii=False)
    new_header["__metadata__"] = meta_copy

    ordered = sorted(parsed_items, key=lambda item: (item[3], item[0]))
    cursor = 0
    offsets = {}
    for _idx, name, entry, off0, off1 in ordered:
        size = off1 - off0
        offsets[name] = [cursor, cursor + size]
        cursor += size
    for _idx, name, entry, _off0, _off1 in parsed_items:
        new_header[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": offsets[name]}
    header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    output.write(struct.pack("<Q", len(header_bytes)))
    output.write(header_bytes)
    modified_tensors = zeroed_tensors = 0
    for _idx, name, entry, off0, off1 in ordered:
        dtype = str(entry.get("dtype") or "")
        factor = lora_factor(name)
        block_group, layer_idx, layer_key, submodule, _ = parse_tensor_location(factor[1] if factor else name)
        is_zeroed = bool(zero_modules) and _submodule_matches(submodule, zero_modules)
        layer_factor = _resolve_layer_scale(layer_scales, layer_key=layer_key, layer_idx=layer_idx, block_group=block_group)
        scale = (0.0 if is_zeroed else global_scale * layer_factor) if name in targets else 1.0
        editable = dtype in _EDITABLE_FLOAT_DTYPES and off1 > off0 and not math.isclose(scale, 1.0, rel_tol=1e-9, abs_tol=1e-9)
        zeroed = editable and math.isclose(scale, 0.0, abs_tol=1e-12)
        if editable and not zeroed:
            _stream_scale_tensor(stream, output, tensor_offset=data_start + off0,
                                 nbytes=off1 - off0, dtype=dtype, scale=scale, np_mod=None)
        else:
            stream.seek(data_start + off0)
            remaining = off1 - off0
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise StudioError("DF618", f"Truncated tensor payload for {name}")
                output.write(bytes(len(chunk)) if zeroed else chunk)
                remaining -= len(chunk)
        modified_tensors += int(editable)
        zeroed_tensors += int(zeroed)
    return modified_tensors, zeroed_tensors


def edit_adapter_weights(
    source_path: str | Path,
    output_path: str | Path,
    *,
    global_scale: float = 1.0,
    layer_scales: Mapping[str, float] | None = None,
    zero_modules: Sequence[str] = (),
) -> dict[str, Any]:
    """Scale layers or zero submodules of a `.safetensors` / LoRA `.zip` atomically."""
    src = Path(source_path)
    dst = Path(output_path)
    if not src.is_file():
        raise StudioError("DF102", f"Source weight file not found: {src}")
    assert_model_artifact_safe(src)

    g_scale = _validate_scale(global_scale, "global_scale")
    clean_layer_scales: dict[str, float] = {}
    if layer_scales:
        for k, v in layer_scales.items():
            key = str(k).strip()
            if key:
                clean_layer_scales[key] = _validate_scale(v, f"layer_scales[{key}]")
    clean_zero_modules = tuple(sorted({str(m).strip() for m in zero_modules if str(m).strip()}))
    zero_set = frozenset(clean_zero_modules)

    edit_record = {
        "source_path": src.name,
        "global_scale": g_scale,
        "layer_scales": clean_layer_scales,
        "zero_modules": list(clean_zero_modules),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".df_weights_", suffix=dst.suffix, dir=str(dst.parent))
    tmp_path = Path(tmp_name)

    try:
        src_suffix = src.suffix.lower()
        with os.fdopen(fd, "wb") as tmp_fh:
            if src_suffix == ".zip":
                try:
                    with zipfile.ZipFile(src, "r") as z_in:
                        tensor_member = _find_safetensors_in_zip(z_in)
                        with zipfile.ZipFile(tmp_fh, "w", compression=zipfile.ZIP_DEFLATED) as z_out:
                            for member in z_in.infolist():
                                if member.is_dir():
                                    continue
                                clean_member = _validate_zip_member(member)
                                out_info = zipfile.ZipInfo(clean_member)
                                out_info.compress_type = zipfile.ZIP_STORED if clean_member == tensor_member else zipfile.ZIP_DEFLATED
                                with z_in.open(member) as handle, z_out.open(out_info, "w", force_zip64=True) as output:
                                    if clean_member == tensor_member:
                                        modified_count, zeroed_count = _rewrite_safetensors_stream(
                                            handle, output, standalone=False, total_bytes=member.file_size,
                                            global_scale=g_scale, layer_scales=clean_layer_scales,
                                            zero_modules=zero_set, edit_record=edit_record,
                                        )
                                    else:
                                        shutil.copyfileobj(handle, output, length=1024 * 1024)
                except zipfile.BadZipFile as exc:
                    raise StudioError("DF618", f"Corrupt adapter zip archive: {exc}") from exc
            elif src_suffix == ".safetensors":
                with src.open("rb") as handle:
                    modified_count, zeroed_count = _rewrite_safetensors_stream(
                        handle, tmp_fh,
                        standalone=True,
                        total_bytes=src.stat().st_size,
                        global_scale=g_scale,
                        layer_scales=clean_layer_scales,
                        zero_modules=zero_set,
                        edit_record=edit_record,
                    )
            else:
                raise StudioError("DF618", f"Unsupported weights file format: {src.suffix or src.name}")
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())

        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "output_path": str(dst),
        "output_bytes": int(dst.stat().st_size),
        "modified_tensors": modified_count,
        "zeroed_tensors": zeroed_count,
        "global_scale": g_scale,
        "layer_scales": clean_layer_scales,
        "zero_modules": list(clean_zero_modules),
    }


def _compute_top_neurons(direction: Sequence[float], top_k: int = 24) -> list[dict[str, Any]]:
    ranked = sorted(enumerate(direction), key=lambda item: abs(item[1]), reverse=True)[:top_k]
    return [
        {
            "neuron_index": idx,
            "weight": round(val, 6),
            "polarity": "positive" if val >= 0 else "negative",
        }
        for idx, val in ranked
    ]


def _downsample_profile(direction: Sequence[float], buckets: int = _VECTOR_PROFILE_BUCKETS) -> list[float]:
    n = len(direction)
    if n == 0:
        return []
    count = min(buckets, n)
    out: list[float] = []
    for i in range(count):
        start = (i * n) // count
        end = max(start + 1, ((i + 1) * n) // count)
        chunk = direction[start:end]
        out.append(round(sum(chunk) / len(chunk), 6))
    return out


def _extract_vector_values(
    payload: Mapping[str, Any],
    meta: Mapping[str, Any] | None = None,
) -> tuple[list[float], bool]:
    """Extract dense `vector`/`direction` floats, or fallback to sparse `top_neurons` weights."""
    raw = payload.get("vector")
    if not isinstance(raw, list) or not raw:
        raw = payload.get("direction")
    if isinstance(raw, list) and raw:
        vals: list[float] = []
        for x in raw:
            if isinstance(x, bool):
                raise StudioError("DF618", "Steering vector contains non-numeric weights")
            try:
                val = float(x)
            except (TypeError, ValueError) as exc:
                raise StudioError("DF618", f"Steering vector contains non-numeric weights: {exc}") from None
            if not math.isfinite(val):
                raise StudioError("DF618", "Steering vector contains nonfinite weights")
            vals.append(val)
        if vals:
            for source in (payload, meta or {}):
                if "vector_dim" in source:
                    dimension = source["vector_dim"]
                    if type(dimension) is not int or dimension != len(vals):
                        raise StudioError("DF618", "Declared vector dimension does not match dense vector length")
            return vals, True
    neurons = payload.get("top_neurons")
    if not isinstance(neurons, list) or not neurons:
        neurons = (meta or {}).get("top_neurons")
    if isinstance(neurons, list) and neurons:
        weights = [
            float(item["weight"])
            for item in neurons
            if isinstance(item, Mapping) and isinstance(item.get("weight"), (int, float))
        ]
        if weights:
            return weights, False
    return [], False


def _optional_finite_float(
    payload: Mapping[str, Any],
    meta: Mapping[str, Any],
    key: str,
) -> float | None:
    """Return rounded finite float for an optional diagnostic field, or None."""
    raw = payload.get(key)
    if raw is None:
        raw = meta.get(key)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return round(val, 6) if math.isfinite(val) else None


def inspect_steering_vector(vector_path: str | Path, *, meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compute norm, distribution histogram, downsampled profile, and top neurons for a steering vector."""
    path = Path(vector_path)
    if not path.is_file():
        raise StudioError("DF102", f"Steering vector file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Invalid steering vector JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise StudioError("DF618", "Steering vector JSON must be an object")

    merged_meta = dict(meta) if meta else {}
    direction, has_dense_vector = _extract_vector_values(payload, merged_meta)
    top_neurons = payload.get("top_neurons")
    if not isinstance(top_neurons, list) or not top_neurons:
        raw_meta_neurons = merged_meta.get("top_neurons")
        top_neurons = list(raw_meta_neurons) if isinstance(raw_meta_neurons, list) else []
    if not top_neurons and direction:
        top_neurons = _compute_top_neurons(direction, top_k=24)

    n = int(merged_meta.get("vector_dim") or payload.get("vector_dim") or len(direction))
    if direction:
        sq_sum = sum(v * v for v in direction)
        l2_norm = math.sqrt(sq_sum)
        mean_v = sum(direction) / len(direction)
        std_v = math.sqrt(max(0.0, (sq_sum / len(direction)) - (mean_v * mean_v)))
        min_v = min(direction)
        max_v = max(direction)
        abs_max_v = max(abs(min_v), abs(max_v))
    else:
        l2_norm = mean_v = std_v = min_v = max_v = abs_max_v = 0.0

    return {
        "vector_id": str(merged_meta.get("vector_id") or payload.get("vector_id") or path.stem),
        "trait": str(merged_meta.get("trait") or payload.get("trait") or "unknown"),
        "base_model": str(merged_meta.get("base_model") or payload.get("base_model") or "unknown"),
        "target_layers": list(merged_meta.get("target_layers") or payload.get("target_layers") or []),
        "layer_fraction": float(merged_meta.get("layer_fraction") or payload.get("layer_fraction") or 0.6),
        "vector_path": str(path),
        "has_dense_vector": has_dense_vector,
        "status": str(payload.get("status") or ("ready" if has_dense_vector else "sparse_or_pending")),
        "vector_dim": n,
        "l2_norm": round(l2_norm, 6),
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "min_val": round(min_v, 6),
        "max_val": round(max_v, 6),
        "abs_max": round(abs_max_v, 6),
        "raw_diff_norm": _optional_finite_float(payload, merged_meta, "raw_diff_norm"),
        "mean_hidden_norm": _optional_finite_float(payload, merged_meta, "mean_hidden_norm"),
        "top_neurons": list(top_neurons[:24]),
        "histogram": _compute_histogram(direction, _VECTOR_HIST_BINS),
        "magnitude_profile": _downsample_profile(direction, _VECTOR_PROFILE_BUCKETS),
    }


def edit_steering_vector(
    source_vector_path: str | Path,
    output_vector_path: str | Path,
    *,
    scale: float = 1.0,
    clamp_abs: float | None = None,
    zero_neuron_indices: Sequence[int] = (),
    keep_top_k: int | None = None,
    normalize: bool = True,
    new_trait: str | None = None,
) -> dict[str, Any]:
    """Transform a steering vector (mute neurons, sparsify top-k, clamp, scale, normalize)."""
    src = Path(source_vector_path)
    dst = Path(output_vector_path)
    if not src.is_file():
        raise StudioError("DF102", f"Source steering vector not found: {src}")
    g_scale = _validate_scale(scale, "scale")
    if clamp_abs is not None:
        if isinstance(clamp_abs, bool):
            raise StudioError("DF618", "clamp_abs must be positive and finite")
        clamp_val = float(clamp_abs)
        if not math.isfinite(clamp_val) or clamp_val <= 0:
            raise StudioError("DF618", "clamp_abs must be positive and finite")
    else:
        clamp_val = None
    if keep_top_k is not None and (isinstance(keep_top_k, bool) or int(keep_top_k) < 1):
        raise StudioError("DF618", "keep_top_k must be >= 1")

    try:
        payload = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Invalid source steering vector JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise StudioError("DF618", "Source steering vector must be a JSON object")

    direction, has_dense = _extract_vector_values(payload)
    if not has_dense or not direction:
        raise StudioError("DF618", "Source steering vector lacks dense float weights (extract on GPU first)")
    dim = len(direction)

    zero_set: set[int] = set()
    for raw_idx in zero_neuron_indices:
        if isinstance(raw_idx, bool):
            raise StudioError("DF618", "zero_neuron_indices must contain integer indices, not booleans")
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise StudioError("DF618", f"Invalid neuron index {raw_idx!r}: {exc}") from None
        if 0 <= idx < dim:
            zero_set.add(idx)
    edited = [0.0 if i in zero_set else direction[i] for i in range(dim)]

    if keep_top_k is not None and int(keep_top_k) < dim:
        keep_indices = {
            idx for idx, _ in sorted(enumerate(edited), key=lambda item: abs(item[1]), reverse=True)[: int(keep_top_k)]
        }
        edited = [edited[i] if i in keep_indices else 0.0 for i in range(dim)]

    if clamp_val is not None:
        edited = [max(-clamp_val, min(clamp_val, v)) for v in edited]

    edited = [v * g_scale for v in edited]
    norm = math.sqrt(sum(v * v for v in edited))
    if norm <= 1e-12:
        raise StudioError("DF618", "Edited steering vector collapsed to zero norm")
    if normalize:
        edited = [v / norm for v in edited]

    rounded = [round(v, 8) for v in edited]
    top_neurons = _compute_top_neurons(edited, top_k=24)
    out_payload = dict(payload)
    out_payload["vector"] = rounded
    if "direction" in payload:
        out_payload["direction"] = rounded
    out_payload["vector_dim"] = dim
    out_payload["top_neurons"] = top_neurons
    out_payload["status"] = "ready"
    if new_trait and new_trait.strip():
        out_payload["trait"] = new_trait.strip()
    out_payload["edit_history"] = [
        *list(payload.get("edit_history") or []),
        {
            "scale": g_scale,
            "clamp_abs": clamp_val,
            "zeroed_count": len(zero_set),
            "keep_top_k": int(keep_top_k) if keep_top_k is not None else None,
            "normalized": bool(normalize),
        },
    ]

    atomic_write_text(dst, json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n")
    return inspect_steering_vector(dst, meta=out_payload)


def stream_bake_checkpoint_weights(
    *,
    source_path: str | Path,
    output_dir: str | Path,
    mode: str = "orthogonalize",
    direction: Sequence[float] | None = None,
    alpha: float = 1.0,
    preserve_norm: bool = False,
    protect_direction: Sequence[float] | None = None,
    layer_indices: Sequence[int] | None = None,
    target_submodules: Sequence[str] = _DEFAULT_SURGERY_SUBMODULES,
    layer_scale: float = 1.0,
    create_missing_bias: bool = True,
    numpy_python: str | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stream-modify sharded or single `.safetensors` checkpoints with O(1 tensor) peak RAM."""
    return _stream_bake_checkpoint_weights_impl(
        source_path=source_path,
        output_dir=output_dir,
        mode=mode,
        direction=direction,
        alpha=alpha,
        preserve_norm=preserve_norm,
        protect_direction=protect_direction,
        layer_indices=layer_indices,
        target_submodules=target_submodules,
        layer_scale=layer_scale,
        create_missing_bias=create_missing_bias,
        numpy_python=numpy_python,
        on_progress=on_progress,
        _numpy_importer=_try_import_numpy,
    )
