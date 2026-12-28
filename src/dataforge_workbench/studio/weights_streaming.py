"""O(1)-RAM sharded `.safetensors` checkpoint inspection and streaming weight surgery."""

from __future__ import annotations

import array
import base64
import contextlib
import importlib
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from dataforge_workbench.security.supply_chain import assert_model_artifact_safe

from .models import StudioError, atomic_write_text
from .steering import (
    _protected_unit,
    _restore_row_norm,
    orthogonalize_attention_heads,
    orthogonalize_subspace_matrix,
)
from .weights_codec import (
    _DTYPE_SIZES,
    _EDITABLE_FLOAT_DTYPES,
    _copy_file_atomic,
    _decode_float_slice,
    _encode_float_slice,
    _parse_safetensors_header,
    _parse_tensor_entries,
    _submodule_matches,
    _validate_scale,
    parse_tensor_location,
)

_STREAM_CHUNK_BYTES = 4 * 1024 * 1024
_DEFAULT_SURGERY_SUBMODULES = ("o_proj", "down_proj")
_NUMPY_BLOCK_BYTES = 32 * 1024 * 1024
_STDLIB_SCALE_CHUNK_BYTES = 256 * 1024
_LOCAL_NUMPY_MISSING_EXIT = 86

_LOCAL_NUMPY_STREAM_WORKER = r'''from __future__ import annotations

import base64
import contextlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit(86)

_DTYPE_SIZES = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}
_BLOCK_BYTES = 32 * 1024 * 1024
_STREAM_CHUNK = 4 * 1024 * 1024


def _decode_f32(raw: bytes, dtype: str, rows: int, cols: int):
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(rows, cols).astype(np.float32, copy=True)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(rows, cols).astype(np.float32)
    if dtype == "BF16":
        u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(rows, cols).copy()
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(rows, cols).astype(np.float32)
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def _encode_f32(matrix, dtype: str) -> bytes:
    arr = np.asarray(matrix, dtype=np.float32).ravel()
    if dtype == "F32":
        return arr.astype("<f4", copy=False).tobytes()
    if dtype == "F16":
        return np.clip(arr, -65504.0, 65504.0).astype("<f2").tobytes()
    if dtype == "BF16":
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
        if bool(nan_mask.any()):
            nan_u16 = (((u32 >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)).astype(np.uint16)
            u16 = np.where(nan_mask, nan_u16, u16)
        return u16.astype("<u2", copy=False).tobytes()
    if dtype == "F64":
        return arr.astype("<f8").tobytes()
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def _scale_chunk(raw: bytes, dtype: str, scale: float) -> bytes:
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        arr *= float(scale)
        return arr.astype("<f4", copy=False).tobytes()
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        arr *= float(scale)
        return _encode_f32(arr, "F16")
    if dtype == "BF16":
        arr = _decode_f32(raw, "BF16", 1, len(raw) // 2)
        arr *= float(scale)
        return _encode_f32(arr, "BF16")
    if dtype == "F64":
        arr = np.frombuffer(raw, dtype="<f8").astype(np.float64, copy=True)
        arr *= float(scale)
        return arr.astype("<f8", copy=False).tobytes()
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def _stream_ortho(f_in, f_out, offset: int, dtype: str, rows: int, cols: int, u, alpha: float) -> None:
    if rows <= 0 or cols <= 0:
        return
    row_bytes = cols * _DTYPE_SIZES[dtype]
    nbytes = rows * row_bytes
    block_rows = max(1, min(rows, _BLOCK_BYTES // max(1, cols * 4)))
    if block_rows >= rows:
        f_in.seek(offset)
        raw = f_in.read(nbytes)
        if len(raw) != nbytes:
            raise ValueError("Truncated tensor payload during streaming surgery")
        w = _decode_f32(raw, dtype, rows, cols)
        coeff = u @ w
        w -= float(alpha) * np.outer(u, coeff)
        f_out.write(_encode_f32(w, dtype))
        return

    coeff = np.zeros(cols, dtype=np.float32)
    f_in.seek(offset)
    for r0 in range(0, rows, block_rows):
        r1 = min(rows, r0 + block_rows)
        chunk_bytes = (r1 - r0) * row_bytes
        raw = f_in.read(chunk_bytes)
        if len(raw) != chunk_bytes:
            raise ValueError("Truncated tensor payload during streaming surgery")
        w_blk = _decode_f32(raw, dtype, r1 - r0, cols)
        coeff += u[r0:r1] @ w_blk

    f_in.seek(offset)
    for r0 in range(0, rows, block_rows):
        r1 = min(rows, r0 + block_rows)
        chunk_bytes = (r1 - r0) * row_bytes
        raw = f_in.read(chunk_bytes)
        if len(raw) != chunk_bytes:
            raise ValueError("Truncated tensor payload during streaming surgery")
        w_blk = _decode_f32(raw, dtype, r1 - r0, cols)
        w_blk -= float(alpha) * np.outer(u[r0:r1], coeff)
        f_out.write(_encode_f32(w_blk, dtype))


def _stream_scale(f_in, f_out, offset: int, nbytes: int, dtype: str, scale: float) -> None:
    if nbytes <= 0:
        return
    elem_size = _DTYPE_SIZES[dtype]
    chunk_bytes = max(elem_size, (_BLOCK_BYTES // elem_size) * elem_size)
    f_in.seek(offset)
    remaining = nbytes
    while remaining > 0:
        to_read = min(chunk_bytes, remaining)
        raw = f_in.read(to_read)
        if len(raw) != to_read:
            raise ValueError("Truncated tensor payload during streaming surgery")
        f_out.write(_scale_chunk(raw, dtype, scale))
        remaining -= len(raw)


def _apply_bias(raw: bytes | None, dtype: str, delta) -> bytes:
    if raw is None:
        return _encode_f32(delta, dtype)
    cur = _decode_f32(raw, dtype, 1, int(delta.size)).reshape(-1)
    cur += delta
    return _encode_f32(cur, dtype)


def main() -> None:
    plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    u = np.asarray(plan.get("unit_dir") or [], dtype=np.float32)
    delta = np.asarray(plan.get("delta_vec") or [], dtype=np.float32)
    alpha = float(plan.get("alpha", 1.0))
    layer_scale = float(plan.get("layer_scale", 1.0))

    results = []
    for task in plan["tasks"]:
        src_shard = Path(task["src_shard"])
        dst_shard = Path(task["dst_shard"])
        dst_shard.parent.mkdir(parents=True, exist_ok=True)
        data_start = int(task["data_start"])
        ops = task["ops"]
        op_layers = task["op_layers"]
        header_blob = base64.b64decode(task["header_b64"])

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{src_shard.name}.", suffix=".tmp", dir=str(dst_shard.parent))
        tmp_path = Path(tmp_name)
        task_peak = 0
        task_mod = 0
        task_synth = 0
        task_layers = set()
        try:
            with os.fdopen(tmp_fd, "wb") as f_out, src_shard.open("rb") as f_in:
                f_out.write(header_blob)
                f_in.seek(data_start)
                cur_pos = data_start
                for name, off0, off1 in task["entries"]:
                    target_pos = data_start + int(off0)
                    if target_pos != cur_pos:
                        f_in.seek(target_pos)
                        cur_pos = target_pos
                    nbytes = int(off1) - int(off0)
                    op_info = ops.get(name)
                    if op_info is None:
                        remaining = nbytes
                        while remaining > 0:
                            chunk = f_in.read(min(_STREAM_CHUNK, remaining))
                            if not chunk:
                                raise ValueError(f"Truncated tensor payload for {name}")
                            f_out.write(chunk)
                            cur_pos += len(chunk)
                            remaining -= len(chunk)
                        continue
                    task_peak = max(task_peak, nbytes)
                    op_kind, dim0, dim1, dtype = op_info
                    if op_kind == "orthogonalize":
                        _stream_ortho(f_in, f_out, target_pos, dtype, int(dim0), int(dim1), u, alpha)
                    elif op_kind == "bias_shift":
                        raw = f_in.read(nbytes)
                        if len(raw) != nbytes:
                            raise ValueError(f"Truncated tensor payload for {name}")
                        f_out.write(_apply_bias(raw, dtype, delta))
                    else:
                        _stream_scale(f_in, f_out, target_pos, nbytes, dtype, layer_scale)
                    cur_pos = target_pos + nbytes
                    task_mod += 1
                    lidx = op_layers.get(name)
                    if lidx is not None:
                        task_layers.add(int(lidx))

                for bias_name, bias_dtype, bias_len, lidx in task["synthetic_biases"]:
                    out_raw = _apply_bias(None, bias_dtype, delta)
                    task_peak = max(task_peak, len(out_raw))
                    f_out.write(out_raw)
                    task_synth += 1
                    task_mod += 1
                    if lidx is not None:
                        task_layers.add(int(lidx))
                    del bias_name, bias_len

            os.replace(tmp_path, dst_shard)
        except Exception:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise

        results.append(
            {
                "shard": task["shard_name"],
                "shard_index": int(task["shard_index"]),
                "bytes_written": int(dst_shard.stat().st_size),
                "peak_tensor_bytes": task_peak,
                "modified_tensors": task_mod,
                "synthesized_biases": task_synth,
                "modified_layers": sorted(task_layers),
            }
        )

    print(json.dumps({"shards": results}))


if __name__ == "__main__":
    main()
'''


def _try_import_numpy() -> Any | None:
    """Dynamically load numpy inside function scope when installed, keeping sidecar stdlib-pure."""
    try:
        if importlib.util.find_spec("numpy") is None:
            return None
        return importlib.import_module("numpy")
    except (ImportError, OSError, ValueError):
        return None


def _safe_shard_path(root: Path, raw_name: str) -> Path:
    clean = str(raw_name).replace("\\", "/").strip()
    if not clean or "\x00" in clean:
        raise StudioError("DF618", f"Invalid checkpoint shard filename: {raw_name!r}")
    rel = Path(clean)
    if rel.is_absolute() or ".." in rel.parts:
        raise StudioError("DF618", f"Unsafe checkpoint shard path: {raw_name!r}")
    resolved_root = root.resolve()
    resolved = (resolved_root / rel).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise StudioError("DF618", f"Checkpoint shard escapes source directory: {raw_name!r}")
    return resolved


def _resolve_checkpoint_layout(
    source_path: str | Path,
) -> tuple[Path, list[Path], bool, Path | None, dict[str, Any] | None]:
    """Return `(src_dir, shards, is_sharded, index_path, index_payload)` for file or directory."""
    src = Path(source_path)
    if not src.exists():
        raise StudioError("DF102", f"Checkpoint path not found: {src}")
    if src.is_file():
        if src.suffix.lower() != ".safetensors":
            raise StudioError("DF618", f"Expected .safetensors checkpoint file or folder: {src}")
        return src.parent, [src], False, None, None
    if not src.is_dir():
        raise StudioError("DF618", f"Unsupported checkpoint path: {src}")

    index_path = src / "model.safetensors.index.json"
    if not index_path.is_file():
        index_candidates = sorted(src.glob("*.safetensors.index.json"))
        if index_candidates:
            index_path = index_candidates[0]
    if index_path.is_file():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StudioError("DF618", f"Invalid checkpoint index JSON {index_path.name}: {exc}") from exc
        if not isinstance(index_data, dict) or not isinstance(index_data.get("weight_map"), dict):
            raise StudioError("DF618", f"Checkpoint index missing weight_map: {index_path.name}")
        shards: list[Path] = []
        seen: set[Path] = set()
        for raw_shard in index_data["weight_map"].values():
            shard_p = _safe_shard_path(src, str(raw_shard))
            if shard_p not in seen:
                if not shard_p.is_file():
                    raise StudioError("DF102", f"Missing checkpoint shard referenced by index: {shard_p}")
                seen.add(shard_p)
                shards.append(shard_p)
        if not shards:
            raise StudioError("DF618", f"Checkpoint index has empty weight_map: {index_path.name}")
        return src, shards, True, index_path, index_data

    single = src / "model.safetensors"
    if single.is_file():
        return src, [single], False, None, None

    shards = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors")
    if not shards:
        raise StudioError("DF102", f"No .safetensors files found in checkpoint folder: {src}")
    return src, shards, len(shards) > 1, None, None


def inspect_checkpoint_directory(path: str | Path) -> dict[str, Any]:
    """Header-only inspection of a sharded or single-file `.safetensors` checkpoint (O(1) RAM)."""
    src_dir, shards, is_sharded, index_path, _index_data = _resolve_checkpoint_layout(path)
    scan_report = assert_model_artifact_safe(src_dir)
    target = Path(path)

    dtype_counts: dict[str, int] = defaultdict(int)
    layer_indices_seen: set[int] = set()
    targetable_submodules: set[str] = set()
    hidden_sizes: set[int] = set()
    total_tensors = 0
    total_params = 0
    total_bytes = 0
    max_tensor_bytes = 0
    shards_summary: list[dict[str, Any]] = []

    for shard_path in shards:
        shard_size = shard_path.stat().st_size
        total_bytes += int(shard_size)
        with shard_path.open("rb") as handle:
            header, _data_start = _parse_safetensors_header(handle, total_bytes=shard_size)
        entries = _parse_tensor_entries(header)
        shard_layers: set[int] = set()
        for _orig_idx, name, entry, off0, off1 in entries:
            total_tensors += 1
            dtype = str(entry.get("dtype") or "UNKNOWN")
            dtype_counts[dtype] += 1
            shape = entry.get("shape") or []
            numel = 1
            for dim in shape:
                numel *= int(dim)
            total_params += numel
            nbytes = off1 - off0
            max_tensor_bytes = max(max_tensor_bytes, nbytes)
            _group, layer_idx, _lkey, submodule, lora_side = parse_tensor_location(name)
            if layer_idx is not None:
                layer_indices_seen.add(layer_idx)
                shard_layers.add(layer_idx)
                targetable_submodules.add(submodule)
                leaf = submodule.rsplit(".", 1)[-1]
                if lora_side == "weight" and len(shape) == 2 and leaf in {"o_proj", "down_proj", "out_proj"}:
                    hidden_sizes.add(int(shape[0]))
        shards_summary.append(
            {
                "name": shard_path.name,
                "bytes": int(shard_size),
                "tensor_count": len(entries),
                "layers": sorted(shard_layers),
            }
        )

    sorted_layers = sorted(layer_indices_seen)
    return {
        "source_path": str(target),
        "checkpoint_dir": str(src_dir),
        "is_sharded": is_sharded,
        "index_file": index_path.name if index_path is not None else None,
        "shard_count": len(shards),
        "shards": shards_summary,
        "total_tensors": total_tensors,
        "total_params": total_params,
        "total_bytes": total_bytes,
        "dtype_counts": dict(dtype_counts),
        "layer_indices": sorted_layers,
        "layer_count": len(sorted_layers),
        "targetable_submodules": sorted(targetable_submodules),
        "hidden_sizes": sorted(hidden_sizes),
        "estimated_peak_ram_bytes": max(4096, max_tensor_bytes * 2),
        "security_scan": scan_report,
    }


def _decode_row_major_f32(raw: bytes, dtype: str, rows: int, cols: int, np_mod: Any | None) -> Any:
    if np_mod is not None:
        if dtype == "F32":
            return np_mod.frombuffer(raw, dtype="<f4").reshape(rows, cols).astype(np_mod.float32, copy=True)
        if dtype == "F16":
            return np_mod.frombuffer(raw, dtype="<f2").reshape(rows, cols).astype(np_mod.float32)
        if dtype == "BF16":
            u32 = np_mod.frombuffer(raw, dtype="<u2").astype(np_mod.uint32) << np_mod.uint32(16)
            return u32.view(np_mod.float32).reshape(rows, cols).copy()
        if dtype == "F64":
            return np_mod.frombuffer(raw, dtype="<f8").reshape(rows, cols).astype(np_mod.float32)
    return _decode_float_slice(raw, dtype)


def _encode_row_major_f32(matrix: Any, dtype: str, np_mod: Any | None) -> bytes:
    if np_mod is not None:
        arr = np_mod.asarray(matrix, dtype=np_mod.float32).ravel()
        if dtype == "F32":
            return arr.astype("<f4", copy=False).tobytes()
        if dtype == "F16":
            clamped = np_mod.clip(arr, -65504.0, 65504.0)
            return clamped.astype("<f2").tobytes()
        if dtype == "BF16":
            u32 = np_mod.ascontiguousarray(arr, dtype=np_mod.float32).view(np_mod.uint32)
            rounding_bias = np_mod.uint32(0x7FFF) + ((u32 >> np_mod.uint32(16)) & np_mod.uint32(1))
            nan_mask = (u32 & np_mod.uint32(0x7FFFFFFF)) > np_mod.uint32(0x7F800000)
            u16 = ((u32 + rounding_bias) >> np_mod.uint32(16)).astype(np_mod.uint16)
            if bool(nan_mask.any()):
                nan_u16 = (((u32 >> np_mod.uint32(16)) | np_mod.uint32(0x0040)) & np_mod.uint32(0xFFFF)).astype(
                    np_mod.uint16
                )
                u16 = np_mod.where(nan_mask, nan_u16, u16)
            return u16.astype("<u2", copy=False).tobytes()
        if dtype == "F64":
            return arr.astype("<f8").tobytes()
    return _encode_float_slice(matrix, dtype)


def _resolve_external_numpy_python(numpy_python: str | None) -> str | None:
    raw = str(numpy_python or "").strip()
    if not raw or "\x00" in raw:
        return None
    cand = Path(raw).expanduser()
    if not cand.is_file():
        found = shutil.which(raw)
        if not found:
            return None
        cand = Path(found)
    cand_preserved = cand.parent.resolve() / cand.name
    cur_exe = Path(sys.executable)
    cur_preserved = cur_exe.parent.resolve() / cur_exe.name
    if cand_preserved == cur_preserved:
        return None
    return str(cand_preserved)


def _run_local_numpy_shard_worker(
    numpy_python: str,
    *,
    unit_dir: list[float],
    delta_vec: list[float],
    alpha: float,
    layer_scale: float,
    tasks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory(prefix="df_stream_np_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        worker_py = tmp_root / "worker.py"
        plan_json = tmp_root / "plan.json"
        worker_py.write_text(_LOCAL_NUMPY_STREAM_WORKER, encoding="utf-8")
        plan_json.write_text(
            json.dumps(
                {
                    "unit_dir": unit_dir,
                    "delta_vec": delta_vec,
                    "alpha": alpha,
                    "layer_scale": layer_scale,
                    "tasks": tasks,
                }
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [numpy_python, "-u", str(worker_py), str(plan_json)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3600,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    if proc.returncode == _LOCAL_NUMPY_MISSING_EXIT:
        return None
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-320:]
        raise StudioError("DF620", f"Local NumPy streaming worker failed (exit {proc.returncode}): {err_tail}")
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    if not lines:
        return None
    try:
        parsed = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise StudioError("DF620", f"Invalid output from NumPy streaming worker: {exc}") from exc
    return parsed if isinstance(parsed, dict) and isinstance(parsed.get("shards"), list) else None


def _apply_orthogonalize_tensor(
    raw: bytes,
    *,
    dtype: str,
    rows: int,
    cols: int,
    unit_direction: Sequence[float],
    alpha: float,
    np_mod: Any | None,
) -> bytes:
    if np_mod is not None:
        w = _decode_row_major_f32(raw, dtype, rows, cols, np_mod)
        u = np_mod.asarray(unit_direction, dtype=np_mod.float32)
        coeff = u @ w
        w -= float(alpha) * np_mod.outer(u, coeff)
        return _encode_row_major_f32(w, dtype, np_mod)

    elem_size = _DTYPE_SIZES[dtype]
    row_bytes = cols * elem_size
    mv = memoryview(raw)
    dots = array.array("d", [0.0]) * cols
    for r in range(rows):
        ur = float(unit_direction[r])
        if ur == 0.0:
            continue
        start = r * row_bytes
        row_vals = _decode_float_slice(mv[start : start + row_bytes], dtype)
        for c in range(cols):
            dots[c] += ur * row_vals[c]

    out_chunks: list[bytes] = []
    for r in range(rows):
        start = r * row_bytes
        row_view = mv[start : start + row_bytes]
        scale_r = float(alpha) * float(unit_direction[r])
        if scale_r == 0.0:
            out_chunks.append(bytes(row_view))
        else:
            row_vals = _decode_float_slice(row_view, dtype)
            out_chunks.append(
                _encode_float_slice([row_vals[c] - scale_r * dots[c] for c in range(cols)], dtype)
            )
    return b"".join(out_chunks)


def _stream_orthogonalize_tensor(
    f_in: BinaryIO,
    f_out: BinaryIO,
    *,
    tensor_offset: int,
    dtype: str,
    rows: int,
    cols: int,
    unit_direction: Sequence[float],
    alpha: float,
    np_mod: Any | None,
    preserve_norm: bool = False,
) -> None:
    if rows <= 0 or cols <= 0:
        return
    elem_size = _DTYPE_SIZES[dtype]
    row_bytes = cols * elem_size
    nbytes = rows * row_bytes

    if np_mod is not None and not preserve_norm:
        u = np_mod.asarray(unit_direction, dtype=np_mod.float32)
        block_rows = max(1, min(rows, _NUMPY_BLOCK_BYTES // max(1, cols * 4)))
        if block_rows >= rows:
            f_in.seek(tensor_offset)
            raw = f_in.read(nbytes)
            if len(raw) != nbytes:
                raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
            f_out.write(
                _apply_orthogonalize_tensor(
                    raw,
                    dtype=dtype,
                    rows=rows,
                    cols=cols,
                    unit_direction=unit_direction,
                    alpha=alpha,
                    np_mod=np_mod,
                )
            )
            return

        coeff = np_mod.zeros(cols, dtype=np_mod.float32)
        f_in.seek(tensor_offset)
        for r0 in range(0, rows, block_rows):
            r1 = min(rows, r0 + block_rows)
            chunk_nbytes = (r1 - r0) * row_bytes
            chunk = f_in.read(chunk_nbytes)
            if len(chunk) != chunk_nbytes:
                raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
            w_blk = _decode_row_major_f32(chunk, dtype, r1 - r0, cols, np_mod)
            coeff += u[r0:r1] @ w_blk

        f_in.seek(tensor_offset)
        for r0 in range(0, rows, block_rows):
            r1 = min(rows, r0 + block_rows)
            chunk_nbytes = (r1 - r0) * row_bytes
            chunk = f_in.read(chunk_nbytes)
            if len(chunk) != chunk_nbytes:
                raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
            w_blk = _decode_row_major_f32(chunk, dtype, r1 - r0, cols, np_mod)
            w_blk -= float(alpha) * np_mod.outer(u[r0:r1], coeff)
            f_out.write(_encode_row_major_f32(w_blk, dtype, np_mod))
        return

    dots = array.array("d", [0.0]) * cols
    f_in.seek(tensor_offset)
    for r in range(rows):
        row_raw = f_in.read(row_bytes)
        if len(row_raw) != row_bytes:
            raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
        ur = float(unit_direction[r])
        if ur == 0.0:
            continue
        row_vals = _decode_float_slice(row_raw, dtype)
        for c in range(cols):
            dots[c] += ur * row_vals[c]

    f_in.seek(tensor_offset)
    for r in range(rows):
        row_raw = f_in.read(row_bytes)
        if len(row_raw) != row_bytes:
            raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
        scale_r = float(alpha) * float(unit_direction[r])
        if scale_r == 0.0:
            f_out.write(row_raw)
        else:
            row_vals = _decode_float_slice(row_raw, dtype)
            updated = [row_vals[c] - scale_r * dots[c] for c in range(cols)]
            if preserve_norm:
                updated = _restore_row_norm(row_vals, updated)
            f_out.write(_encode_float_slice(updated, dtype))


def _stream_scale_tensor(
    f_in: BinaryIO,
    f_out: BinaryIO,
    *,
    tensor_offset: int,
    nbytes: int,
    dtype: str,
    scale: float,
    np_mod: Any | None,
) -> None:
    if nbytes <= 0:
        return
    elem_size = _DTYPE_SIZES[dtype]
    budget = _NUMPY_BLOCK_BYTES if np_mod is not None else _STDLIB_SCALE_CHUNK_BYTES
    chunk_bytes = max(elem_size, (budget // elem_size) * elem_size)
    f_in.seek(tensor_offset)
    remaining = nbytes
    while remaining > 0:
        to_read = min(chunk_bytes, remaining)
        chunk = f_in.read(to_read)
        if len(chunk) != to_read:
            raise StudioError("DF618", "Truncated tensor payload during streaming surgery")
        f_out.write(_apply_scale_tensor(chunk, dtype=dtype, scale=scale, np_mod=np_mod))
        remaining -= len(chunk)


def _apply_bias_shift_tensor(
    raw: bytes | None,
    *,
    dtype: str,
    delta_vec: Sequence[float],
    np_mod: Any | None,
) -> bytes:
    if np_mod is not None:
        delta = np_mod.asarray(delta_vec, dtype=np_mod.float32)
        if raw is None:
            return _encode_row_major_f32(delta, dtype, np_mod)
        cur = _decode_row_major_f32(raw, dtype, 1, len(delta_vec), np_mod).reshape(-1)
        cur += delta
        return _encode_row_major_f32(cur, dtype, np_mod)

    if raw is None:
        return _encode_float_slice(delta_vec, dtype)
    vals = _decode_float_slice(raw, dtype)
    return _encode_float_slice([v + d for v, d in zip(vals, delta_vec, strict=True)], dtype)


def _apply_scale_tensor(raw: bytes, *, dtype: str, scale: float, np_mod: Any | None) -> bytes:
    if np_mod is not None:
        if dtype == "F32":
            arr = np_mod.frombuffer(raw, dtype="<f4").astype(np_mod.float32, copy=True)
            arr *= float(scale)
            return arr.astype("<f4", copy=False).tobytes()
        if dtype == "F16":
            arr = np_mod.frombuffer(raw, dtype="<f2").astype(np_mod.float32)
            arr *= float(scale)
            return _encode_row_major_f32(arr, "F16", np_mod)
        if dtype == "BF16":
            arr = _decode_row_major_f32(raw, "BF16", 1, len(raw) // 2, np_mod)
            arr *= float(scale)
            return _encode_row_major_f32(arr, "BF16", np_mod)
        if dtype == "F64":
            arr = np_mod.frombuffer(raw, dtype="<f8").astype(np_mod.float64, copy=True)
            arr *= float(scale)
            return arr.astype("<f8", copy=False).tobytes()
    vals = _decode_float_slice(raw, dtype)
    return _encode_float_slice([v * scale for v in vals], dtype)


def _project_tensor(f_in, f_out, rows, cols, dtype, nbytes, unit, heads, directions, alpha, preserve):
    stride = cols * _DTYPE_SIZES[dtype]
    if nbytes != rows * stride:
        raise StudioError("DF618", "Invalid projection tensor size")
    matrix = []
    for _ in range(rows):
        raw = f_in.read(stride)
        if len(raw) != stride:
            raise StudioError("DF618", "Truncated projection tensor")
        matrix.append(_decode_float_slice(raw, dtype))
    if heads is not None:
        edited = orthogonalize_attention_heads(
            matrix, unit, **heads, strength=alpha, preserve_norm=preserve,
        )
    else:
        edited = orthogonalize_subspace_matrix(
            matrix, directions, strength=alpha, preserve_norm=preserve,
        )
    for row in edited:
        f_out.write(_encode_float_slice(row, dtype))


def stream_bake_checkpoint_weights(
    *,
    source_path: str | Path,
    output_dir: str | Path,
    mode: str = "orthogonalize",
    direction: Sequence[float] | None = None,
    alpha: float = 1.0,
    preserve_norm: bool = False,
    protect_direction: Sequence[float] | None = None,
    head_surgery: Mapping[str, Any] | None = None,
    subspace_directions: Sequence[Sequence[float]] | None = None,
    layer_indices: Sequence[int] | None = None,
    target_submodules: Sequence[str] = _DEFAULT_SURGERY_SUBMODULES,
    layer_scale: float = 1.0,
    create_missing_bias: bool = True,
    numpy_python: str | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    _numpy_importer: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Stream-modify sharded or single `.safetensors` checkpoints with O(1 tensor) peak RAM."""
    clean_mode = str(mode or "").strip().lower()
    if clean_mode not in {"orthogonalize", "bias_shift", "layer_scale"}:
        raise StudioError("DF618", "Streaming weight surgery mode must be orthogonalize, bias_shift, or layer_scale")

    structured = head_surgery is not None or subspace_directions is not None
    if structured and clean_mode != "orthogonalize":
        raise StudioError("DF618", "Head and subspace surgery require orthogonalize mode")
    if head_surgery is not None:
        if not isinstance(head_surgery, Mapping) or "num_heads" not in head_surgery or (
            set(head_surgery) - {"num_heads", "target_heads", "protected_heads"}
        ):
            raise StudioError("DF618", "Invalid head_surgery options")
        head_surgery = dict(head_surgery)
        for key in ("target_heads", "protected_heads"):
            if key not in head_surgery or (key == "target_heads" and head_surgery[key] is None):
                continue
            if not isinstance(head_surgery[key], (list, tuple)):
                raise StudioError("DF618", f"Invalid {key}")
            head_surgery[key] = list(head_surgery[key])
    if subspace_directions is not None:
        if head_surgery is not None or direction is not None or protect_direction is not None:
            raise StudioError("DF618", "Use subspace_directions alone for subspace surgery")
        if not subspace_directions or not subspace_directions[0]:
            raise StudioError("DF618", "Expected nonempty subspace directions")
        for vector in subspace_directions:
            if (len(vector) != len(subspace_directions[0])
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector)
                    or not math.hypot(*vector)):
                raise StudioError("DF618", "Expected matching finite nonzero subspace directions")

    if clean_mode != "orthogonalize" and (preserve_norm or protect_direction is not None):
        raise StudioError("DF618", "Direction protection and norm preservation require orthogonalize mode")
    if isinstance(alpha, bool):
        raise StudioError("DF618", "alpha must be finite numeric")
    try:
        alpha_val = float(alpha)
    except (TypeError, ValueError) as exc:
        raise StudioError("DF618", f"Invalid alpha: {alpha!r}") from exc
    if not math.isfinite(alpha_val):
        raise StudioError("DF618", "alpha must be finite")
    if clean_mode == "orthogonalize" and not (0.0 <= alpha_val <= 2.0):
        raise StudioError("DF618", "alpha for orthogonalize must be within [0.0, 2.0]")
    if clean_mode == "bias_shift" and not (-10.0 <= alpha_val <= 10.0):
        raise StudioError("DF618", "alpha for bias_shift must be within [-10.0, 10.0]")

    scale_val = _validate_scale(layer_scale, "layer_scale")

    unit_dir: list[float] = []
    delta_vec: list[float] = []
    if clean_mode in {"orthogonalize", "bias_shift"} and subspace_directions is None:
        if not direction or isinstance(direction, (str, bytes)):
            raise StudioError("DF618", f"{clean_mode} mode requires a dense non-empty steering direction vector")
        raw_dir: list[float] = []
        for item in direction:
            if isinstance(item, bool):
                raise StudioError("DF618", "direction contains non-numeric values")
            try:
                val = float(item)
            except (TypeError, ValueError) as exc:
                raise StudioError("DF618", f"direction contains non-numeric values: {exc}") from None
            if not math.isfinite(val):
                raise StudioError("DF618", "direction contains non-finite values")
            raw_dir.append(val)
        norm = math.sqrt(sum(v * v for v in raw_dir))
        if norm <= 1e-12:
            raise StudioError("DF618", "direction vector norm must be non-zero")
        unit_dir = [v / norm for v in raw_dir]
        if protect_direction is not None:
            unit_dir = _protected_unit(unit_dir, protect_direction)
        delta_vec = [alpha_val * v for v in raw_dir]

    target_layers: frozenset[int] | None = None
    if layer_indices is not None:
        cleaned_layers: list[int] = []
        for item in layer_indices:
            if isinstance(item, bool):
                raise StudioError("DF618", "layer_indices must contain non-negative integers")
            try:
                idx = int(item)
            except (TypeError, ValueError) as exc:
                raise StudioError("DF618", f"Invalid layer index {item!r}: {exc}") from None
            if idx < 0:
                raise StudioError("DF618", "layer_indices must contain non-negative integers")
            cleaned_layers.append(idx)
        if cleaned_layers:
            target_layers = frozenset(cleaned_layers)

    sub_set = frozenset(str(s).strip() for s in target_submodules if str(s).strip())
    src_obj = Path(source_path)
    src_dir, shards, is_sharded, index_path, index_data = _resolve_checkpoint_layout(src_obj)
    assert_model_artifact_safe(src_dir)
    out_dir = Path(output_dir)

    src_resolved = src_obj.resolve()
    src_dir_resolved = src_dir.resolve()
    out_resolved = out_dir.resolve()
    if src_resolved.is_dir():
        if out_resolved == src_dir_resolved or out_resolved.is_relative_to(src_dir_resolved):
            raise StudioError("DF618", "Refusing in-place or nested checkpoint overwrite; pick a distinct output_dir")
    elif out_resolved == src_dir_resolved:
        raise StudioError("DF618", "Refusing in-place overwrite inside source checkpoint directory")

    out_dir.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        if (out_resolved / shard.name).resolve() == shard.resolve():
            raise StudioError("DF618", f"Refusing in-place overwrite of shard {shard.name}")

    # Pass 1 (header-only): collect global tensor names + parsed shard headers so missing biases are known safely.
    shard_headers: list[tuple[Path, dict[str, Any], int, list[tuple[int, str, dict[str, Any], int, int]]]] = []
    all_tensor_names: set[str] = set()
    for shard in shards:
        shard_size = shard.stat().st_size
        with shard.open("rb") as handle:
            hdr, data_start = _parse_safetensors_header(handle, total_bytes=shard_size)
        entries = _parse_tensor_entries(hdr)
        shard_headers.append((shard, hdr, data_start, entries))
        for _orig_idx, name, *_rest in entries:
            all_tensor_names.add(name)

    output_rows = len(subspace_directions[0]) if subspace_directions is not None else len(unit_dir)
    edited_tensors: list[str] = []
    # The optional NumPy workers do not implement structured projections.
    np_mod = None if preserve_norm or structured else (_numpy_importer or _try_import_numpy)()
    modified_tensors = 0
    synthesized_biases = 0
    skipped_shape_mismatches = 0
    modified_layers_set: set[int] = set()
    modified_shards = 0
    copied_untouched_shards = 0
    peak_tensor_bytes = 0
    bytes_written = 0
    new_weight_map: dict[str, str] = {}
    new_total_size = 0

    surgery_meta = {
        "mode": clean_mode,
        **({"head_surgery": head_surgery} if head_surgery is not None else {}),
        **({"subspace_direction_count": len(subspace_directions)} if subspace_directions is not None else {}),
        "alpha": alpha_val,
        **({"preserve_norm": True} if preserve_norm else {}),
        **({"direction_protected": True} if protect_direction is not None else {}),
        "layer_scale": scale_val,
        "layer_indices": sorted(target_layers) if target_layers is not None else "all",
        "target_submodules": sorted(sub_set),
    }

    modified_plans: list[tuple[int, Path, Path, bytes, int, list[tuple[int, str, dict[str, Any], int, int]], dict[str, tuple[str, int, int, str]], dict[str, int], list[tuple[str, str, int, int | None]]]] = []

    for shard_idx, (shard, hdr, data_start, entries) in enumerate(shard_headers):
        dst_shard = out_dir / shard.name
        ordered_entries = sorted(entries, key=lambda item: (item[3], item[0]))

        # Plan exact operations and any newly synthesized biases in this shard before streaming.
        ops: dict[str, tuple[str, int, int, str]] = {}
        op_layers: dict[str, int] = {}
        synthetic_biases: list[tuple[str, str, int, int | None]] = []
        for _orig_idx, name, entry, off0, off1 in ordered_entries:
            dtype = str(entry.get("dtype") or "")
            shape = [int(d) for d in (entry.get("shape") or [])]
            _group, layer_idx, _lkey, submodule, lora_side = parse_tensor_location(name)
            if layer_idx is None:
                continue
            if target_layers is not None and layer_idx not in target_layers:
                continue
            if not _submodule_matches(submodule, sub_set):
                continue
            if dtype not in _EDITABLE_FLOAT_DTYPES:
                continue

            if clean_mode == "orthogonalize":
                if lora_side == "weight" and len(shape) == 2:
                    if head_surgery is not None and submodule.split(".")[-1] != "o_proj":
                        continue
                    if shape[0] == output_rows:
                        ops[name] = ("orthogonalize", shape[0], shape[1], dtype)
                        op_layers[name] = layer_idx
                    else:
                        skipped_shape_mismatches += 1
            elif clean_mode == "bias_shift":
                if lora_side == "bias" and len(shape) == 1:
                    if shape[0] == len(delta_vec):
                        ops[name] = ("bias_shift", shape[0], 1, dtype)
                        op_layers[name] = layer_idx
                    else:
                        skipped_shape_mismatches += 1
                elif (
                    create_missing_bias
                    and lora_side == "weight"
                    and len(shape) == 2
                    and name.endswith(".weight")
                ):
                    if shape[0] == len(delta_vec):
                        bias_name = name[: -len(".weight")] + ".bias"
                        if bias_name not in all_tensor_names:
                            all_tensor_names.add(bias_name)
                            synthetic_biases.append((bias_name, dtype, shape[0], layer_idx))
                    else:
                        skipped_shape_mismatches += 1
            elif clean_mode == "layer_scale":
                ops[name] = ("layer_scale", len(shape), 0, dtype)
                op_layers[name] = layer_idx

        if not ops and not synthetic_biases:
            _copy_file_atomic(shard, dst_shard)
            copied_untouched_shards += 1
            shard_out_bytes = dst_shard.stat().st_size
            bytes_written += shard_out_bytes
            new_total_size += shard_out_bytes
            for _orig_idx, name, *_rest in entries:
                new_weight_map[name] = shard.name
            if on_progress is not None:
                on_progress(
                    {
                        "shard": shard.name,
                        "shard_index": shard_idx + 1,
                        "shard_count": len(shard_headers),
                        "action": "copied_untouched",
                    }
                )
            continue

        edited_tensors.extend(ops)
        edited_tensors.extend(item[0] for item in synthetic_biases)
        # Build complete new header upfront so tensor payloads stream straight to temp file in 1 pass.
        new_header: dict[str, Any] = {}
        old_meta = hdr.get("__metadata__")
        meta_copy: dict[str, str] = (
            {str(k): str(v) for k, v in old_meta.items()} if isinstance(old_meta, dict) else {}
        )
        meta_copy["dataforge_weight_surgery"] = json.dumps(surgery_meta, ensure_ascii=False)
        new_header["__metadata__"] = meta_copy

        cursor = 0
        for _orig_idx, name, entry, off0, off1 in ordered_entries:
            nbytes = off1 - off0
            new_header[name] = {
                "dtype": str(entry.get("dtype") or ""),
                "shape": list(entry.get("shape") or []),
                "data_offsets": [cursor, cursor + nbytes],
            }
            new_weight_map[name] = shard.name
            cursor += nbytes
        for bias_name, bias_dtype, bias_len, _lidx in synthetic_biases:
            nbytes = bias_len * _DTYPE_SIZES[bias_dtype]
            new_header[bias_name] = {
                "dtype": bias_dtype,
                "shape": [bias_len],
                "data_offsets": [cursor, cursor + nbytes],
            }
            new_weight_map[bias_name] = shard.name
            cursor += nbytes

        header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(header_bytes) % 8)) % 8
        header_bytes += b" " * pad
        header_blob = struct.pack("<Q", len(header_bytes)) + header_bytes
        modified_plans.append(
            (shard_idx, shard, dst_shard, header_blob, data_start, ordered_entries, ops, op_layers, synthetic_biases)
        )

    executed_with_local_python = False
    used_numpy_fastpath = bool(np_mod is not None)
    worker_report: dict[str, Any] | None = None
    if modified_plans and np_mod is None and not preserve_norm and not structured:
        ext_numpy_py = _resolve_external_numpy_python(numpy_python)
        if ext_numpy_py is not None:
            worker_tasks = [
                {
                    "src_shard": str(shard),
                    "dst_shard": str(dst_shard),
                    "shard_name": shard.name,
                    "shard_index": shard_idx + 1,
                    "data_start": data_start,
                    "header_b64": base64.b64encode(header_blob).decode("ascii"),
                    "entries": [[name, off0, off1] for _oi, name, _entry, off0, off1 in ordered_entries],
                    "ops": {k: list(v) for k, v in ops.items()},
                    "op_layers": op_layers,
                    "synthetic_biases": [[b_name, b_dtype, b_len, lidx] for b_name, b_dtype, b_len, lidx in synthetic_biases],
                }
                for shard_idx, shard, dst_shard, header_blob, data_start, ordered_entries, ops, op_layers, synthetic_biases in modified_plans
            ]
            worker_report = _run_local_numpy_shard_worker(
                ext_numpy_py,
                unit_dir=unit_dir,
                delta_vec=delta_vec,
                alpha=alpha_val,
                layer_scale=scale_val,
                tasks=worker_tasks,
            )

    if worker_report is not None:
        executed_with_local_python = True
        used_numpy_fastpath = True
        for item in worker_report["shards"]:
            modified_shards += 1
            shard_out_bytes = int(item["bytes_written"])
            bytes_written += shard_out_bytes
            new_total_size += shard_out_bytes
            peak_tensor_bytes = max(peak_tensor_bytes, int(item["peak_tensor_bytes"]))
            modified_tensors += int(item["modified_tensors"])
            synthesized_biases += int(item["synthesized_biases"])
            for lidx in item.get("modified_layers") or ():
                modified_layers_set.add(int(lidx))
            if on_progress is not None:
                on_progress(
                    {
                        "shard": item["shard"],
                        "shard_index": int(item["shard_index"]),
                        "shard_count": len(shard_headers),
                        "action": "stream_modified",
                    }
                )
    else:
        for shard_idx, shard, dst_shard, header_blob, data_start, ordered_entries, ops, op_layers, synthetic_biases in modified_plans:
            tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{shard.name}.", suffix=".tmp", dir=str(out_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(tmp_fd, "wb") as f_out, shard.open("rb") as f_in:
                    f_out.write(header_blob)
                    f_in.seek(data_start)
                    cur_pos = data_start
                    for _orig_idx, name, _entry, off0, off1 in ordered_entries:
                        target_pos = data_start + off0
                        if target_pos != cur_pos:
                            f_in.seek(target_pos)
                            cur_pos = target_pos
                        nbytes = off1 - off0
                        op_info = ops.get(name)
                        if op_info is None:
                            remaining = nbytes
                            while remaining > 0:
                                chunk = f_in.read(min(_STREAM_CHUNK_BYTES, remaining))
                                if not chunk:
                                    raise StudioError("DF618", f"Truncated tensor payload for {name}")
                                f_out.write(chunk)
                                cur_pos += len(chunk)
                                remaining -= len(chunk)
                            continue

                        peak_tensor_bytes = max(peak_tensor_bytes, nbytes)
                        op_kind, dim0, dim1, dtype = op_info
                        if structured:
                            _project_tensor(
                                f_in, f_out, dim0, dim1, dtype, nbytes, unit_dir,
                                head_surgery, subspace_directions, alpha_val, preserve_norm,
                            )
                        elif op_kind == "orthogonalize":
                            _stream_orthogonalize_tensor(
                                f_in,
                                f_out,
                                tensor_offset=target_pos,
                                dtype=dtype,
                                rows=dim0,
                                cols=dim1,
                                unit_direction=unit_dir,
                                preserve_norm=preserve_norm,
                                alpha=alpha_val,
                                np_mod=np_mod,
                            )
                        elif op_kind == "bias_shift":
                            raw = f_in.read(nbytes)
                            if len(raw) != nbytes:
                                raise StudioError("DF618", f"Truncated tensor payload for {name}")
                            f_out.write(
                                _apply_bias_shift_tensor(
                                    raw,
                                    dtype=dtype,
                                    delta_vec=delta_vec,
                                    np_mod=np_mod,
                                )
                            )
                        else:
                            _stream_scale_tensor(
                                f_in,
                                f_out,
                                tensor_offset=target_pos,
                                nbytes=nbytes,
                                dtype=dtype,
                                scale=scale_val,
                                np_mod=np_mod,
                            )
                        cur_pos = target_pos + nbytes
                        modified_tensors += 1
                        lidx = op_layers.get(name)
                        if lidx is not None:
                            modified_layers_set.add(lidx)

                    for bias_name, bias_dtype, bias_len, lidx in synthetic_biases:
                        out_raw = _apply_bias_shift_tensor(
                            None,
                            dtype=bias_dtype,
                            delta_vec=delta_vec,
                            np_mod=np_mod,
                        )
                        peak_tensor_bytes = max(peak_tensor_bytes, len(out_raw))
                        f_out.write(out_raw)
                        synthesized_biases += 1
                        modified_tensors += 1
                        if lidx is not None:
                            modified_layers_set.add(lidx)
                        del bias_name, bias_len

                os.replace(tmp_path, dst_shard)
            except Exception:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
                raise

            modified_shards += 1
            shard_out_bytes = dst_shard.stat().st_size
            bytes_written += shard_out_bytes
            new_total_size += shard_out_bytes
            if on_progress is not None:
                on_progress(
                    {
                        "shard": shard.name,
                        "shard_index": shard_idx + 1,
                        "shard_count": len(shard_headers),
                        "action": "stream_modified",
                    }
                )

    # Copy companion metadata files (config.json, tokenizer*, etc.) cleanly.
    if src_obj.is_dir():
        for entry_p in sorted(src_dir.iterdir()):
            if not entry_p.is_file() or entry_p.is_symlink():
                continue
            if entry_p.suffix.lower() == ".safetensors" or entry_p.name.endswith(".safetensors.index.json"):
                continue
            if entry_p.name == "dataforge_weight_surgery_manifest.json":
                continue
            _copy_file_atomic(entry_p, out_dir / entry_p.name)

    if is_sharded:
        out_index_name = index_path.name if index_path is not None else "model.safetensors.index.json"
        out_index: dict[str, Any] = dict(index_data) if isinstance(index_data, dict) else {}
        out_meta = dict(out_index.get("metadata") or {})
        out_meta["total_size"] = new_total_size
        out_index["metadata"] = out_meta
        out_index["weight_map"] = new_weight_map
        atomic_write_text(
            out_dir / out_index_name,
            json.dumps(out_index, indent=2, ensure_ascii=False) + "\n",
        )

    model_type = ""
    cfg_json = src_dir / "config.json"
    if cfg_json.is_file() and not cfg_json.is_symlink():
        with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            cfg_obj = json.loads(cfg_json.read_text(encoding="utf-8"))
            if isinstance(cfg_obj, Mapping):
                model_type = str(cfg_obj.get("model_type") or "").strip()

    bias_reload_supported = synthesized_biases == 0
    warnings: list[str] = []
    if synthesized_biases > 0:
        warnings.append(
            f"Synthesized {synthesized_biases} new .bias tensor(s) (model_type={model_type or 'unknown'}) "
            "that did not exist in the source checkpoint. Architectures without declared bias parameters "
            "(e.g. Qwen2/Qwen2.5/Qwen3/Mistral MLP/o_proj) ignore newly added .bias tensors as unexpected_keys "
            "when reloaded via transformers.AutoModelForCausalLM.from_pretrained(). "
            "Use mode='orthogonalize' for guaranteed reload persistence."
        )

    tbw_pct = round((bytes_written / float(600 * (1024**4))) * 100.0, 6)
    result = {
        "source_path": str(src_obj),
        "output_dir": str(out_dir),
        "mode": clean_mode,
        "alpha": alpha_val,
        **({"preserve_norm": True} if preserve_norm else {}),
        **({"direction_protected": True} if protect_direction is not None else {}),
        "layer_scale": scale_val,
        "is_sharded": is_sharded,
        "shard_count": len(shards),
        "modified_shards": modified_shards,
        "copied_untouched_shards": copied_untouched_shards,
        "modified_tensors": modified_tensors,
        "edited_tensors": edited_tensors,
        "surgery_receipt": {**surgery_meta, "edited_tensors": edited_tensors, "tensor_count": modified_tensors},
        "synthesized_biases": synthesized_biases,
        "skipped_shape_mismatches": skipped_shape_mismatches,
        "modified_layers": sorted(modified_layers_set),
        "target_submodules": sorted(sub_set),
        "peak_tensor_bytes": peak_tensor_bytes,
        "bytes_written": bytes_written,
        "estimated_ssd_tbw_pct_of_600tbw": tbw_pct,
        "used_numpy_fastpath": used_numpy_fastpath,
        "executed_with_local_python": executed_with_local_python,
        "bias_reload_supported": bias_reload_supported,
        "warnings": warnings,
    }
    atomic_write_text(
        out_dir / "dataforge_weight_surgery_manifest.json",
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
    )
    return result
