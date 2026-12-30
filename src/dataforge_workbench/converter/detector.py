"""Zero-weight-load model format detector for DataForge Converter."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from .models import ModelFormat, ModelInspection

MAX_SAFETENSORS_HEADER_BYTES = 10 * 1024 * 1024  # 10 MiB DoS cap


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_safetensors_header_checked(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                return None, f"Truncated SafeTensors file (< 8 bytes): {path.name}"
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
                return None, f"Invalid SafeTensors header length ({header_len}) in {path.name}"
            if 8 + header_len > file_size:
                return None, f"SafeTensors header length ({header_len}) exceeds file size ({file_size}) in {path.name}"
            header_bytes = fh.read(header_len)
            if len(header_bytes) < header_len:
                return None, f"Truncated SafeTensors header in {path.name}"
            parsed = json.loads(header_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                return None, f"SafeTensors header is not a JSON object in {path.name}"
            return parsed, None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error) as exc:
        return None, f"Corrupt SafeTensors header in {path.name}: {exc}"


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    parsed, _err = _read_safetensors_header_checked(path)
    return parsed if parsed is not None else {}


def _inspect_safetensors_shards(shards: list[Path]) -> tuple[int, int, str, bool, list[str]]:
    tensor_count = 0
    total_params = 0
    dtype = "unknown"
    has_mlx_scales = False
    errors: list[str] = []
    for shard in shards:
        header, err = _read_safetensors_header_checked(shard)
        if err is not None or header is None:
            errors.append(err or f"Unreadable SafeTensors shard: {shard.name}")
            continue
        shard_tensors = 0
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                errors.append(f"Invalid tensor entry '{name}' in {shard.name}")
                continue
            shard_tensors += 1
            tensor_count += 1
            if name.endswith(".scales") or name.endswith(".biases"):
                has_mlx_scales = True
            if dtype == "unknown" and isinstance(meta.get("dtype"), str):
                dtype = str(meta["dtype"])
            shape = meta.get("shape")
            if isinstance(shape, list) and shape:
                prod = 1
                for dim in shape:
                    if isinstance(dim, int) and dim > 0:
                        prod *= dim
                total_params += prod
        if shard_tensors == 0:
            errors.append(f"SafeTensors shard contains 0 tensors: {shard.name}")
    return tensor_count, total_params, dtype, has_mlx_scales, errors


def _estimate_safetensors_stats(shards: list[Path]) -> tuple[int, int, str, bool]:
    tensor_count, total_params, dtype, has_mlx_scales, _errors = _inspect_safetensors_shards(shards)
    return tensor_count, total_params, dtype, has_mlx_scales


def _read_gguf_header(path: Path) -> tuple[bool, int | None, int]:
    try:
        with path.open("rb") as fh:
            head = fh.read(16)
            if len(head) < 16 or head[:4] != b"GGUF":
                return False, None, 0
            version = struct.unpack("<I", head[4:8])[0]
            tensor_count = struct.unpack("<Q", head[8:16])[0]
            return True, int(version), int(tensor_count)
    except (OSError, struct.error):
        return False, None, 0


def _dir_size_bytes(directory: Path) -> int:
    total = 0
    for item in directory.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def inspect_model_path(path: str | Path) -> ModelInspection:
    """Inspect a local model file or directory without loading weights into RAM."""
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Model path does not exist: {target}")

    # Single-file inspection
    if target.is_file():
        size = target.stat().st_size
        suffix = target.suffix.lower()

        if suffix == ".gguf":
            valid, version, tensor_count = _read_gguf_header(target)
            if valid:
                return ModelInspection(
                    path=target,
                    format=ModelFormat.GGUF,
                    size_bytes=size,
                    shard_count=1,
                    tensor_count=tensor_count,
                    gguf_version=version,
                    metadata={"gguf_version": version, "tensor_count": tensor_count},
                )

        if suffix == ".safetensors":
            tensor_count, est_params, dtype, has_mlx_scales, header_errors = _inspect_safetensors_shards([target])
            if header_errors or tensor_count == 0:
                return ModelInspection(
                    path=target,
                    format=ModelFormat.UNKNOWN,
                    size_bytes=size,
                    shard_count=1,
                    tensor_count=tensor_count,
                    estimated_params=est_params,
                    dtype=dtype,
                    metadata={
                        "single_file": True,
                        "corrupt_header": bool(header_errors),
                        "zero_tensors": tensor_count == 0,
                        "errors": header_errors,
                        "error": header_errors[0] if header_errors else "SafeTensors file contains 0 tensors.",
                    },
                )
            fmt = ModelFormat.MLX if has_mlx_scales else ModelFormat.HF_SAFETENSORS
            return ModelInspection(
                path=target,
                format=fmt,
                size_bytes=size,
                shard_count=1,
                tensor_count=tensor_count,
                estimated_params=est_params,
                dtype=dtype,
                metadata={"single_file": True, "has_mlx_scales": has_mlx_scales},
            )

        if suffix == ".onnx":
            return ModelInspection(
                path=target,
                format=ModelFormat.ONNX,
                size_bytes=size,
                shard_count=1,
            )

        if suffix in {".bin", ".pt", ".pth", ".ckpt"}:
            return ModelInspection(
                path=target,
                format=ModelFormat.PYTORCH_BIN,
                size_bytes=size,
                shard_count=1,
            )

        return ModelInspection(path=target, format=ModelFormat.UNKNOWN, size_bytes=size)

    # Directory inspection
    size = _dir_size_bytes(target)
    has_tokenizer = any(
        (target / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
    )
    tok_cfg = _read_json_safe(target / "tokenizer_config.json")
    has_chat_template = bool(
        tok_cfg.get("chat_template")
        or (target / "chat_template.jinja").is_file()
        or (target / "chat_template.json").is_file()
    )

    # 1. LoRA / PEFT adapter
    adapter_cfg_path = target / "adapter_config.json"
    if adapter_cfg_path.is_file():
        adapter_cfg = _read_json_safe(adapter_cfg_path)
        shards = sorted(target.glob("*.safetensors"))
        tensor_count, est_params, dtype, _, header_errors = _inspect_safetensors_shards(shards)
        meta = dict(adapter_cfg)
        if shards and (header_errors or tensor_count == 0):
            meta["corrupt_header"] = bool(header_errors)
            meta["zero_tensors"] = tensor_count == 0
            meta["errors"] = header_errors
        return ModelInspection(
            path=target,
            format=ModelFormat.LORA_ADAPTER,
            size_bytes=size,
            shard_count=len(shards) or len(list(target.glob("*.bin"))),
            tensor_count=tensor_count,
            estimated_params=est_params,
            dtype=dtype,
            has_tokenizer=has_tokenizer,
            has_chat_template=has_chat_template,
            base_model_path=adapter_cfg.get("base_model_name_or_path"),
            metadata=meta,
        )

    # 2. Diffusers directory (SD 1.5 / SDXL / Pony / Flux / SD3)
    if ((target / "unet").is_dir() or (target / "transformer").is_dir()) and (target / "vae").is_dir():
        model_index = _read_json_safe(target / "model_index.json")
        shards = sorted(target.rglob("*.safetensors"))
        return ModelInspection(
            path=target,
            format=ModelFormat.DIFFUSERS,
            size_bytes=size,
            shard_count=len(shards),
            architecture=str(model_index.get("_class_name", "DiffusersPipeline")),
            model_type="diffusers",
            metadata=model_index,
        )

    # 3. ONNX directory
    onnx_files = sorted(target.glob("*.onnx"))
    if onnx_files:
        return ModelInspection(
            path=target,
            format=ModelFormat.ONNX,
            size_bytes=size,
            shard_count=len(onnx_files),
            has_tokenizer=has_tokenizer,
            has_chat_template=has_chat_template,
        )

    # 4. HF SafeTensors vs MLX quantized directory
    cfg = _read_json_safe(target / "config.json")
    archs = cfg.get("architectures")
    architecture = str(archs[0]) if isinstance(archs, list) and archs else str(cfg.get("model_type", "unknown"))
    model_type = str(cfg.get("model_type", "unknown"))
    cfg_dtype = str(cfg.get("torch_dtype", "unknown"))

    shards = sorted(target.glob("*.safetensors"))
    if shards:
        tensor_count, est_params, st_dtype, has_mlx_scales, header_errors = _inspect_safetensors_shards(shards)
        if header_errors or tensor_count == 0:
            return ModelInspection(
                path=target,
                format=ModelFormat.UNKNOWN,
                size_bytes=size,
                shard_count=len(shards),
                tensor_count=tensor_count,
                estimated_params=est_params,
                architecture=architecture,
                model_type=model_type,
                dtype=st_dtype if st_dtype != "unknown" else cfg_dtype,
                has_tokenizer=has_tokenizer,
                has_chat_template=has_chat_template,
                metadata={
                    **cfg,
                    "corrupt_header": bool(header_errors),
                    "zero_tensors": tensor_count == 0,
                    "errors": header_errors,
                    "error": header_errors[0] if header_errors else "SafeTensors shards contain 0 tensors.",
                },
            )
        quant_block = cfg.get("quantization")
        is_mlx = bool(
            (isinstance(quant_block, dict) and "bits" in quant_block and "group_size" in quant_block)
            or has_mlx_scales
        )
        fmt = ModelFormat.MLX if is_mlx else ModelFormat.HF_SAFETENSORS
        return ModelInspection(
            path=target,
            format=fmt,
            size_bytes=size,
            shard_count=len(shards),
            tensor_count=tensor_count,
            estimated_params=est_params,
            architecture=architecture,
            model_type=model_type,
            dtype=st_dtype if st_dtype != "unknown" else cfg_dtype,
            has_tokenizer=has_tokenizer,
            has_chat_template=has_chat_template,
            metadata=cfg,
        )

    # 5. Legacy PyTorch .bin shards
    bin_files = sorted(target.glob("*.bin"))
    if bin_files:
        return ModelInspection(
            path=target,
            format=ModelFormat.PYTORCH_BIN,
            size_bytes=size,
            shard_count=len(bin_files),
            architecture=architecture,
            model_type=model_type,
            dtype=cfg_dtype,
            has_tokenizer=has_tokenizer,
            has_chat_template=has_chat_template,
            metadata=cfg,
        )

    # 6. Directory containing GGUF file(s)
    gguf_files = sorted(target.glob("*.gguf"))
    if gguf_files:
        total_gguf_size = 0
        total_gguf_tensors = 0
        first_version: int | None = None
        all_valid = True
        for gf in gguf_files:
            valid, version, tc = _read_gguf_header(gf)
            if not valid:
                all_valid = False
                break
            if first_version is None:
                first_version = version
            total_gguf_tensors += tc
            try:
                total_gguf_size += gf.stat().st_size
            except OSError:
                pass
        if all_valid and first_version is not None:
            return ModelInspection(
                path=target,
                format=ModelFormat.GGUF,
                size_bytes=total_gguf_size,
                shard_count=len(gguf_files),
                tensor_count=total_gguf_tensors,
                gguf_version=first_version,
                metadata={
                    "gguf_version": first_version,
                    "tensor_count": total_gguf_tensors,
                    "shard_files": [gf.name for gf in gguf_files],
                },
            )

    return ModelInspection(
        path=target,
        format=ModelFormat.UNKNOWN,
        size_bytes=size,
        has_tokenizer=has_tokenizer,
        has_chat_template=has_chat_template,
        metadata=cfg,
    )
